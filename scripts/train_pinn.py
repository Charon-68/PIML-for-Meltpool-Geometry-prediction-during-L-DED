"""Train the dimensionless parametric thermal PINN (physics-only: no labels).

    uv run python scripts/train_pinn.py --config configs/pinn_v1.json --name pinn_v1
    uv run python scripts/train_pinn.py --resume runs/<ts>_pinn_v1

Resumable: full state (model, optimizer, scheduler, step, RNG states, sampler generator) is saved atomically
every `ckpt_every` steps / `ckpt_minutes`, and on SIGTERM/SIGINT. Metrics are appended to metrics.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch

from pinn_ded.pinn.pool import make_pool, sample_params
from pinn_ded.pinn.thermal import MaterialBank, MultiPhysics, Physics, Properties, ThermalPINN
from pinn_ded.runlog import JsonlWriter, resume_run, start_run

STOP = {"flag": False, "sig": None}


def _on_signal(signum, frame):
    STOP["flag"], STOP["sig"] = True, signum


def losses(model, phys, pool, idx_i, idx_s, lq_i, lf_i, lq_s, lf_s, sigma_m, mid_i=None, mid_s=None):
    P, S = pool["int"], pool["surf"]
    xi = () if mid_i is None else (mid_i,)
    xs = () if mid_s is None else (mid_s,)
    ri = phys.interior(model, P["xi"][idx_i], P["y"][idx_i], P["z"][idx_i], P["lpe"][idx_i], lq_i, lf_i,
                       P["G"][idx_i], P["dG"][idx_i], *xi)
    rs = phys.surface(model, S["xi"][idx_s], S["y"][idx_s], S["lpe"][idx_s], lq_s, lf_s, S["G"][idx_s],
                      S["dG"][idx_s], sigma_m, *xs)
    return (ri**2).mean(), (rs**2).mean()


def _inputs(cfg: dict) -> dict:
    if "materials" in cfg:
        files = {f"material_{m}": f"materials/{m}.json" for m in cfg["materials"]}
    else:
        files = {"material": f"materials/{cfg['material']}.json"}
    if cfg.get("init_from"):
        files["init_from"] = cfg["init_from"]
    return files


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> None:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--name")
    ap.add_argument("--resume")
    ap.add_argument("--max-steps", type=int, default=None, help="debug: override train.steps")
    args = ap.parse_args()
    if args.resume:
        cfg = json.loads((Path(args.resume) / "config.json").read_text())
        run_dir, log = resume_run(args.resume, _inputs(cfg))
    else:
        if not (args.config and args.name):
            ap.error("--config and --name are required unless --resume is given")
        cfg = json.loads(Path(args.config).read_text())
        if args.max_steps:
            cfg["train"]["steps"] = args.max_steps
        run_dir, log = start_run(args.name, cfg, _inputs(cfg), launcher=__file__)
    tc = cfg["train"]
    torch.set_num_threads(tc["threads"])
    ckdir = run_dir / "checkpoints"
    ckdir.mkdir(exist_ok=True)

    multi = "materials" in cfg
    if multi:
        bank = MaterialBank(cfg["materials"], cfg["T0_K"], cfg["mush_min_K"])
        phys = MultiPhysics(bank, cfg["h_conv_W_m2K"], cfg["emissivity"])
        for i, n in enumerate(bank.names):
            log.info("material %s: k0=%.2f rho0cp0=%.3e dT_liq=%.0f descriptor=%s", n, bank.k0[i], bank.rc0[i],
                     bank.dTm[i], [round(float(x), 3) for x in bank.feat[i]])
        n_mat = len(bank.names)
    props = Properties(cfg["materials"][0] if multi else cfg["material"], cfg["mush_min_K"])
    if not multi:
        phys = Physics(props, cfg["T0_K"], cfg["T_ref_K"], cfg["h_conv_W_m2K"], cfg["emissivity"])
        log.info("reference props at %.1f K: k0=%.3f rho0=%.1f cp0=%.1f  (T_liq=%.0f, T_sol=%.0f, mush std=%.1f K)",
             cfg["T_ref_K"], phys.k0, phys.rho0, phys.cp0, props.Tl, props.Ts, props.mush_std)
    rg = cfg["ranges"]
    torch.manual_seed(tc["seed"])  # seed before building the model so the initialisation is reproducible
    np.random.seed(tc["seed"])
    random.seed(tc["seed"])
    model = ThermalPINN(**cfg["model"], log_pe_range=tuple(map(math.log, rg["pe"])),
                        log_q_range=tuple(map(math.log, rg["q"])), log_f_range=tuple(map(math.log, rg["f_liq"])),
                        n_mat_feat=MaterialBank.N_FEAT if multi else 0)
    if cfg.get("init_from") and not args.resume:
        model.load_v1(torch.load(cfg["init_from"], weights_only=False)["model"])
        log.info("warm start from %s (material-input weights zeroed)", cfg["init_from"])
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["steps"], eta_min=tc["lr_min"])
    gen = torch.Generator().manual_seed(tc["seed"])
    step, best_val = 0, float("inf")

    t0 = time.time()
    pc = cfg["pool"]
    pool = make_pool(cfg, pc["n_interior"], pc["n_surface"], pc["seed"], log)
    val = make_pool(cfg, pc["n_val_interior"], pc["n_val_surface"], pc["seed"] + 1, log)
    log.info("pools built in %.1fs; train sha256=%s val sha256=%s", time.time() - t0, pool["sha256"][:12],
             val["sha256"][:12])
    sigma_m = torch.tensor(cfg["surface_loss_sigma_mm"] * 1e-3)

    latest = ckdir / "latest.pt"
    if args.resume and latest.exists():
        ck = torch.load(latest, weights_only=False)
        if ck["pool_sha256"] != pool["sha256"]:
            raise SystemExit("resume refused: collocation pool differs from the checkpoint's")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        random.setstate(ck["py_rng"])
        step, best_val = ck["step"], ck["best_val"]
        log.info("resumed from step %d (lr=%.2e)", step, sched.get_last_lr()[0])

    def checkpoint(reason: str):
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), gen=gen.get_state(),
                     torch_rng=torch.get_rng_state(), np_rng=np.random.get_state(), py_rng=random.getstate(),
                     step=step, best_val=best_val, pool_sha256=pool["sha256"], config=cfg)
        atomic_save(state, latest)
        log.info("checkpoint step=%d (%s)", step, reason)

    def evaluate():
        model.eval()
        g = torch.Generator().manual_seed(999)  # fixed params for validation
        ni, ns = len(val["int"]["G"]), len(val["surf"]["G"])
        lq_i, lf_i = sample_params(ni, cfg, g)
        lq_s, lf_s = sample_params(ns, cfg, g)
        mids = (torch.randint(n_mat, (ni,), generator=g), torch.randint(n_mat, (ns,), generator=g)) if multi else ()
        li, ls = losses(model, phys, val, torch.arange(ni), torch.arange(ns), lq_i, lf_i, lq_s, lf_s, sigma_m, *mids)
        model.train()
        return li.item(), ls.item()

    metrics = JsonlWriter(run_dir / "metrics.jsonl")
    n_int, n_surf = len(pool["int"]["G"]), len(pool["surf"]["G"])
    last_ck, t_log, s_log = time.time(), time.time(), step
    log.info("training from step %d to %d", step, tc["steps"])
    while step < tc["steps"]:
        idx_i = torch.randint(n_int, (tc["batch_interior"],), generator=gen)
        idx_s = torch.randint(n_surf, (tc["batch_surface"],), generator=gen)
        lq_i, lf_i = sample_params(tc["batch_interior"], cfg, gen)
        lq_s, lf_s = sample_params(tc["batch_surface"], cfg, gen)
        mids = (torch.randint(n_mat, (tc["batch_interior"],), generator=gen),
                torch.randint(n_mat, (tc["batch_surface"],), generator=gen)) if multi else ()
        li, ls = losses(model, phys, pool, idx_i, idx_s, lq_i, lf_i, lq_s, lf_s, sigma_m, *mids)
        loss = li + tc["w_bc"] * ls
        if not torch.isfinite(loss):
            checkpoint("non-finite loss")
            raise SystemExit(f"non-finite loss at step {step}: pde={li.item()} bc={ls.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"]).item()
        opt.step()
        sched.step()
        step += 1

        if step % tc["log_every"] == 0:
            now = time.time()
            rec = dict(step=step, loss=loss.item(), pde_mse=li.item(), bc_mse=ls.item(), lr=sched.get_last_lr()[0],
                       grad_norm=gnorm, steps_per_s=(step - s_log) / (now - t_log), wall_s=now - t0)
            if step % tc["val_every"] == 0:
                rec["val_pde_mse"], rec["val_bc_mse"] = evaluate()
                v = rec["val_pde_mse"] + tc["w_bc"] * rec["val_bc_mse"]
                if v < best_val:
                    best_val = v
                    atomic_save(dict(model=model.state_dict(), step=step, val=v, config=cfg), ckdir / "best.pt")
            metrics.write(rec)
            log.info("step %d loss %.3e pde %.3e bc %.3e lr %.1e gn %.2f %.2f it/s%s", step, rec["loss"],
                     rec["pde_mse"], rec["bc_mse"], rec["lr"], gnorm, rec["steps_per_s"],
                     f" | val pde {rec['val_pde_mse']:.3e} bc {rec['val_bc_mse']:.3e}" if "val_pde_mse" in rec else "")
            t_log, s_log = now, step
        if step % tc["ckpt_every"] == 0 or time.time() - last_ck > 60 * tc["ckpt_minutes"]:
            checkpoint("periodic")
            last_ck = time.time()
        if STOP["flag"]:
            checkpoint(f"signal {STOP['sig']}")
            log.warning("stopped by signal %s at step %d; resume with --resume %s", STOP["sig"], step, run_dir)
            metrics.close()
            return
    checkpoint("final")
    vi, vs = evaluate()
    log.info("done: step %d val pde %.3e bc %.3e best %.3e -> %s", step, vi, vs, best_val, run_dir)
    metrics.close()


if __name__ == "__main__":
    main()
