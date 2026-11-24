"""Tabulate dimensionless melt-pool width/depth from a trained thermal PINN.

    uv run python scripts/build_pinn_table.py --run runs/<ts>_pinn_v1 [--ckpt best.pt] [--zero]

For every (Pe, Q, f_liq) on a log grid: w* = 2 max{y : max_xi T*(xi, y, 0) >= 1/Q},
d* = max{d : max_xi T*(xi, 0, -d) >= 1/Q} (lengths in units of sigma). --zero tabulates the Eagar-Tsai
backbone alone (B = 0), which must reproduce the closed-form solver (a pipeline check).
Writes <run>/tables/melt_pool_<ckpt|zero>.npz (+ a .json with provenance).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from pinn_ded.pinn.thermal import ThermalPINN

GOLD = 0.5 * (math.sqrt(5.0) - 1.0)


@torch.no_grad()
def melt_pool_table(model: ThermalPINN, lpe, lq, lf, span=40.0, iters=24, zero=False):
    """Vectorised over grid points (1-D tensors). Returns (w*, d*, peak T* * Q)."""
    n = lpe.shape[0]

    def T(xi, y, z):
        if zero:
            from pinn_ded.pinn.thermal import et_field
            return et_field(xi, y, z, torch.exp(lpe))
        return model.temperature(xi, y, z, lpe, lq, lf)

    def peak(y, z):  # golden-section max over xi in [-span, 3]
        a, b = torch.full((n,), -span), torch.full((n,), 3.0)
        c, d = b - GOLD * (b - a), a + GOLD * (b - a)
        fc, fd = T(c, y, z), T(d, y, z)
        for _ in range(iters):
            left = fc > fd
            a, b = torch.where(left, a, c), torch.where(left, d, b)
            nc = torch.where(left, b - GOLD * (b - a), d)
            nd = torch.where(left, c, a + GOLD * (b - a))
            x = torch.where(left, nc, nd)
            fx = T(x, y, z)
            fc, fd = torch.where(left, fx, fd), torch.where(left, fc, fx)
            c, d = nc, nd
        return torch.maximum(fc, fd)

    thr = torch.exp(-lq)  # melt where T* >= 1/Q
    zeros = torch.zeros(n)
    p0 = peak(zeros, zeros)
    out = []
    for axis in ("y", "z"):
        lo, hi = zeros.clone(), torch.full((n,), span)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            val = peak(mid, zeros) if axis == "y" else peak(zeros, -mid)
            inside = val >= thr
            lo, hi = torch.where(inside, mid, lo), torch.where(inside, hi, mid)
        out.append(torch.where(p0 >= thr, 0.5 * (lo + hi), zeros))
    return 2.0 * out[0], out[1], p0 * torch.exp(lq)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--zero", action="store_true")
    ap.add_argument("--n-pe", type=int, default=28)
    ap.add_argument("--n-q", type=int, default=28)
    ap.add_argument("--f", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0, 4.0])
    args = ap.parse_args()
    run = Path(args.run)
    ck_path = run / "checkpoints" / args.ckpt
    ck = torch.load(ck_path, weights_only=False)
    cfg = ck["config"]
    rg = cfg["ranges"]
    model = ThermalPINN(**cfg["model"], log_pe_range=tuple(map(math.log, rg["pe"])),
                        log_q_range=tuple(map(math.log, rg["q"])), log_f_range=tuple(map(math.log, rg["f_liq"])))
    model.load_state_dict(ck["model"])
    model.eval()
    torch.set_num_threads(cfg["train"]["threads"])

    lpe_g = np.linspace(math.log(rg["pe"][0]), math.log(rg["pe"][1]), args.n_pe)
    lq_g = np.linspace(math.log(rg["q"][0]), math.log(rg["q"][1]), args.n_q)
    lf_g = np.log(np.array(args.f))
    P, Qg, F = np.meshgrid(lpe_g, lq_g, lf_g, indexing="ij")
    t0 = time.time()
    w, d, peak = melt_pool_table(model, *(torch.tensor(a.ravel(), dtype=torch.float32) for a in (P, Qg, F)),
                                 zero=args.zero)
    shape = P.shape
    tag = "zero" if args.zero else Path(args.ckpt).stem
    out = run / "tables"
    out.mkdir(exist_ok=True)
    np.savez(out / f"melt_pool_{tag}.npz", log_pe=lpe_g, log_q=lq_g, log_f=lf_g, w=w.numpy().reshape(shape),
             d=d.numpy().reshape(shape), peak_over_melt=peak.numpy().reshape(shape))
    h = hashlib.sha256(ck_path.read_bytes()).hexdigest()
    meta = dict(run=str(run), checkpoint=str(ck_path), checkpoint_sha256=h, step=ck.get("step"), zero=args.zero,
                grid=dict(n_pe=args.n_pe, n_q=args.n_q, f=args.f), seconds=time.time() - t0)
    (out / f"melt_pool_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}/melt_pool_{tag}.npz in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
