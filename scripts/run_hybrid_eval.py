"""Evaluate the data-informed PINN on the same units as data_eff_* (identical splits and random draws).

    uv run python scripts/run_hybrid_eval.py --config configs/hybrid_v1.json --name hybrid_v1
    uv run python scripts/run_hybrid_eval.py --resume runs/<ts>_hybrid_v1

The random draws of run_data_efficiency.py are replayed in the same order, so a unit
(experiment, setting, repeat, fold) here has exactly the training/test rows of the same unit there. Only the
subset of units listed in the config is fitted (each fit is a PINN fine-tune). Resumable per unit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from pinn_ded.eval.metrics import regression_metrics
from pinn_ded.pinn.hybrid import HybridPINN
from pinn_ded.runlog import JsonlWriter, done_keys, resume_run, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--name")
    ap.add_argument("--resume")
    ap.add_argument("--quick", action="store_true", help="debug: one unit per experiment, 50 steps")
    args = ap.parse_args()
    if args.resume:
        cfg = json.loads((Path(args.resume) / "config.json").read_text())
    else:
        if not (args.config and args.name):
            ap.error("--config and --name are required unless --resume is given")
        cfg = json.loads(Path(args.config).read_text())
        if args.quick:
            cfg["hybrid"]["steps"] = 50
    ckpt = Path(cfg["pinn_run"]) / "checkpoints" / cfg["pinn_ckpt"]
    inputs = {"tracks": cfg["data"], "pinn_ckpt": str(ckpt)}
    run_dir, log = (resume_run(args.resume, inputs) if args.resume
                    else start_run(args.name, cfg, inputs, launcher=__file__))
    torch.set_num_threads(6)
    pinn_cfg = json.loads((Path(cfg["pinn_run"]) / "config.json").read_text())
    init_state = torch.load(ckpt, weights_only=False)["model"]

    fields = ["experiment", "setting", "repeat", "fold", "variant"]
    done = done_keys(run_dir / "units_done.jsonl", fields)
    if done:
        log.info("resume: %d finished units will be skipped", len(done))
    preds, units = JsonlWriter(run_dir / "predictions.jsonl"), JsonlWriter(run_dir / "units_done.jsonl")
    metrics, fits = JsonlWriter(run_dir / "train_metrics.jsonl"), JsonlWriter(run_dir / "fits.jsonl")

    # ---- data: identical filtering and ordering to run_data_efficiency.py
    raw = pd.read_csv(cfg["data"])
    df = raw[raw.source.isin([cfg["target_source"], cfg["aux_source"]])].reset_index(drop=True)
    bad = df[["width_mm", "height_mm", "depth_mm"]].isna().all(axis=1) | \
        df[["P_W", "v_mm_s", "powder_feed_g_min"]].isna().any(axis=1)
    df = df[~bad].reset_index(drop=True)
    mat = cfg["material"]
    tgt = df[(df.source == cfg["target_source"]) & (df.material == mat)]
    aux_all = df[df.source == cfg["aux_source"]]
    log.info("dropped %d rows (no labels / missing inputs); target pool %d rows", int(bad.sum()), len(tgt))

    def run_unit(exp, setting, rep, fold, train, test, transfer=None):
        for var in cfg["variants"]:
            if var.get("experiments") and exp not in var["experiments"]:
                continue
            key = (exp, str(setting), str(rep), str(fold), var["name"])
            if key in done:
                continue
            tag = "|".join(key)
            h = dict(cfg["hybrid"], **{k: v for k, v in var.items() if k not in ("name", "experiments")})
            model = HybridPINN(h, pinn_cfg, init_state, log)
            model.transfer = transfer or {}
            info = model.fit(train, metrics, tag)
            P = model.predict(test)
            for t in cfg["targets"]:
                m = test[t].notna().values
                for tid, yt, yp in zip(test.track_id.values[m], test[t].values[m], P[t].values[m]):
                    preds.write(dict(experiment=exp, setting=str(setting), repeat=rep, fold=fold, model=var["name"],
                                     target=t, track_id=tid, y_true=yt, y_pred=yp))
            fits.write(dict(experiment=exp, setting=str(setting), repeat=rep, fold=fold, variant=var["name"],
                            **info))
            units.write(dict(zip(fields, [exp, str(setting), rep, fold, var["name"]])))
            log.info("unit %s: train %d rows, %.0fs, params %s", tag, len(train), info["fit_seconds"],
                     json.dumps(info["params"]))

    def with_aux(train, aux):
        """Optionally add the auxiliary dataset (other alloys / machine) to training, mirroring L1_gbm_aux:
        all of it in learning-curve / extrapolation units, only the non-target alloys in cross-machine units."""
        return pd.concat([train, aux]) if cfg.get("aux_in_training") else train

    rng = np.random.default_rng(cfg["seed"])  # replayed draw sequence (see module docstring)
    lc = cfg["learning_curve"]
    gkf = GroupKFold(n_splits=lc["n_folds"], shuffle=True, random_state=cfg["seed"])
    n_quick = 0
    for fold, (tr_i, te_i) in enumerate(gkf.split(tgt, groups=tgt.param_group)):
        tr_pool, test = tgt.iloc[tr_i], tgt.iloc[te_i]
        groups = np.array(sorted(tr_pool.param_group.unique()))
        for n in lc["n_groups"]:
            reps = 1 if n == "all" else lc["repeats"]
            for rep in range(reps):
                chosen = groups if n == "all" else rng.choice(groups, size=min(n, len(groups)), replace=False)
                if n not in lc["run_sizes"] or rep >= lc["run_repeats"]:
                    continue
                if args.quick and (n_quick >= 1):
                    continue
                n_quick += 1
                run_unit("learning_curve", n, rep, fold, with_aux(tr_pool[tr_pool.param_group.isin(chosen)], aux_all),
                         test)

    g = tgt.groupby("param_group").agg(E=("P_W", "first"), v=("v_mm_s", "first"), f=("powder_feed_g_min", "first"))
    g["E"], g["F"] = g.E / g.v, g.f / g.v
    q = 0.2
    split_sets = {"high_E": g.index[g.E >= g.E.quantile(1 - q)], "low_E": g.index[g.E <= g.E.quantile(q)],
                  "high_feed": g.index[g.F >= g.F.quantile(1 - q)], "low_feed": g.index[g.F <= g.F.quantile(q)]}
    for name, held in (list(split_sets.items())[:1] if args.quick else split_sets.items()):
        run_unit("extrapolation", name, 0, 0, with_aux(tgt[~tgt.param_group.isin(held)], aux_all),
                 tgt[tgt.param_group.isin(held)])

    cm = cfg["cross_machine"]
    t316 = aux_all[aux_all.material == mat]
    tgroups = np.array(sorted(t316.param_group.unique()))
    nq = 0
    for k in cm["k_calib"]:
        reps = 1 if k == 0 else cm["repeats"]
        for rep in range(reps):
            calib = rng.choice(tgroups, size=k, replace=False) if k else np.array([], dtype=str)
            if k not in cm["run_k"] or rep >= cm["run_repeats"] or (args.quick and nq >= 1):
                continue
            nq += 1
            train = with_aux(pd.concat([tgt, t316[t316.param_group.isin(calib)]]), aux_all[aux_all.material != mat])
            run_unit("cross_machine", k, rep, 0, train, t316[~t316.param_group.isin(calib)],
                     transfer={cm["test_source"]: cfg["target_source"]})

    for w in (preds, units, metrics, fits):
        w.close()
    pr = pd.read_json(run_dir / "predictions.jsonl", lines=True)
    pr = pr.drop_duplicates(["experiment", "setting", "repeat", "fold", "model", "target", "track_id"], keep="last")
    rows = []
    for key, gg in pr.groupby(["experiment", "setting", "model", "target", "repeat", "fold"]):
        rows.append(dict(zip(["experiment", "setting", "model", "target", "repeat", "fold"], key),
                         **regression_metrics(gg.y_true, gg.y_pred, cfg["mape_min_mm"])))
    pd.DataFrame(rows).to_csv(run_dir / "metrics_per_fold.csv", index=False)
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
