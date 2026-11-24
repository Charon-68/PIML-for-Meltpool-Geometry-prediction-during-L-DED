"""Baselines L0 (physics), L1 (data-driven) and L1+physics (hybrid) under grouped cross-validation.

    uv run python scripts/run_baselines.py --config configs/baselines.json --name baselines_v1

Models
  repeat_floor     predict the mean of the *other* repeats of the same parameter set (noise reference;
                   only rows whose param_group has >= 2 members; not a model, needs the test labels' group)
  L0_eagar_tsai    Eagar-Tsai width/depth with (eta[, sigma]) fitted per source on the train fold;
                   height from mass conservation h = 1.5 * c * mdot / (rho v w_ET), c fitted per source. 316L only.
  L1_powerlaw      ridge-free OLS on log y vs log(P, v, feed, spot) + material/source one-hots
  L1_gbm_all       HistGradientBoosting trained on all alloys in the train fold
  L1_gbm_316L      same, trained on 316L train rows only (per-material model)
  L1_gbm_hybrid    L1_gbm_316L + Eagar-Tsai (w, d, h) as extra features. 316L only.

Splits: GroupKFold on param_group (repeats of one setting never straddle train/test).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from pinn_ded.baselines import PHYS_MAT, EagarTsaiBaseline, features, powerlaw_design
from pinn_ded.eval.metrics import regression_metrics
from pinn_ded.runlog import JsonlWriter, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-folds", type=int, default=None, help="debug: stop after this many folds")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    run_dir, log = start_run(args.name, cfg, {"tracks": cfg["data"]}, launcher=__file__)
    np.random.seed(cfg["seed"])
    eps = cfg["log_eps_mm"]

    raw = pd.read_csv(cfg["data"])
    n0 = len(raw)
    df = raw[raw.source.isin(cfg["sources"])].reset_index(drop=True)
    log.info("rows: %d total, %d in sources %s", n0, len(df), cfg["sources"])
    no_geo = df[["width_mm", "height_mm", "depth_mm"]].isna().all(axis=1)
    dropped = JsonlWriter(run_dir / "dropped.jsonl")
    for tid in df.track_id[no_geo]:
        dropped.write(dict(track_id=tid, reason="no geometry labels"))
    df = df[~no_geo].reset_index(drop=True)
    log.info("dropped %d rows with no geometry at all (see dropped.jsonl); %d remain", int(no_geo.sum()), len(df))
    no_input = df[["P_W", "v_mm_s", "powder_feed_g_min"]].isna().any(axis=1)
    for tid in df.track_id[no_input]:
        dropped.write(dict(track_id=tid, reason="missing required input (P, v or powder feed)"))
    df = df[~no_input].reset_index(drop=True)
    log.info("dropped %d rows missing P/v/feed (see dropped.jsonl); %d remain", int(no_input.sum()), len(df))
    for t in cfg["targets"]:
        log.info("  target %s: %d labelled, %d missing", t, df[t].notna().sum(), df[t].isna().sum())

    materials = sorted(df.material.unique())
    sources = sorted(df.source.unique())
    gkf = GroupKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    folds = np.full(len(df), -1)
    for k, (_, te) in enumerate(gkf.split(df, groups=df.param_group)):
        folds[te] = k
    df["fold"] = folds
    df[["track_id", "param_group", "fold"]].to_csv(run_dir / "splits.csv", index=False)

    preds = JsonlWriter(run_dir / "predictions.jsonl")
    fitlog = JsonlWriter(run_dir / "physics_params.jsonl")

    def emit(model: str, fold: int, test: pd.DataFrame, P: pd.DataFrame | dict) -> None:
        for t in cfg["targets"]:
            if t not in P:
                continue
            m = test[t].notna().values
            for tid, yt, yp in zip(test.track_id.values[m], test[t].values[m], np.asarray(P[t])[m]):
                preds.write(dict(model=model, fold=fold, target=t, track_id=tid, y_true=yt, y_pred=yp))

    # repeat floor (independent of folds)
    for t in cfg["targets"]:
        g = df[df[t].notna()].groupby("param_group")[t]
        s, c = g.transform("sum"), g.transform("count")
        loo = (s - df.loc[s.index, t]) / (c - 1)
        m = c >= 2
        for tid, yt, yp in zip(df.track_id[s.index][m], df.loc[s.index, t][m], loo[m]):
            preds.write(dict(model="repeat_floor", fold=-1, target=t, track_id=tid, y_true=yt, y_pred=yp))

    for k in range(cfg["n_folds"]):
        if args.max_folds is not None and k >= args.max_folds:
            log.warning("debug: stopping after %d folds", k)
            break
        tr, te = df[df.fold != k], df[df.fold == k]
        log.info("fold %d: train %d rows / %d groups, test %d rows / %d groups", k, len(tr),
                 tr.param_group.nunique(), len(te), te.param_group.nunique())
        tr316, te316 = tr[tr.material == PHYS_MAT], te[te.material == PHYS_MAT]

        # L0 physics
        et = EagarTsaiBaseline(cfg["physics"])
        et.fit(tr316, eps, log)
        for src, p in et.params.items():
            fitlog.write(dict(fold=k, source=src, **p))
        et_te = et.predict(te316)
        emit("L0_eagar_tsai", k, te316, et_te)

        # L1 power law (per target, all alloys)
        P = {}
        for t in cfg["targets"]:
            m = tr[t].notna()
            reg = LinearRegression().fit(powerlaw_design(tr[m], materials, sources),
                                         np.log(tr[t][m].clip(lower=0) + eps))
            P[t] = np.exp(reg.predict(powerlaw_design(te, materials, sources))) - eps
        emit("L1_powerlaw", k, te, P)

        # L1 GBM (all alloys) and per-material GBM (316L only)
        for model, trn, tst in (("L1_gbm_all", tr, te), ("L1_gbm_316L", tr316, te316)):
            P = {}
            for t in cfg["targets"]:
                m = trn[t].notna()
                gbm = HistGradientBoostingRegressor(random_state=cfg["seed"], **cfg["gbm"])
                gbm.fit(features(trn[m], materials, sources), trn[t][m])
                P[t] = gbm.predict(features(tst, materials, sources))
            emit(model, k, tst, P)

        # hybrid: per-material GBM + physics features
        et_tr = et.predict(tr316)
        P = {}
        for t in cfg["targets"]:
            Xtr = features(tr316, materials, sources).assign(
                et_w=et_tr.width_mm.values, et_d=et_tr.depth_mm.values, et_h=et_tr.height_mm.values)
            Xte = features(te316, materials, sources).assign(
                et_w=et_te.width_mm.values, et_d=et_te.depth_mm.values, et_h=et_te.height_mm.values)
            m = tr316[t].notna().values
            gbm = HistGradientBoostingRegressor(random_state=cfg["seed"], **cfg["gbm"])
            gbm.fit(Xtr[m], tr316[t].values[m])
            P[t] = gbm.predict(Xte)
        emit("L1_gbm_hybrid", k, te316, P)

    preds.close()
    fitlog.close()
    dropped.close()

    # summary tables, built afterwards from the incremental predictions file
    pr = pd.read_json(run_dir / "predictions.jsonl", lines=True)
    pr = pr.merge(df[["track_id", "source", "material"]], on="track_id")
    rows = []
    subsets = {"316L_all_sources": pr.material == PHYS_MAT}
    for s in sources:
        subsets[f"316L_{s}"] = (pr.material == PHYS_MAT) & (pr.source == s)
    subsets["all_alloys"] = pd.Series(True, index=pr.index)
    for sub, mask in subsets.items():
        for (model, t), g in pr[mask].groupby(["model", "target"]):
            rows.append(dict(subset=sub, model=model, target=t,
                             **regression_metrics(g.y_true, g.y_pred, cfg["mape_min_mm"])))
    summary = pd.DataFrame(rows)
    summary.to_csv(run_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        log.info("\n%s", summary.round(3).to_string(index=False))
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
