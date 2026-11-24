"""Where does physics help? Learning curves, extrapolation splits, and new-machine transfer.

    uv run python scripts/run_data_efficiency.py --config configs/data_efficiency.json --name data_eff_v1

Experiments (all evaluated on SS316L tracks only):
  learning_curve  Akhavan 316L, outer GroupKFold on param_group; train on N parameter sets drawn from
                  the training folds (N in cfg, several random draws), test on the held-out fold.
  extrapolation   Akhavan 316L; hold out parameter sets in the top / bottom quantile of linear energy
                  P/v or of powder per length feed/v; train on the rest.
  cross_machine   train on all Akhavan (Optomec, 200-500 W, ~1 mm spot) + k calibration parameter sets
                  of Feenstra 316L (Trumpf, 0.8-4 kW, 1-5 mm spot); test on the remaining Feenstra 316L.
                  k = 0 is zero-shot: Eagar-Tsai borrows Akhavan's eta and catchment, using Feenstra's spot.

Models
  L0_eagar_tsai     closed-form physics, eta (sigma) + catchment fitted on the training rows
  L0_et_corrected   log y = log ET + ridge(log P, log v, log feed): physics with a small learned correction
  L1_powerlaw       log y = OLS(log P, log v, log feed)
  L1_gbm_target     gradient-boosted trees on the training rows
  L1_gbm_aux        same + all non-test rows of the auxiliary dataset (other alloys / machine)
  L1_gbm_hybrid     L1_gbm_target + Eagar-Tsai (w, d, h) as features
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold

from pinn_ded.baselines import EagarTsaiBaseline, PinnBaseline, features, log_design
from pinn_ded.eval.metrics import regression_metrics
from pinn_ded.runlog import JsonlWriter, done_keys, resume_run, start_run


def fit_predict_all(train: pd.DataFrame, aux: pd.DataFrame, test: pd.DataFrame, cfg: dict,
                    transfer: dict | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Fit every model on `train` (316L rows) [+ `aux` for gbm_aux]; return {model: {target: preds on test}}."""
    eps, targets = cfg["log_eps_mm"], cfg["targets"]
    allrows = pd.concat([train, aux, test])
    materials, sources = sorted(allrows.material.unique()), sorted(allrows.source.unique())
    out: dict[str, dict[str, np.ndarray]] = {}

    et = EagarTsaiBaseline(cfg["physics"])
    et.fit(train, eps)
    et.transfer = transfer or {}
    et_tr, et_te = et.predict(train), et.predict(test)
    out["L0_eagar_tsai"] = {t: et_te[t].values for t in targets}
    params = {f"et:{k}": v for k, v in et.params.items()}

    def lg(y):
        return np.log(np.clip(y, 0, None) + eps)

    # PINN-backed physics models (optional): same calibration, melt-pool sizes from the trained thermal PINN
    pc = cfg.get("pinn")
    if pc:
        pinn_cfg = json.loads((Path(pc["run"]) / "config.json").read_text())
        for var in pc["variants"]:
            phys_cfg = dict(cfg["physics"], fit_params=var["fit_params"])
            pb = PinnBaseline(phys_cfg, pc["table"], pinn_cfg)
            pb.fit(train, eps)
            pb.transfer = transfer or {}
            p_tr, p_te = pb.predict(train), pb.predict(test)
            out[var["name"]] = {t: p_te[t].values for t in targets}
            if var.get("corrected"):
                Xa, Xb = log_design(train), log_design(test)
                out[var["name"] + "_corrected"] = {}
                for t in targets:
                    m = train[t].notna().values
                    corr = Ridge(alpha=cfg["ridge_alpha"]).fit(Xa[m], lg(train[t].values[m]) - lg(p_tr[t].values[m]))
                    out[var["name"] + "_corrected"][t] = np.exp(lg(p_te[t].values) + corr.predict(Xb)) - eps
            for k, v in pb.params.items():
                params[f"{var['name']}:{k}"] = dict(v, n_clipped=pb.n_clipped)

    out["L0_et_corrected"], out["L1_powerlaw"] = {}, {}
    out["L1_gbm_target"], out["L1_gbm_aux"], out["L1_gbm_hybrid"] = {}, {}, {}
    Xtr_l, Xte_l = log_design(train), log_design(test)
    trx = pd.concat([train, aux])
    for t in targets:
        m = train[t].notna().values
        corr = Ridge(alpha=cfg["ridge_alpha"]).fit(Xtr_l[m], lg(train[t].values[m]) - lg(et_tr[t].values[m]))
        out["L0_et_corrected"][t] = np.exp(lg(et_te[t].values) + corr.predict(Xte_l)) - eps

        ols = LinearRegression().fit(Xtr_l[m], lg(train[t].values[m]))
        out["L1_powerlaw"][t] = np.exp(ols.predict(Xte_l)) - eps

        def gbm(Xa, ya, Xb):
            keep = Xa.columns[Xa.notna().any()]  # e.g. spot is all-NaN when training on Akhavan only
            model = HistGradientBoostingRegressor(random_state=cfg["seed"], **cfg["gbm"])
            return model.fit(Xa[keep], ya).predict(Xb[keep])

        Ftr, Fte = features(train, materials, sources), features(test, materials, sources)
        out["L1_gbm_target"][t] = gbm(Ftr[m], train[t].values[m], Fte)
        mx = trx[t].notna().values
        out["L1_gbm_aux"][t] = gbm(features(trx, materials, sources)[mx], trx[t].values[mx], Fte)
        Htr = Ftr.assign(et_w=et_tr.width_mm.values, et_d=et_tr.depth_mm.values, et_h=et_tr.height_mm.values)
        Hte = Fte.assign(et_w=et_te.width_mm.values, et_d=et_te.depth_mm.values, et_h=et_te.height_mm.values)
        out["L1_gbm_hybrid"][t] = gbm(Htr[m], train[t].values[m], Hte)
    if cfg.get("models"):
        out = {k: v for k, v in out.items() if k in cfg["models"]}
    return out, params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--name")
    ap.add_argument("--quick", action="store_true", help="debug: 1 fold, 1 repeat, 2 sizes, 1 split, k=0 only")
    ap.add_argument("--resume", help="existing run dir to continue (same commit + inputs required)")
    args = ap.parse_args()
    if not args.resume and not (args.config and args.name):
        ap.error("--config and --name are required unless --resume is given")
    if args.resume:
        cfg = json.loads((Path(args.resume) / "config.json").read_text())
        run_dir, log = resume_run(args.resume, {"tracks": cfg["data"]})
    else:
        cfg = json.loads(Path(args.config).read_text())
        run_dir, log = start_run(args.name, cfg, {"tracks": cfg["data"]}, launcher=__file__)
    unit_fields = ["experiment", "setting", "repeat", "fold"]
    done = done_keys(run_dir / "units_done.jsonl", unit_fields)
    if done:
        log.info("resume: %d finished units will be skipped", len(done))
    rng = np.random.default_rng(cfg["seed"])

    raw = pd.read_csv(cfg["data"])
    df = raw[raw.source.isin([cfg["target_source"], cfg["aux_source"]])].reset_index(drop=True)
    dropped = JsonlWriter(run_dir / "dropped.jsonl")
    bad = df[["width_mm", "height_mm", "depth_mm"]].isna().all(axis=1) | \
        df[["P_W", "v_mm_s", "powder_feed_g_min"]].isna().any(axis=1)
    for tid in df.track_id[bad]:
        dropped.write(dict(track_id=tid, reason="no geometry labels or missing P/v/feed"))
    df = df[~bad].reset_index(drop=True)
    log.info("dropped %d rows (no labels or missing inputs); %d remain", int(bad.sum()), len(df))
    mat = cfg["material"]
    tgt = df[(df.source == cfg["target_source"]) & (df.material == mat)]
    aux_all = df[df.source == cfg["aux_source"]]
    log.info("target pool %s/%s: %d rows, %d param sets; aux %s: %d rows", cfg["target_source"], mat, len(tgt),
             tgt.param_group.nunique(), cfg["aux_source"], len(aux_all))

    preds = JsonlWriter(run_dir / "predictions.jsonl")
    params_log = JsonlWriter(run_dir / "physics_params.jsonl")
    units = JsonlWriter(run_dir / "units_done.jsonl")

    def is_done(exp, setting, rep, fold):
        return (exp, str(setting), str(rep), str(fold)) in done

    def emit(exp, setting, rep, fold, test, P, params):
        for model, byt in P.items():
            for t, yp in byt.items():
                m = test[t].notna().values
                for tid, yt, p in zip(test.track_id.values[m], test[t].values[m], np.asarray(yp)[m]):
                    preds.write(dict(experiment=exp, setting=str(setting), repeat=rep, fold=fold, model=model,
                                     target=t, track_id=tid, y_true=yt, y_pred=p))
        for src, p in params.items():
            params_log.write(dict(experiment=exp, setting=str(setting), repeat=rep, fold=fold, source=src, **p))
        units.write(dict(experiment=exp, setting=str(setting), repeat=rep, fold=fold))  # unit complete

    # ------------------------------------------------------------------ learning curve
    lc = cfg["learning_curve"]
    sizes = lc["n_groups"][:2] if args.quick else lc["n_groups"]
    gkf = GroupKFold(n_splits=lc["n_folds"], shuffle=True, random_state=cfg["seed"])
    for fold, (tr_i, te_i) in enumerate(gkf.split(tgt, groups=tgt.param_group)):
        if args.quick and fold > 0:
            break
        tr_pool, test = tgt.iloc[tr_i], tgt.iloc[te_i]
        groups = np.array(sorted(tr_pool.param_group.unique()))
        for n in sizes:
            reps = 1 if n == "all" else (1 if args.quick else lc["repeats"])
            for rep in range(reps):
                chosen = groups if n == "all" else rng.choice(groups, size=min(n, len(groups)), replace=False)
                if is_done("learning_curve", n, rep, fold):  # draw above kept so the RNG stream is unchanged
                    continue
                train = tr_pool[tr_pool.param_group.isin(chosen)]
                P, params = fit_predict_all(train, aux_all, test, cfg)
                emit("learning_curve", n, rep, fold, test, P, params)
                log.info("learning_curve fold=%d N=%s rep=%d: train %d rows / %d sets", fold, n, rep, len(train),
                         len(chosen))

    # ------------------------------------------------------------------ extrapolation
    ex = cfg["extrapolation"]
    g = tgt.groupby("param_group").agg(E=("P_W", "first"), v=("v_mm_s", "first"), f=("powder_feed_g_min", "first"))
    g["E"] = g.E / g.v
    g["F"] = g.f / g.v
    q = ex["quantile"]
    split_sets = {
        "high_E": g.index[g.E >= g.E.quantile(1 - q)], "low_E": g.index[g.E <= g.E.quantile(q)],
        "high_feed": g.index[g.F >= g.F.quantile(1 - q)], "low_feed": g.index[g.F <= g.F.quantile(q)],
    }
    for name in (ex["splits"][:1] if args.quick else ex["splits"]):
        held = split_sets[name]
        if is_done("extrapolation", name, 0, 0):
            continue
        train, test = tgt[~tgt.param_group.isin(held)], tgt[tgt.param_group.isin(held)]
        P, params = fit_predict_all(train, aux_all, test, cfg)
        emit("extrapolation", name, 0, 0, test, P, params)
        log.info("extrapolation %s: train %d rows / test %d rows (%d sets)", name, len(train), len(test), len(held))

    # ------------------------------------------------------------------ cross machine
    cm = cfg["cross_machine"]
    tsrc = cm["test_source"]
    t316 = aux_all[aux_all.material == mat]
    other = aux_all[aux_all.material != mat]  # other alloys on the target machine: legit auxiliary data
    tgroups = np.array(sorted(t316.param_group.unique()))
    for k in (cm["k_calib"][:1] if args.quick else cm["k_calib"]):
        reps = 1 if (k == 0 or args.quick) else cm["repeats"]
        for rep in range(reps):
            calib = rng.choice(tgroups, size=k, replace=False) if k else np.array([], dtype=str)
            if is_done("cross_machine", k, rep, 0):
                continue
            train = pd.concat([tgt, t316[t316.param_group.isin(calib)]])
            test = t316[~t316.param_group.isin(calib)]
            P, params = fit_predict_all(train, other, test, cfg, transfer={tsrc: cfg["target_source"]})
            emit("cross_machine", k, rep, 0, test, P, params)
            log.info("cross_machine k=%d rep=%d: test %d rows", k, rep, len(test))

    preds.close()
    params_log.close()
    units.close()
    dropped.close()

    # ------------------------------------------------------------------ summary (from incremental file)
    pr = pd.read_json(run_dir / "predictions.jsonl", lines=True)
    # a unit interrupted mid-write is re-run on resume and appended again: keep the last copy only
    n_raw = len(pr)
    pr = pr.drop_duplicates(["experiment", "setting", "repeat", "fold", "model", "target", "track_id"], keep="last")
    if len(pr) < n_raw:
        log.info("dropped %d duplicate prediction rows from re-run partial units", n_raw - len(pr))
    rows = []
    for key, gg in pr.groupby(["experiment", "setting", "model", "target", "repeat", "fold"]):
        rows.append(dict(zip(["experiment", "setting", "model", "target", "repeat", "fold"], key),
                         **regression_metrics(gg.y_true, gg.y_pred, cfg["mape_min_mm"])))
    per = pd.DataFrame(rows)
    per.to_csv(run_dir / "metrics_per_fold.csv", index=False)
    summ = per.groupby(["experiment", "setting", "model", "target"]).agg(
        mae=("mae", "mean"), mae_std=("mae", "std"), r2=("r2", "mean"), mape=("mape", "mean"),
        n_evals=("mae", "size")).reset_index()
    summ.to_csv(run_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 1000):
        for exp, gg in summ.groupby("experiment"):
            log.info("\n== %s (MAE mm)\n%s", exp,
                     gg.pivot_table(index=["setting", "target"], columns="model", values="mae").round(3).to_string())
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
