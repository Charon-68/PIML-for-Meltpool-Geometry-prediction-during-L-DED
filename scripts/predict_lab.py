"""Predict melt-pool geometry for lab (Meltio M450, SS316L wire) tracks with the frozen models.

    uv run python scripts/predict_lab.py --config configs/lab.json --lab data/lab/meltio_tracks.csv --name lab_pred

Lab CSV, one row per track:
    track_id, P_W, v_mm_s, spot_d_mm, wire_feed_mm_s [, wire_d_mm] [, powder_feed_g_min] [, material]
    [, width_mm, height_mm, depth_mm] [, calib]
- wire_feed_mm_s + wire_d_mm (default cfg lab.wire_d_mm) are converted to a mass feed in g/min
  (rho_RT * pi d^2 / 4 * v_wire), so the powder-trained models see a comparable "feed" input.
- calib = 1 marks calibration tracks (measured geometry used for fitting, stage S3). All other rows are test rows;
  their measurements, if present, are only used to score the predictions. Keep calib rows to a small DOE subset.

Models (both trained here on all public DED data + calibration rows; nothing is tuned on lab test rows):
  PINN_hybrid   frozen multi-material data-informed PINN (cfg model_config, e.g. hybrid_mm_v2). With no calib rows the
                lab machine borrows eta from cfg lab.transfer_eta_from and uses catchment cfg lab.catchment_k0
                (wire: ~1). With calib rows the lab machine gets its own eta and catchment.
  GBM_aux       gradient-boosted trees on all rows (the strongest data-only baseline in RESULTS.md).
Writes <run>/predictions.csv and, if test rows have measurements, <run>/metrics.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from pinn_ded.baselines import features
from pinn_ded.eval.metrics import regression_metrics
from pinn_ded.pinn.hybrid import HybridPINN
from pinn_ded.runlog import start_run

TARGETS = ["width_mm", "height_mm", "depth_mm"]


def load_lab(path: str, cfg: dict, rho_of) -> pd.DataFrame:
    lab = pd.read_csv(path)
    need = {"track_id", "P_W", "v_mm_s", "spot_d_mm"}
    if missing := need - set(lab.columns):
        raise SystemExit(f"lab CSV is missing columns {sorted(missing)}")
    lc = cfg["lab"]
    lab["source"] = lc["source_name"]
    lab["material"] = lab.get("material", pd.Series(lc["material"], index=lab.index)).fillna(lc["material"])
    if "wire_feed_mm_s" in lab:
        d = lab.get("wire_d_mm", pd.Series(lc["wire_d_mm"], index=lab.index)).fillna(lc["wire_d_mm"])
        rho = np.array([rho_of(m) for m in lab.material])
        mass = rho * np.pi * (d * 1e-3) ** 2 / 4 * lab.wire_feed_mm_s * 1e-3  # kg/s
        conv = mass * 1e3 * 60  # g/min
        lab["powder_feed_g_min"] = lab["powder_feed_g_min"].fillna(conv) if "powder_feed_g_min" in lab else conv
    if lab.powder_feed_g_min.isna().any():
        raise SystemExit("every lab row needs wire_feed_mm_s (or powder_feed_g_min)")
    for t in TARGETS:
        lab[t] = lab[t] if t in lab else np.nan
    lab["calib"] = lab.get("calib", pd.Series(0, index=lab.index)).fillna(0).astype(int)
    key = lab[["P_W", "v_mm_s", "spot_d_mm", "powder_feed_g_min"]].round(6).astype(str).agg("|".join, axis=1)
    lab["param_group"] = "lab_" + pd.factorize(key)[0].astype(str)  # repeats share a parameter set
    return lab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lab", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override hybrid steps (debug only)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    mcfg = json.loads(Path(cfg["model_config"]).read_text())
    ckpt = Path(mcfg["pinn_run"]) / "checkpoints" / mcfg["pinn_ckpt"]
    run_dir, log = start_run(args.name, cfg, {"tracks": cfg["data"], "lab": args.lab, "pinn_ckpt": str(ckpt),
                                              "model_config": cfg["model_config"]}, launcher=__file__)
    torch.set_num_threads(cfg.get("threads", 6))
    pinn_cfg = json.loads((Path(mcfg["pinn_run"]) / "config.json").read_text())
    init_state = torch.load(ckpt, weights_only=False)["model"]
    var = mcfg["variants"][cfg.get("variant_index", 0)]
    h = dict(mcfg["hybrid"], **{k: v for k, v in var.items() if k not in ("name", "experiments")})
    if args.steps:
        h["steps"] = args.steps
    model = HybridPINN(h, pinn_cfg, init_state, log)
    bank = model.bank
    rho_of = lambda m: float(model.rho_room[bank.names.index(m)])  # noqa: E731

    # ---- public training data: same filtering as the evaluation scripts, dropped rows logged
    raw = pd.read_csv(cfg["data"])
    pub = raw[raw.source.isin(cfg["train_sources"]) & raw.material.isin(bank.names)].reset_index(drop=True)
    bad = pub[TARGETS].isna().all(axis=1) | pub[["P_W", "v_mm_s", "powder_feed_g_min"]].isna().any(axis=1)
    pub[bad][["track_id"]].assign(reason="no labels or missing P/v/feed").to_json(
        run_dir / "dropped.jsonl", orient="records", lines=True)
    pub = pub[~bad]
    lab = load_lab(args.lab, cfg, rho_of)
    calib, test = lab[lab.calib == 1], lab[lab.calib == 0]
    log.info("public rows %d (dropped %d); lab rows %d: %d calibration, %d test", len(pub), int(bad.sum()),
             len(lab), len(calib), len(test))
    if calib.empty:
        log.info("no calibration rows: lab machine borrows eta from %s, catchment %.2f",
                 cfg["lab"]["transfer_eta_from"], cfg["lab"]["catchment_k0"])
    train = pd.concat([pub, calib], ignore_index=True)
    pred_rows = lab  # predict everything (calibration rows show the fit, test rows are the validation)

    # ---- PINN hybrid
    src = cfg["lab"]["source_name"]
    model.transfer = {} if not calib.empty else {src: cfg["lab"]["transfer_eta_from"]}
    info = model.fit(train)
    if calib.empty:
        model.catchment[src] = cfg["lab"]["catchment_k0"]
    log.info("hybrid fitted in %.0fs: params %s catchment %s", info["fit_seconds"], json.dumps(info["params"]),
             json.dumps(model.catchment))
    P = model.predict(pred_rows)
    out = pred_rows[["track_id", "calib", "material", "P_W", "v_mm_s", "spot_d_mm", "powder_feed_g_min"] + TARGETS].copy()
    for t in TARGETS:
        out[f"pinn_{t}"] = P[t].values

    # ---- GBM + aux
    materials, sources = sorted(set(train.material) | set(lab.material)), sorted(set(train.source) | {src})
    Ftr, Fte = features(train, materials, sources), features(pred_rows, materials, sources)
    for t in TARGETS:
        m = train[t].notna().values
        keep = Ftr.columns[Ftr[m].notna().any()]
        g = HistGradientBoostingRegressor(random_state=cfg["seed"], **cfg["gbm"]).fit(Ftr[m][keep], train[t].values[m])
        out[f"gbm_{t}"] = g.predict(Fte[keep])
    out.to_csv(run_dir / "predictions.csv", index=False)
    (run_dir / "fit_info.json").write_text(json.dumps(dict(info, catchment=model.catchment), indent=2))

    # ---- score test rows that have measurements
    rows = []
    for t in TARGETS:
        tm = out[(out.calib == 0) & out[t].notna()]
        for mname in ("pinn", "gbm"):
            if len(tm):
                rows.append(dict(model=mname, target=t,
                                 **regression_metrics(tm[t], tm[f"{mname}_{t}"], cfg["mape_min_mm"])))
    if rows:
        met = pd.DataFrame(rows)
        met.to_csv(run_dir / "metrics.csv", index=False)
        log.info("test metrics:\n%s", met.round(3).to_string(index=False))
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
