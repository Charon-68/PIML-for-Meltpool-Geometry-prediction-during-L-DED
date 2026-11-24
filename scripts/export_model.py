"""Fit the frozen models on all public data and save a bundle for the web app (app/server.py).

    uv run python scripts/export_model.py --config configs/lab.json --name model_bundle

Same models and data as scripts/predict_lab.py with zero lab tracks: hybrid PINN (configs/lab.json model_config)
and GBM + aux. Writes <run>/bundle/{hybrid.pt, gbm.pkl, meta.json}.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from pinn_ded.baselines import features
from pinn_ded.pinn.hybrid import HybridPINN
from pinn_ded.runlog import start_run

TARGETS = ["width_mm", "height_mm", "depth_mm"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override hybrid steps (debug only)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    mcfg = json.loads(Path(cfg["model_config"]).read_text())
    ckpt = Path(mcfg["pinn_run"]) / "checkpoints" / mcfg["pinn_ckpt"]
    run_dir, log = start_run(args.name, cfg, {"tracks": cfg["data"], "pinn_ckpt": str(ckpt),
                                              "model_config": cfg["model_config"]}, launcher=__file__)
    torch.set_num_threads(cfg.get("threads", 6))
    pinn_cfg = json.loads((Path(mcfg["pinn_run"]) / "config.json").read_text())
    init_state = torch.load(ckpt, weights_only=False)["model"]
    var = mcfg["variants"][cfg.get("variant_index", 0)]
    h = dict(mcfg["hybrid"], **{k: v for k, v in var.items() if k not in ("name", "experiments")})
    if args.steps:
        h["steps"] = args.steps
    model = HybridPINN(h, pinn_cfg, init_state, log)

    raw = pd.read_csv(cfg["data"])
    pub = raw[raw.source.isin(cfg["train_sources"]) & raw.material.isin(model.bank.names)].reset_index(drop=True)
    bad = pub[TARGETS].isna().all(axis=1) | pub[["P_W", "v_mm_s", "powder_feed_g_min"]].isna().any(axis=1)
    pub[bad][["track_id"]].assign(reason="no labels or missing P/v/feed").to_json(
        run_dir / "dropped.jsonl", orient="records", lines=True)
    pub = pub[~bad]
    log.info("training rows %d (dropped %d)", len(pub), int(bad.sum()))

    lab = cfg["lab"]
    model.transfer = {lab["source_name"]: lab["transfer_eta_from"]}
    info = model.fit(pub)
    model.catchment[lab["source_name"]] = lab["catchment_k0"]
    log.info("hybrid fitted in %.0fs: %s catchment %s", info["fit_seconds"], json.dumps(info["params"]),
             json.dumps(model.catchment))

    mats, srcs = sorted(model.bank.names), sorted(set(pub.source) | {lab["source_name"]})
    F = features(pub, mats, srcs)
    gbms = {}
    for t in TARGETS:
        m = pub[t].notna().values
        cols = list(F.columns[F[m].notna().any()])
        gbms[t] = (HistGradientBoostingRegressor(random_state=cfg["seed"], **cfg["gbm"]).fit(F[m][cols], pub[t].values[m]),
                   cols)

    out = run_dir / "bundle"
    out.mkdir()
    model.log = None
    torch.save(model, out / "hybrid.pt")
    with open(out / "gbm.pkl", "wb") as f:
        pickle.dump(gbms, f)
    env = {k: [float(pub[k].min()), float(pub[k].max())] for k in ("P_W", "v_mm_s", "spot_d_mm", "powder_feed_g_min")}
    meta = {
        "model_config": cfg["model_config"], "fit": dict(info, catchment=model.catchment),
        "gbm_materials": mats, "gbm_sources": srcs, "envelope": env,
        "machines": [
            {"id": "meltio", "label": "Meltio M450 (laser-wire, uncalibrated)", "source": lab["source_name"],
             "feed": "wire", "default_spot_mm": 1.6, "default_wire_d_mm": lab["wire_d_mm"],
             "default_eta": h["eta_prior"]["mu"],
             "note": f"zero-shot: eta borrowed from {lab['transfer_eta_from']}, catchment {lab['catchment_k0']}"},
            {"id": "trumpf", "label": "Trumpf TruLaser Cell 7040 (laser-powder, Feenstra 2021)",
             "source": "feenstra2021", "feed": "powder", "default_spot_mm": 2.0, "note": "fitted"},
            {"id": "optomec", "label": "Optomec LENS MTS 500 (laser-powder, Akhavan 2023)", "source": "akhavan2023",
             "feed": "powder", "default_spot_mm": None, "note": "fitted; spot unknown, learned beam size used"},
        ],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info("bundle written: %s", out)


if __name__ == "__main__":
    main()
