"""Web app: melt-pool geometry predictor (frozen hybrid PINN + GBM).

    uv run python app/server.py [--bundle runs/<ts>_model_bundle/bundle] [--port 5050]

Endpoints
  GET  /              single-page UI
  GET  /api/meta      machines, materials, training envelope, model info
  POST /api/predict   JSON {machine, material, P_W, v_mm_s, spot_d_mm, wire_feed_mm_s, wire_d_mm | powder_feed_g_min}
  POST /api/batch     multipart CSV (same columns + machine/material optional) -> CSV of predictions
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinn_ded.serve import TARGETS, Predictor  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"


def latest_bundle() -> Path:
    for pattern in ("runs/*_model_bundle/bundle", "runs/debug/*_debug_bundle/bundle"):
        found = sorted(ROOT.glob(pattern))
        if found:
            return found[-1]
    raise SystemExit("no model bundle found; run scripts/export_model.py first")


def create_app(bundle: Path) -> Flask:
    pred = Predictor(bundle)
    app = Flask(__name__, static_folder=None)
    debug_bundle = "debug" in str(bundle)

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/static/<path:name>")
    def static_files(name):
        return send_from_directory(STATIC, name)

    @app.get("/api/meta")
    def meta():
        m = pred.meta
        return jsonify(machines=m["machines"], materials=pred.materials(), envelope=m["envelope"],
                       model=m["model_config"], fitted=m["fit"]["params"], bundle=str(bundle.relative_to(ROOT)),
                       debug_bundle=debug_bundle)

    @app.post("/api/predict")
    def predict():
        try:
            return jsonify(pred.predict(request.get_json(force=True)))
        except (KeyError, ValueError, TypeError) as e:
            return jsonify(error=f"bad input: {e}"), 400

    @app.post("/api/batch")
    def batch():
        f = request.files.get("file")
        if f is None:
            return jsonify(error="upload a CSV as 'file'"), 400
        df = pd.read_csv(f)
        machine = request.form.get("machine", "meltio")
        eta = request.form.get("eta")  # what-if eta for uncalibrated (wire) machines, from the UI slider
        rows = []
        for _, r in df.iterrows():
            q = {k: (None if pd.isna(v) else v) for k, v in r.items()}
            q.setdefault("machine", machine)
            q["machine"] = q["machine"] or machine
            if eta and q.get("eta") is None:
                q["eta"] = float(eta)
            q.setdefault("wire_d_mm", next(x for x in pred.machines() if x["id"] == "meltio")["default_wire_d_mm"])
            try:
                p = pred.predict_geometry(q)
                rows.append({**r.to_dict(), **{f"pinn_{t}": p["pinn"][t] for t in TARGETS},
                             **{f"gbm_{t}": p["gbm"][t] for t in TARGETS}, "error": ""})
            except (KeyError, ValueError, TypeError) as e:
                rows.append({**r.to_dict(), "error": str(e)})
        buf = io.StringIO()
        pd.DataFrame(rows).to_csv(buf, index=False)
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=predictions.csv"})

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--port", type=int, default=5050)
    args = ap.parse_args()
    bundle = (ROOT / args.bundle) if args.bundle else latest_bundle()
    print(f"bundle: {bundle}")
    create_app(bundle.resolve()).run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
