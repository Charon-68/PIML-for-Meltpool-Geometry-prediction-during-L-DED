"""Compare models on exactly matched units across runs (same experiment/setting/repeat/fold/test rows).

    uv run python scripts/compare_matched.py --runs runs/<hybrid> runs/<data_eff_pinn> [--models ...]

Averages each model's per-unit metrics only over the units present in *every* given run, so numbers are
comparable. Writes <first run>/matched_summary.csv and prints MAE tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEY = ["experiment", "setting", "repeat", "fold"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    frames = []
    for r in args.runs:
        m = pd.read_csv(Path(r) / "metrics_per_fold.csv", dtype={"setting": str})
        m["run"] = Path(r).name
        frames.append(m)
    units = None
    for m in frames:
        u = set(map(tuple, m[KEY].astype(str).drop_duplicates().values))
        units = u if units is None else units & u
    allm = pd.concat(frames)
    allm = allm[allm[KEY].astype(str).apply(tuple, axis=1).isin(units)]
    if args.models:
        allm = allm[allm.model.isin(args.models)]
    summ = allm.groupby(["experiment", "setting", "model", "target"]).agg(
        mae=("mae", "mean"), mae_std=("mae", "std"), r2=("r2", "mean"), n_units=("mae", "size")).reset_index()
    summ.to_csv(Path(args.runs[0]) / "matched_summary.csv", index=False)
    print(f"matched units: {len(units)}")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        for exp, g in summ.groupby("experiment"):
            t = g.pivot_table(index=["target", "setting"], columns="model", values="mae")
            if args.models:
                t = t[[m for m in args.models if m in t.columns]]
            print(f"== {exp} (MAE mm, matched units)\n{t.round(3).to_string()}")


if __name__ == "__main__":
    main()
