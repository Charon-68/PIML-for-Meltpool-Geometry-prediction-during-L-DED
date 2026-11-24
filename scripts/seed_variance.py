"""Seed variance of frozen hybrid candidates on the matched data_eff units.

    uv run python scripts/seed_variance.py --seeds-run runs/<ts>_hybrid_mm_seeds \
        --seed0 L2_mm_hybrid_v2=runs/<ts>_hybrid_mm_v2 L2_mm_hybrid_v4=runs/<ts>_hybrid_mm_v4 \
        --reference runs/<ts>_data_eff_pinn_v2

Model names in the seeds run are <candidate>_s<seed>; seed 0 comes from each candidate's original run. For every
(experiment, setting, target) it reports, per candidate, the mean over seeds of the unit-averaged MAE, its std over
seeds, and the min/max over seeds, next to the deterministic reference models (GBM, Eagar-Tsai) on the same units.
Writes <seeds run>/seed_variance.csv.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

KEY = ["experiment", "setting", "repeat", "fold"]
REF_MODELS = ["L0_eagar_tsai", "L1_gbm_target", "L1_gbm_aux"]


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(Path(run) / "metrics_per_fold.csv", dtype={"setting": str})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-run", required=True)
    ap.add_argument("--seed0", nargs="+", required=True, help="candidate=run_dir")
    ap.add_argument("--reference", required=True)
    args = ap.parse_args()

    s = load(args.seeds_run)
    m = s.model.str.extract(r"^(?P<cand>.+)_s(?P<seed>\d+)$")
    s = s.assign(cand=m.cand, seed=m.seed.astype(int))
    frames = [s]
    for spec in args.seed0:
        cand, run = spec.split("=")
        f = load(run)
        frames.append(f[f.model == cand].assign(cand=cand, seed=0))
    c = pd.concat(frames)
    ref = load(args.reference)
    ref = ref[ref.model.isin(REF_MODELS)]

    # units present for every (candidate, seed) and in the reference
    units = None
    for _, g in c.groupby(["cand", "seed"]):
        u = set(map(tuple, g[KEY].astype(str).values))
        units = u if units is None else units & u
    units &= set(map(tuple, ref[KEY].astype(str).values))
    inu = lambda d: d[d[KEY].astype(str).apply(tuple, axis=1).isin(units)]  # noqa: E731
    c, ref = inu(c), inu(ref)

    per_seed = c.groupby(["experiment", "setting", "target", "cand", "seed"]).mae.mean().reset_index()
    summ = per_seed.groupby(["experiment", "setting", "target", "cand"]).mae.agg(
        mean="mean", std="std", min="min", max="max", n_seeds="size").reset_index()
    refs = ref.groupby(["experiment", "setting", "target", "model"]).mae.mean().reset_index().rename(
        columns={"model": "cand", "mae": "mean"})
    out = pd.concat([summ, refs.assign(std=0.0, min=refs["mean"], max=refs["mean"], n_seeds=1)])
    out.to_csv(Path(args.seeds_run) / "seed_variance.csv", index=False)

    print(f"matched units: {len(units)}; seeds per candidate: "
          f"{per_seed.groupby('cand').seed.nunique().to_dict()}")
    cands = sorted(summ.cand.unique())
    cell = lambda r: (f"{r['mean']:.3f}±{r['std']:.3f}" if r["n_seeds"] > 1 else f"{r['mean']:.3f}")  # noqa: E731
    out["cell"] = out.apply(cell, axis=1)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        for exp, g in out.groupby("experiment"):
            t = g.pivot_table(index=["target", "setting"], columns="cand", values="cell", aggfunc="first")
            print(f"== {exp} (MAE mm: mean ± std over training seeds)\n"
                  f"{t[[x for x in cands + REF_MODELS if x in t.columns]].to_string()}")


if __name__ == "__main__":
    main()
