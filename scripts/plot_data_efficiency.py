"""Figures for a data-efficiency run.

    uv run python scripts/plot_data_efficiency.py --run runs/<ts>_data_eff_v1 [--floor runs/<ts>_baselines_v1]

Writes <run>/figures/{learning_curve,cross_machine}.png. Built only from the run's incremental CSVs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# reference categorical palette (light), fixed order; validated with the dataviz validator.
# Three slots are <3:1 contrast on the surface -> every series also gets a distinct marker (secondary encoding).
MODELS = [  # (key, label, colour, marker) -- colour follows the model, never its rank
    ("L0_eagar_tsai", "Eagar–Tsai (physics)", "#2a78d6", "o"),
    ("L0_et_corrected", "Eagar–Tsai + small correction", "#eb6834", "s"),
    ("L1_powerlaw", "Power law", "#1baf7a", "^"),
    ("L1_gbm_target", "GBM, 316L only", "#eda100", "D"),
    ("L1_gbm_aux", "GBM + other alloys/machine", "#e87ba4", "v"),
    ("L1_gbm_hybrid", "GBM + physics features", "#008300", "P"),
]
TARGETS = [("width_mm", "Width"), ("depth_mm", "Depth"), ("height_mm", "Height")]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def panel_lines(ax, d: pd.DataFrame, xs: list, xlabels: list, floor: float | None, title: str):
    style(ax)
    pos = range(len(xs))
    for key, label, col, mk in MODELS:
        s = d[d.model == key].set_index("setting").reindex([str(x) for x in xs])
        ax.errorbar(pos, s.mae, yerr=s.mae_std.fillna(0), color=col, marker=mk, markersize=7, linewidth=2,
                    capsize=0, elinewidth=1, markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
    if floor is not None:
        ax.axhline(floor, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2)
        ax.text(len(xs) - 1, floor, "repeat-noise floor", color=INK2, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(list(pos), xlabels)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_ylim(bottom=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--floor", help="baselines run dir; repeat-floor MAE for 316L_akhavan2023 is read from it")
    ap.add_argument("--ymax", type=float, default=None, help="clip y axis (outliers are noted in the title)")
    args = ap.parse_args()
    run = Path(args.run)
    s = pd.read_csv(run / "summary.csv", dtype={"setting": str})
    out = run / "figures"
    out.mkdir(exist_ok=True)
    floors = {}
    if args.floor:
        b = pd.read_csv(Path(args.floor) / "summary.csv")
        b = b[(b.subset == "316L_akhavan2023") & (b.model == "repeat_floor")]
        floors = dict(zip(b.target, b.mae))

    for exp, fname, xlabel, title in (
        ("learning_curve", "learning_curve.png", "SS316L parameter sets used for training (Akhavan)",
         "Test MAE vs training data, Akhavan SS316L (5-fold grouped CV, mean ± sd over folds and draws)"),
        ("cross_machine", "cross_machine.png", "Calibration parameter sets from the new machine (Feenstra 316L)",
         "New machine: train on Akhavan (Optomec, ≤500 W), test on Feenstra 316L (Trumpf, 0.8–4 kW)"),
    ):
        d = s[s.experiment == exp]
        if d.empty:
            continue
        xs = sorted(d.setting.unique(), key=lambda x: (x == "all", float(x) if x != "all" else 0))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE)
        for ax, (t, tl) in zip(axes, TARGETS):
            panel_lines(ax, d[d.target == t], xs, xs, floors.get(t) if exp == "learning_curve" else None,
                        f"{tl} MAE (mm)")
            if args.ymax:
                ax.set_ylim(0, args.ymax)
            ax.set_xlabel(xlabel if t == "depth_mm" else "", color=INK2, fontsize=9)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, fontsize=9, labelcolor=INK)
        fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        fig.savefig(out / fname, dpi=150, facecolor=SURFACE)
        plt.close(fig)
        print("wrote", out / fname)


if __name__ == "__main__":
    main()
