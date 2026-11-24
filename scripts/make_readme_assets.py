"""Render the README figures from the frozen model and the recorded results.

    uv run python scripts/make_readme_assets.py [--bundle runs/<ts>_model_bundle/bundle]

Writes docs/assets/:
  meltpool_3d.png         3D melt pool under the surface, PINN temperature on the top plane
  laser_scan.gif          laser moving along a track (lab frame), fused zone trailing behind
  learning_curve_{light,dark}.png, new_machine_{light,dark}.png   headline results (numbers from RESULTS.md runs)
All physics comes from the PINN in the bundle (no hand-drawn fields).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from pinn_ded.serve import Predictor  # noqa: E402

OUT = Path("docs/assets")
HEAT = LinearSegmentedColormap.from_list("heat", ["#0d0f1a", "#2b1240", "#7a1f3d", "#c4402a", "#f08a2c", "#ffd86b", "#fffbe6"])
CASE = dict(machine="trumpf", material="SS316L", P_W=3000, v_mm_s=10, spot_d_mm=2.5, powder_feed_g_min=20)


def field_fn(pred: Predictor, q: dict):
    row = pred._row(q)
    sig, lpe, lq, lf, mid = pred.hybrid.dimless_for(row)
    b, model = pred.bank, pred.hybrid.model
    T0, dT, Q, s_mm = b.T0, float(b.dTm[mid]), float(torch.exp(lq)), float(sig) * 1e3
    Tl = float(b.props[int(mid)].Tl)

    @torch.no_grad()
    def T(xi_mm, y_mm, z_mm):  # numpy in mm (laser frame) -> K
        xi, y, z = (torch.tensor(a, dtype=torch.float32).reshape(-1) / s_mm for a in (xi_mm, y_mm, z_mm))
        k = xi.numel()
        t = model.temperature(xi, y, z, lpe.expand(k), lq.expand(k), lf.expand(k), b.feat[mid])
        return (T0 + Q * dT * t).numpy().reshape(np.shape(xi_mm))

    return T, Tl, T0, pred.predict(q, with_field=False)["pinn"]


def meltpool_3d(T, Tl, T0, geo):
    """3D temperature landscape of the top surface (height = PINN temperature), the liquidus ring on it and the
    melt-pool footprint projected on the floor."""
    xs = np.linspace(4, -14, 220)
    ys = np.linspace(-4.5, 4.5, 120)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Ts = T(X, Y, np.zeros_like(X))
    cap = float(min(Ts.max(), 2.4 * Tl))
    Tc = np.clip(Ts, T0, cap)
    norm = plt.Normalize(T0, cap)
    fig = plt.figure(figsize=(12, 7), facecolor="#0b0d17")
    ax = fig.add_subplot(projection="3d", facecolor="#0b0d17")
    ax.computed_zorder = False
    ax.plot_surface(X, Y, Tc, facecolors=HEAT(norm(Tc)), rstride=1, cstride=1, linewidth=0, antialiased=False,
                    shade=False, zorder=1)
    ax.plot_surface(X, Y, np.full_like(X, Tl), color="#9ae6ff", alpha=0.13, linewidth=0, shade=False, zorder=2)
    ax.contour(X, Y, Tc, levels=[Tl], colors=["#fffbe6"], linewidths=2.4, zorder=3)
    ax.text(xs[-1], ys[0], Tl + 60, "liquidus plane: metal above it is molten", color="#bfefff", fontsize=9, zorder=4)
    grid = "#2a2f45"
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0, 0, 0, 0))
        a._axinfo["grid"]["color"] = grid
        a.label.set_color("#a9a6b8")
    ax.tick_params(colors="#7d7a8c", labelsize=8)
    ax.set_xlabel("x along track (mm)", labelpad=8)
    ax.set_ylabel("y (mm)", labelpad=4)
    ax.set_zlabel("T (K)", labelpad=6)
    ax.set_zlim(T0, cap)
    ax.set_box_aspect((18, 9, 6), zoom=1.15)
    ax.view_init(elev=30, azim=-125)
    fig.text(0.05, 0.93, "PINN temperature landscape around the moving laser  \u00b7  SS316L, 3 kW, 10 mm/s, 2.5 mm spot",
             color="#f4f1ea", fontsize=15, fontweight="bold")
    fig.text(0.05, 0.895, f"white ring = melt-pool edge (liquidus {Tl:.0f} K)  \u00b7  "
             f"predicted width {geo['width_mm']:.2f} mm, depth {geo['depth_mm']:.2f} mm, bead height "
             f"{geo['height_mm']:.2f} mm", color="#a9a6b8", fontsize=10.5)
    fig.savefig(OUT / "meltpool_3d.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    crop_dark(OUT / "meltpool_3d.png")


def crop_dark(path, pad=24):
    """Trim the empty background band that 3D axes leave between the titles and the drawing."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(int)
    bg = a[2, -2]
    rows = np.where((np.abs(a - bg).sum(-1) > 30).any(1))[0]
    # keep the title block, drop empty rows between it and the scene
    keep = np.zeros(a.shape[0], bool)
    for r in rows:
        keep[max(0, r - pad):r + pad] = True
    Image.fromarray(a[keep].astype("uint8")).save(path)


def laser_scan(T, Tl, T0):
    L, nfr = 22.0, 48
    xs = np.linspace(-2, L + 2, 300)
    ys = np.linspace(-3.5, 3.5, 90)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    zc = np.linspace(0, -1.4, 50)
    peak = np.full_like(X, T0)
    fig, ax = plt.subplots(figsize=(9, 3.1), facecolor="#0b0d17")
    fig.subplots_adjust(0.02, 0.06, 0.98, 0.84)
    norm = plt.Normalize(T0, 1.1 * Tl)
    im = ax.imshow(np.full_like(X, T0), extent=(xs[0], xs[-1], ys[0], ys[-1]), origin="lower", cmap=HEAT, norm=norm,
                   aspect="equal", interpolation="bilinear")
    cont = [None]
    dot, = ax.plot([], [], "o", color="#c9f0ff", ms=5)
    ax.set_axis_off()
    title = fig.text(0.02, 0.92, "", color="#f4f1ea", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.865, "PINN temperature field in the lab frame; outline = metal that has melted (fused track)",
             color="#a9a6b8", fontsize=9)

    def frame(i):
        xl = L * i / (nfr - 1)
        Tf = T(X - xl, Y, np.zeros_like(X))
        np.maximum(peak, Tf, out=peak)
        im.set_data(Tf)
        if cont[0] is not None:
            cont[0].remove()
        cont[0] = ax.contour(X, Y, peak, levels=[Tl], colors="#9ae6ff", linewidths=1.2)
        dot.set_data([xl], [0])
        title.set_text(f"Laser scan  ·  x = {xl:4.1f} mm  ·  3 kW, 10 mm/s")
        return [im, dot, title]

    anim = animation.FuncAnimation(fig, frame, frames=nfr, blit=False)
    anim.save(OUT / "laser_scan.gif", writer=animation.PillowWriter(fps=12), dpi=85,
              savefig_kwargs={"facecolor": fig.get_facecolor()})
    plt.close(fig)
    del zc


# --------------------------------------------------------------------------- results charts
LC = {  # depth MAE (mm), runs/20261124-191703_data_eff_pinn_v2, 5 folds x 3 draws
    "n": ["3", "5", "10", "20", "40", "all\n(~73)"],
    "Eagar–Tsai (physics only)": [0.129, 0.127, 0.126, 0.125, 0.129, 0.129],
    "Gradient-boosted trees (data only)": [0.215, 0.182, 0.159, 0.126, 0.097, 0.063],
    "PINN + correction (physics-informed)": [0.191, 0.128, 0.081, 0.073, 0.076, 0.070],
}
NM = {  # new machine, k = 3 calibration settings, matched units (RESULTS.md)
    "targets": ["Depth", "Height", "Width"],
    "Eagar–Tsai": [0.228, 0.376, 0.500],
    "Trees, SS316L only": [0.303, 0.240, 0.646],
    "Multi-material PINN (ours)": [0.153, 0.258, 0.513],
    "Trees + same-machine alloys": [0.125, 0.143, 0.269],
}
THEMES = {"light": dict(fg="#1d1d1b", quiet="#6b6a64", grid="#e6e4de", muted="#b9b6ad", accent="#1f6feb"),
          "dark": dict(fg="#ecebe6", quiet="#a3a29a", grid="#30363d", muted="#6e6c66", accent="#58a6ff")}


def results_charts():
    for name, th in THEMES.items():
        plt.rcParams.update({"font.size": 11, "axes.edgecolor": th["grid"], "text.color": th["fg"]})
        fig, ax = plt.subplots(figsize=(8.5, 4.4), facecolor="none")
        x = np.arange(len(LC["n"]))
        for key, style in (("Eagar–Tsai (physics only)", dict(color=th["muted"], ls="--", lw=1.8)),
                           ("Gradient-boosted trees (data only)", dict(color=th["muted"], lw=1.8)),
                           ("PINN + correction (physics-informed)", dict(color=th["accent"], lw=3))):
            ax.plot(x, LC[key], marker="o", ms=6 if "PINN" in key else 4.5, **style)
            ax.annotate(key.split(" (")[0], (x[-1], LC[key][-1]), xytext=(10, {"E": 0, "G": -12, "P": 6}[key[0]]),
                        textcoords="offset points", va="center", color=th["accent"] if "PINN" in key else th["quiet"],
                        fontweight="bold" if "PINN" in key else "normal", fontsize=10.5)
        ax.axhline(0.041, color=th["quiet"], ls=":", lw=1)
        ax.text(0.05, 0.046, "noise floor (repeat-to-repeat spread)", color=th["quiet"], fontsize=9)
        for i in (2, 3):
            ax.annotate(f"{LC['PINN + correction (physics-informed)'][i]:.3f}",
                        (x[i], LC["PINN + correction (physics-informed)"][i]), xytext=(0, -16),
                        textcoords="offset points", ha="center", color=th["accent"], fontweight="bold", fontsize=10)
            ax.annotate(f"{LC['Gradient-boosted trees (data only)'][i]:.3f}",
                        (x[i], LC["Gradient-boosted trees (data only)"][i]), xytext=(0, 9),
                        textcoords="offset points", ha="center", color=th["quiet"], fontsize=10)
        ax.set_xticks(x, LC["n"], color=th["quiet"])
        ax.set_xlabel("training settings used", color=th["quiet"])
        ax.set_ylabel("depth MAE (mm)", color=th["quiet"])
        ax.set_ylim(0, 0.24)
        ax.tick_params(colors=th["quiet"])
        ax.grid(axis="y", color=th["grid"], lw=0.8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(-0.3, len(x) - 0.3 + 1.6)
        ax.set_title("With 10–20 experiments, physics-informed cuts depth error roughly in half", loc="left",
                     fontweight="bold", color=th["fg"], fontsize=13)
        fig.savefig(OUT / f"learning_curve_{name}.png", dpi=160, bbox_inches="tight", transparent=True)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.5, 4.4), facecolor="none")
        models = [k for k in NM if k != "targets"]
        w = 0.19
        for j, mname in enumerate(models):
            ours = "ours" in mname
            col = th["accent"] if ours else th["muted"]
            alpha = 1 if ours else (0.45, 0.75, None, 1.0)[j]
            bars = ax.bar(np.arange(3) + (j - 1.5) * w, NM[mname], w * 0.92, color=col, alpha=alpha, label=mname)
            for b_, v in zip(bars, NM[mname]):
                ax.text(b_.get_x() + b_.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5,
                        color=th["accent"] if ours else th["quiet"], fontweight="bold" if ours else "normal")
        ax.set_xticks(np.arange(3), NM["targets"], color=th["fg"], fontweight="bold")
        ax.set_ylabel("MAE (mm)", color=th["quiet"])
        ax.tick_params(colors=th["quiet"])
        ax.grid(axis="y", color=th["grid"], lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        leg = ax.legend(frameon=False, ncol=2, fontsize=9.5, loc="upper left", bbox_to_anchor=(0, 1.02))
        for t in leg.get_texts():
            t.set_color(th["quiet"])
        ax.set_ylim(0, 0.85)
        ax.set_title("New machine, 3 calibration tracks: lowest depth error of any physics model", loc="left",
                     fontweight="bold", color=th["fg"], fontsize=13)
        fig.savefig(OUT / f"new_machine_{name}.png", dpi=160, bbox_inches="tight", transparent=True)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--only", default="all", choices=["all", "charts", "3d", "gif"])
    args = ap.parse_args()
    bundle = args.bundle or sorted(Path("runs").glob("*_model_bundle/bundle"))[-1]
    OUT.mkdir(parents=True, exist_ok=True)
    T, Tl, T0, geo = field_fn(Predictor(bundle), CASE)
    import sys
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else "all"
    if only in ("all", "charts"):
        results_charts()
    if only in ("all", "3d"):
        meltpool_3d(T, Tl, T0, geo)
    if only in ("all", "gif"):
        laser_scan(T, Tl, T0)
    for f in sorted(OUT.iterdir()):
        print(f"{f}  {f.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
