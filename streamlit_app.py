"""Melt Pool Predictor: Streamlit front end for the frozen physics-informed model (deploy branch).

    uv run streamlit run streamlit_app.py

Loads deploy/bundle (frozen hybrid_mm_v2 PINN + GBM baseline; see deploy/bundle/PROVENANCE.txt).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from pinn_ded.serve import TARGETS, Predictor  # noqa: E402

BUNDLE = ROOT / "deploy" / "bundle"
HEAT = LinearSegmentedColormap.from_list(
    "heat", ["#fbf3e4", "#f4cd96", "#e69655", "#c45828", "#78260e", "#3a1006"])

st.set_page_config(page_title="Melt Pool Predictor", layout="wide")


@st.cache_resource
def predictor() -> Predictor:
    return Predictor(BUNDLE)


pred = predictor()
machines = {m["label"]: m for m in pred.machines()}

st.title("Melt Pool Predictor")
st.caption("Physics-informed ML for laser DED single tracks · ME 323 Group 2 · frozen model: hybrid_mm_v2")

# ---------------------------------------------------------------- inputs
with st.sidebar:
    st.header("Process parameters")
    m = machines[st.selectbox("Machine", list(machines))]
    wire = m["feed"] == "wire"
    st.caption("Uncalibrated machine: η from the slider below; wire catchment 1.0." if wire else m["note"])
    mats = pred.materials()
    material = st.selectbox("Material", mats, index=mats.index("SS316L"), disabled=m["id"] != "trumpf",
                            help="Only the Trumpf (Feenstra) data covers several alloys.")
    if m["id"] != "trumpf":
        material = "SS316L"
    q = {"machine": m["id"], "material": material,
         "P_W": st.slider("Laser power (W)", 100, 4000, 800, 10),
         "v_mm_s": st.slider("Travel speed (mm/s)", 1.0, 40.0, 10.0, 0.5)}
    if m.get("default_spot_mm") is not None:
        q["spot_d_mm"] = st.slider("Spot diameter (mm)", 0.5, 5.0, float(m["default_spot_mm"]), 0.1)
    if wire:
        q["wire_feed_mm_s"] = st.slider("Wire feed speed (mm/s)", 2.0, 60.0, 20.0, 0.5)
        q["wire_d_mm"] = st.slider("Wire diameter (mm)", 0.6, 1.6, float(m.get("default_wire_d_mm", 1.0)), 0.1)
        q["eta"] = st.slider("Laser efficiency η (what-if)", 0.10, 0.70, float(m.get("default_eta", 0.3)), 0.01,
                             help="Unknown for an uncalibrated machine; default is the training prior mean. "
                                  "Predictions are very sensitive to it; lab calibration tracks fix it.")
    else:
        q["powder_feed_g_min"] = st.slider("Powder feed (g/min)", 0.3, 40.0, 8.0, 0.1)

try:
    r = pred.predict(q)
except (KeyError, ValueError, TypeError) as e:
    st.error(f"Bad input: {e}")
    st.stop()

# ---------------------------------------------------------------- results
p, g = r["pinn"], r["gbm"]
c1, c2, c3 = st.columns(3)
for col, key, label in ((c1, "width_mm", "Bead width"), (c2, "height_mm", "Bead height"),
                        (c3, "depth_mm", "Melt-pool depth")):
    col.metric(label, f"{p[key]:.2f} mm")
    col.caption(f"GBM baseline: {g[key]:.2f} mm")
st.caption("Large numbers: physics-informed PINN (frozen). Small: gradient-boosted trees baseline.")

out = {k: e for k, e in r["envelope"].items() if not e["inside"]}
if out:
    st.warning("Outside the training data range: " + "; ".join(
        f"{k.replace('_', ' ')} {e['value']:.1f} (data {e['min']:.1f}–{e['max']:.1f})" for k, e in out.items())
        + ". Treat as extrapolation.")
else:
    st.success("Inside the training data range.")

f = r["field"]
Tl, Tmin, Tmax = r["T_liquidus_K"], f["T_min"], f["T_max"]
dark = st.get_option("theme.base") == "dark"
fg = "#ecebe6" if dark else "#1d1d1b"


def style(ax):
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=fg, labelsize=8)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)


left, right = st.columns([1, 1])
with left:
    st.subheader("Cross-section")
    st.caption("Cut through the finished track: peak temperature reached as the laser passed (PINN). "
               "Outline = fusion boundary (liquidus); bead cap from mass balance.")
    cs = f["cross"]
    T = np.array(cs["T"]).T  # rows z, cols y
    y, z = np.array(cs["y_mm"]), np.array(cs["z_mm"])
    fig, ax = plt.subplots(figsize=(5, 4), facecolor="none")
    ax.pcolormesh(y, z, T, cmap=HEAT, vmin=Tmin, vmax=Tmax, shading="nearest")
    ax.contour(y, z, T, levels=[Tl], colors=[fg], linewidths=1.8)
    w, h = p["width_mm"], max(p["height_mm"], 0.0)
    yb = np.linspace(-w / 2, w / 2, 80)
    ax.fill_between(yb, 0, h * (1 - (2 * yb / w) ** 2), color="#9c988e", ec=fg, lw=1)
    ax.axhline(0, color="#8f8b80", lw=0.8)
    ax.set_xlabel("y (mm)")
    ax.set_ylabel("z (mm)")
    style(ax)
    st.pyplot(fig)
with right:
    st.subheader("Top surface temperature")
    st.caption("Laser at x = 0 moving to +x; outline = above the liquidus.")
    tp = f["top"]
    T = np.array(tp["T"]).T  # rows y, cols x
    x, y = np.array(tp["x_mm"]), np.array(tp["y_mm"])
    fig, ax = plt.subplots(figsize=(5, 4), facecolor="none")
    im = ax.pcolormesh(x, y, T, cmap=HEAT, vmin=Tmin, vmax=Tmax, shading="nearest")
    ax.contour(x, y, T, levels=[Tl], colors=[fg], linewidths=1.8)
    ax.plot(0, 0, "o", color=fg, ms=4)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    style(ax)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.18)
    cb.set_label("Temperature (K), clipped at 1.6 T_liquidus", color=fg, fontsize=8)
    cb.ax.tick_params(colors=fg, labelsize=7)
    st.pyplot(fig)

st.subheader("Physics numbers")
d = r["dimensionless"]
nums = {"Péclet number vσ/α": f"{d['Pe']:.3f}", "Power number Q": f"{d['Q']:.1f}",
        "Liquid conductivity factor": f"{d['f_liquid']:.2f}", "Linear energy P/v": f"{r['linear_energy_J_mm']:.1f} J/mm",
        "Mass feed": f"{r['inputs']['powder_feed_g_min']:.2f} g/min", "Liquidus": f"{Tl:.0f} K"}
cols = st.columns(3)
for i, (k, v) in enumerate(nums.items()):
    cols[i % 3].metric(k, v)

# ---------------------------------------------------------------- batch
st.subheader("Batch prediction")
st.caption("CSV columns: P_W, v_mm_s, spot_d_mm and wire_feed_mm_s (Meltio) or powder_feed_g_min; optional machine, "
           "material, wire_d_mm, eta. Rows without a machine use the one selected in the sidebar (and its η).")
up = st.file_uploader("Upload CSV", type="csv")
if up is not None:
    df = pd.read_csv(up)
    rows = []
    for _, row in df.iterrows():
        qq = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        qq["machine"] = qq.get("machine") or m["id"]
        if wire and qq.get("eta") is None:
            qq["eta"] = q["eta"]
        qq.setdefault("wire_d_mm", q.get("wire_d_mm", 1.0))
        try:
            pr = pred.predict_geometry(qq)
            rows.append({**row.to_dict(), **{f"pinn_{t}": pr["pinn"][t] for t in TARGETS},
                         **{f"gbm_{t}": pr["gbm"][t] for t in TARGETS}, "error": ""})
        except (KeyError, ValueError, TypeError) as e:
            rows.append({**row.to_dict(), "error": str(e)})
    res = pd.DataFrame(rows)
    st.dataframe(res, use_container_width=True)
    buf = io.StringIO()
    res.to_csv(buf, index=False)
    st.download_button("Download predictions.csv", buf.getvalue(), "predictions.csv", "text/csv")
