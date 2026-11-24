"""Per-source loaders -> unified schema (see schema.py).

Each loader returns (frame, drops) where `drops` is a list of dicts
{"source", "native_id", "reason"} for every raw row that did NOT become a table row.
Nothing is dropped silently.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

Drops = list[dict]

# --------------------------------------------------------------------------- Akhavan 2023
# Akhavan et al., Sci. Data 10:776 (2023), doi:10.1038/s41597-023-02672-4,
# data doi:10.57760/sciencedb.07121. SS316L, Optomec LENS MTS 500 (1070 nm, <=500 W),
# 4-nozzle powder feed, 316L substrate.
AKHAVAN_PX_PER_MM = 1202.0  # paper: "The pixel-to-real scale for the microscope is 1 mm = 1202 pixels" (5X)
# paper Table 4 "Powder feed rate from RPM to g/min" (+/-0.2 g/min)
AKHAVAN_RPM_TO_GMIN = {
    0.5: 0.7, 1: 1.7, 2: 2.7, 3: 4.0, 4: 5.7, 5: 6.6, 6: 7.9,
    7: 9.2, 8: 10.5, 10: 14.1, 12: 17.0, 14: 18.9, 15: 20.1,
}


def _rpm_to_gmin(rpm: float) -> tuple[float, str | None]:
    xs = np.array(sorted(AKHAVAN_RPM_TO_GMIN))
    ys = np.array([AKHAVAN_RPM_TO_GMIN[x] for x in xs])
    if rpm in AKHAVAN_RPM_TO_GMIN:
        return AKHAVAN_RPM_TO_GMIN[rpm], None
    if rpm < xs[0]:
        return float(rpm * ys[0] / xs[0]), "feed_extrapolated"
    return float(np.interp(rpm, xs, ys)), "feed_interpolated"


def load_akhavan2023(path: Path) -> tuple[pd.DataFrame, Drops]:
    raw = pd.read_excel(path)
    raw["Sample ID"] = raw["Sample ID"].ffill()
    drops: Drops = []
    rows = []
    for _, r in raw.iterrows():
        nid = f"{r['Sample ID']}_{r['Section']}"
        geo = {k: pd.to_numeric(r[f"{k} (pixels)"], errors="coerce") for k in ("H", "W", "D")}
        flags = ["spot_unknown"]
        if any(pd.isna(v) for v in geo.values()):
            flags.append("missing_geometry")
        h, w, d = (geo[k] / AKHAVAN_PX_PER_MM if pd.notna(geo[k]) else np.nan for k in ("H", "W", "D"))
        if pd.notna(h) and h < 0:
            flags.append("height_negative")
        if pd.notna(h) and h == 0:
            flags.append("height_zero")
        if pd.notna(d) and d == 0:
            flags.append("depth_zero")
        feed, fflag = _rpm_to_gmin(float(r["Powder Feed Rate (rpm)"]))
        if fflag:
            flags.append(fflag)
        rows.append(
            dict(
                track_id=f"akhavan2023:{nid}",
                source="akhavan2023",
                group_id=f"akhavan2023:{r['Sample ID']}",  # sections of one printed part share a group
                material="SS316L",
                process="laser_powder_ded",
                machine="Optomec LENS MTS 500",
                P_W=float(r["Laser Power (W)"]),
                # Table 1 header "Print Speed (mm/min) 10-1000"; consistent with stated 40-100 J/mm
                v_mm_s=float(r["Print Speed (mm/min)"]) / 60.0,
                powder_feed_g_min=feed,
                width_mm=w,
                height_mm=h,
                depth_mm=d,
                flags=";".join(flags),
            )
        )
    return pd.DataFrame(rows), drops


# --------------------------------------------------------------------------- Feenstra 2021
# Feenstra, Molotnikov, Birbilis, Mater. Des. 198 (2021); data doi:10.17632/8nxk8f36j7.4.
# Trumpf TruLaser Cell 7040, single tracks, SEM cross-sections measured in ImageJ.
# Header says "(mm)" for height/depth/width but values (e.g. width 946, height 189) and the
# areas in um^2 (build area ~ 2/3*w*h) show they are micrometres -> divide by 1000.
FEENSTRA_MATERIAL = {"SS 316L": "SS316L", "Inconel 625": "IN625", "Hastelloy X": "HastelloyX"}


def load_feenstra2021(path: Path) -> tuple[pd.DataFrame, Drops]:
    raw = pd.read_excel(path)
    raw.columns = [c.strip() for c in raw.columns]
    drops: Drops = []
    rows = []
    for _, r in raw.iterrows():
        nid = str(int(r["Test Number"]))
        flags = []
        geo = [r["Height (mm)"], r["Depth (mm)"], r["Track Width (mm)"]]
        if any(pd.isna(g) for g in geo):
            flags.append("missing_geometry")
        if r["Type"] == "Excluded":
            flags.append("source_excluded")
        if pd.notna(r["Depth (mm)"]) and r["Depth (mm)"] == 0:
            flags.append("depth_zero")
        mat = FEENSTRA_MATERIAL[r["Material"]]
        rows.append(
            dict(
                track_id=f"feenstra2021:{nid}",
                source="feenstra2021",
                group_id=f"feenstra2021:{nid}",
                material=mat,
                process="laser_powder_ded",
                machine="Trumpf TruLaser Cell 7040",
                P_W=float(r["Laser Power (W)"]),
                v_mm_s=float(r["Scan Speed (mm/min)"]) / 60.0,
                spot_d_mm=float(r["Beam Diameter (mm)"]),
                powder_feed_g_min=r["Powder Depostion Rate (g/min)"],
                height_mm=r["Height (mm)"] / 1000.0,
                depth_mm=r["Depth (mm)"] / 1000.0,
                width_mm=r["Track Width (mm)"] / 1000.0,
                dilution_pct=r["Dilution (%)"],
                absorptivity_reported=r["Absorbtivity"],
                source_split=str(r["Type"]),
                flags=";".join(flags),
            )
        )
    # NOTE: columns H1..H12 and "Modelled ..." are the authors' ANN features/outputs -> not imported
    # (would leak model predictions into our inputs).
    return pd.DataFrame(rows), drops


# --------------------------------------------------------------------------- MeltpoolNet
# Akbari et al., Addit. Manuf. 55:102817 (2022); github.com/BaratiLab/MeltpoolNet (no licence file).
# Units (checked against rows): Power W, Velocity mm/s, beam D um, layer um, depth/width/length um.
MPN_PROCESS = {("DED", "LENS"): "laser_powder_ded", ("DED", "EBAM"): "ebeam_wire_ded",
               ("PBF", "SLM"): "lpbf", ("PBF", "EBM"): "ebm"}
MPN_MATERIAL = {"SS316L": "SS316L", "IN718": "IN718", "IN625": "IN625", "Ti-6Al-4V": "Ti6Al4V"}


def load_meltpoolnet(path: Path) -> tuple[pd.DataFrame, Drops]:
    raw = pd.read_csv(path)
    drops: Drops = []
    rows = []
    for i, r in raw.iterrows():
        key = (str(r["Process"]).strip(), str(r["Sub-process"]).strip())
        if key not in MPN_PROCESS:
            drops.append(dict(source="meltpoolnet", native_id=str(i), reason=f"unknown process {key}"))
            continue
        flags = []
        if pd.isna(r["beam D"]):
            flags.append("spot_unknown")
        if any(isinstance(r[c], str) and not r[c].replace(".", "", 1).isdigit()
               for c in ("density", "Cp", "k") if pd.notna(r[c])):
            flags.append("props_missing")
        mat = str(r["Material"]).strip()
        rows.append(
            dict(
                track_id=f"meltpoolnet:{i}",
                source="meltpoolnet",
                group_id=f"meltpoolnet:paper{r['paper ID']}",  # rows from one paper share a group
                material=MPN_MATERIAL.get(mat, mat),
                process=MPN_PROCESS[key],
                P_W=float(r["Power"]),
                v_mm_s=float(r["Velocity"]),
                spot_d_mm=r["beam D"] / 1000.0,
                powder_feed_g_min=r["powder flowrate"] if key[0] == "DED" else np.nan,
                layer_um=r["layer thickness"] if key[0] == "PBF" else np.nan,
                depth_mm=r["depth of meltpool"] / 1000.0,
                width_mm=r["width of melt pool"] / 1000.0,
                length_mm=r["length of melt pool"] / 1000.0,
                absorptivity_reported=pd.to_numeric(r["absorption coefficient"], errors="coerce"),
                flags=";".join(flags),
            )
        )
    return pd.DataFrame(rows), drops


LOADERS = {
    "akhavan2023": load_akhavan2023,
    "feenstra2021": load_feenstra2021,
    "meltpoolnet": load_meltpoolnet,
}
