"""Unified single-track table schema shared by every data source.

One row = one deposited single track (or one cross-section at one parameter set).
All units are SI-ish engineering units fixed here, so loaders convert on the way in.
"""

from __future__ import annotations

import pandas as pd

# column -> (dtype, unit/description)
COLUMNS: dict[str, tuple[str, str]] = {
    "track_id": ("string", "globally unique id: <source>:<native id>"),
    "source": ("string", "dataset key, e.g. akhavan2023"),
    "group_id": ("string", "leakage group: rows sharing a group must sit in the same split"),
    "param_group": ("string", "rows with identical (source, material, process, P, v, spot, feed); "
                              "use for leakage-free splits (repeats must not straddle train/test)"),
    "material": ("string", "canonical alloy name, e.g. SS316L"),
    "process": ("string", "laser_powder_ded | laser_wire_ded | lpbf | ebeam_wire_ded | ebm"),
    "machine": ("string", "machine model if known"),
    "P_W": ("float64", "laser (beam) power [W]"),
    "v_mm_s": ("float64", "travel / scan speed [mm/s]"),
    "spot_d_mm": ("float64", "beam spot diameter at the work surface [mm]; NaN if unknown"),
    "powder_feed_g_min": ("float64", "powder mass flow [g/min] (powder DED)"),
    "wire_feed_mm_s": ("float64", "wire feed speed [mm/s] (wire DED)"),
    "wire_d_mm": ("float64", "wire diameter [mm] (wire DED)"),
    "layer_um": ("float64", "powder layer thickness [um] (LPBF)"),
    "width_mm": ("float64", "track / melt-pool width [mm]"),
    "height_mm": ("float64", "bead height above substrate surface [mm]"),
    "depth_mm": ("float64", "penetration depth below substrate surface [mm]"),
    "length_mm": ("float64", "melt-pool length [mm]"),
    "dilution_pct": ("float64", "dilution [%] as reported (penetration area / total area)"),
    "absorptivity_reported": ("float64", "absorptivity value given by the source (not ground truth)"),
    "source_split": ("string", "the source's own train/test tag if any"),
    "flags": ("string", "';'-joined quality flags (see FLAG_DOCS)"),
}

FLAG_DOCS = {
    "spot_unknown": "spot diameter not reported by the source",
    "feed_interpolated": "powder feed converted rpm->g/min by linear interpolation in the source table",
    "feed_extrapolated": "powder feed below the table range; extrapolated linearly through the origin",
    "height_negative": "measured height < 0 (track surface below substrate); kept as reported",
    "height_zero": "measured height == 0",
    "depth_zero": "measured depth == 0 (no penetration; lack-of-fusion candidate)",
    "missing_geometry": "one or more of width/height/depth missing in the source",
    "source_excluded": "row tagged 'Excluded' by the source (no measurements; likely failed deposit)",
    "props_missing": "source material property columns contained non-numeric placeholders",
}


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=t) for c, (t, _) in COLUMNS.items()})


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing schema columns, order them, cast dtypes, and validate."""
    out = df.copy()
    for c, (t, _) in COLUMNS.items():
        if c not in out:
            out[c] = pd.Series([float("nan") if t == "float64" else pd.NA] * len(out), dtype=t, index=out.index)
    out = out[list(COLUMNS)]
    for c, (t, _) in COLUMNS.items():
        out[c] = out[c].astype(t)
    validate(out)
    return out


def validate(df: pd.DataFrame) -> None:
    assert df["track_id"].is_unique, "duplicate track_id"
    for c in ("track_id", "source", "group_id", "material", "process"):
        assert df[c].notna().all(), f"null in required column {c}"
    for c in ("P_W", "v_mm_s"):
        bad = df[c].notna() & (df[c] <= 0)
        assert not bad.any(), f"non-positive {c} in {df.loc[bad, 'track_id'].tolist()[:5]}"
    for c in ("width_mm", "length_mm", "spot_d_mm"):
        bad = df[c].notna() & (df[c] < 0)
        assert not bad.any(), f"negative {c}"
