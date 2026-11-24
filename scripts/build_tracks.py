"""Build the unified single-track table from raw sources.

    uv run python scripts/build_tracks.py --config configs/data.json

Writes (never overwrites an existing version; bump "version" in the config instead):
    <out_dir>/tracks_<version>.csv
    <out_dir>/tracks_<version>.provenance.json   input sha256, counts, git commit
    <out_dir>/tracks_<version>.dropped.jsonl     every raw row not in the table, with reason
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pinn_ded.data.schema import FLAG_DOCS, conform
from pinn_ded.data.sources import LOADERS


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*a):
        r = subprocess.run(["git", *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "src", "scripts", "configs"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"tracks_{cfg['version']}"
    csv_path = stem.with_suffix(".csv")
    if csv_path.exists():
        sys.exit(f"{csv_path} exists; bump 'version' in the config instead of overwriting")

    frames, inputs = [], []
    drop_path = Path(f"{stem}.dropped.jsonl")
    with drop_path.open("w") as dropf:
        for key, rel in cfg["sources"].items():
            p = Path(rel)
            df, drops = LOADERS[key](p)
            for d in drops:
                dropf.write(json.dumps(d) + "\n")
            dropf.flush()
            inputs.append(dict(source=key, path=rel, abspath=str(p.resolve()), sha256=sha256(p),
                               bytes=p.stat().st_size, rows_out=len(df), rows_dropped=len(drops)))
            print(f"[{key}] rows={len(df)} dropped={len(drops)}")
            frames.append(df)

    table = pd.concat(frames, ignore_index=True)
    key = ["source", "material", "process", "P_W", "v_mm_s", "spot_d_mm", "powder_feed_g_min", "wire_feed_mm_s"]
    for c in key:
        if c not in table:
            table[c] = float("nan")
    table["param_group"] = "pg" + table.groupby(key, dropna=False, sort=True).ngroup().astype(str).str.zfill(5)
    table = conform(table)
    table.to_csv(csv_path, index=False)

    flag_counts = (table["flags"].fillna("").str.split(";").explode().loc[lambda s: s != ""]
                   .value_counts().to_dict())
    prov = dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        config=cfg,
        git=git_state(),
        inputs=inputs,
        output=dict(path=str(csv_path), sha256=sha256(csv_path), rows=len(table),
                    unique_param_groups=int(table["param_group"].nunique())),
        counts_by_source_process_material=(
            table.groupby(["source", "process", "material"]).size().rename("n").reset_index().to_dict("records")),
        non_null_targets=table[["width_mm", "height_mm", "depth_mm", "length_mm"]].notna().sum().to_dict(),
        flag_counts=flag_counts,
        flag_docs=FLAG_DOCS,
    )
    Path(f"{stem}.provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    print(f"wrote {csv_path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
