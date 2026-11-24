"""Fingerprint everything under data/raw/ into data/manifest.json (committed; raw data is not).

    uv run python scripts/hash_raw.py

Tabular files get a full sha256. Image folders get a sha256 of the sorted (relpath, size) list
plus count and total bytes, so a changed/missing image is detectable without hashing 500 MB.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

RAW = Path("data/raw")
TABULAR = {".csv", ".xlsx", ".xls", ".json", ".jsonl", ".py", ".txt", ".log"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entries = {}
    for src in sorted(d for d in RAW.iterdir() if d.is_dir()):
        files, bulk = [], {}
        for p in sorted(src.rglob("*")):
            if not p.is_file() or p.name == ".DS_Store":
                continue
            rel = p.relative_to(RAW).as_posix()
            if p.suffix.lower() in TABULAR:
                files.append(dict(path=rel, bytes=p.stat().st_size, sha256=sha256(p)))
            else:
                bulk.setdefault(p.parent.relative_to(RAW).as_posix(), []).append((rel, p.stat().st_size))
        folders = []
        for folder, items in bulk.items():
            listing = "\n".join(f"{r}\t{s}" for r, s in items).encode()
            folders.append(dict(path=folder, n_files=len(items), total_bytes=sum(s for _, s in items),
                                listing_sha256=hashlib.sha256(listing).hexdigest()))
        entries[src.name] = dict(files=files, bulk_folders=folders)
    out = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), sources=entries)
    Path("data/manifest.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (len(v["files"]), [f["n_files"] for f in v["bulk_folders"]]) for k, v in entries.items()}))


if __name__ == "__main__":
    main()
