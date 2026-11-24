"""Run directory + provenance helpers (every run explains itself).

runs/<YYYYmmdd-HHMMSS>_<name>/  git.txt command.txt config.json data.json deps/ env.txt run.log
Debug runs (name starts with 'debug_') go under runs/debug/ and also get git.diff.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _git(*a: str) -> str:
    r = subprocess.run(["git", *a], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    return _git("rev-parse", "HEAD")


def code_dirty() -> str:
    return _git("status", "--porcelain", "src", "scripts", "configs", "pyproject.toml", "uv.lock")


def start_run(name: str, config: dict, data_files: dict[str, str], launcher: str) -> tuple[Path, logging.Logger]:
    debug = name.startswith("debug_")
    dirty = code_dirty()
    if dirty and not debug:
        sys.exit(f"Refusing real run with uncommitted code:\n{dirty}\nCommit first, or name the run debug_*.")
    base = Path("runs/debug" if debug else "runs")
    run_dir = base / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)

    commit = git_commit()
    (run_dir / "git.txt").write_text(
        f"commit: {commit}\nbranch: {_git('rev-parse', '--abbrev-ref', 'HEAD')}\n"
        f"remote: {_git('remote', 'get-url', 'origin')}\nstatus:\n{_git('status', '--porcelain')}\n")
    if debug:
        (run_dir / "git.diff").write_text(_git("diff", "HEAD"))
    (run_dir / "command.txt").write_text(f"cwd: {os.getcwd()}\ncmd: {' '.join(sys.argv)}\n")
    (run_dir / "launch").mkdir()
    shutil.copy2(launcher, run_dir / "launch" / Path(launcher).name)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "deps").mkdir()
    for f in ("pyproject.toml", "uv.lock"):
        shutil.copy2(f, run_dir / "deps" / f)
    freeze = subprocess.run(["uv", "pip", "freeze"], capture_output=True, text=True).stdout
    (run_dir / "deps" / "freeze.txt").write_text(freeze)
    (run_dir / "env.txt").write_text(f"python: {sys.version}\nplatform: {platform.platform()}\n")

    data = {}
    for split, rel in data_files.items():
        p = Path(rel)
        data[split] = dict(path=rel, abspath=str(p.resolve()), sha256=sha256(p), bytes=p.stat().st_size,
                           mtime=p.stat().st_mtime)
        if p.stat().st_size < 10_000_000:
            (run_dir / "data").mkdir(exist_ok=True)
            shutil.copy2(p, run_dir / "data" / p.name)
    (run_dir / "data.json").write_text(json.dumps(data, indent=2))

    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(run_dir / "run.log"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.info("run_dir=%s commit=%s dirty=%s", run_dir, commit, bool(dirty))
    for split, d in data.items():
        log.info("data[%s] %s sha256=%s", split, d["path"], d["sha256"][:12])
    return run_dir, log


class JsonlWriter:
    """Append-and-flush JSONL writer (results survive crashes)."""

    def __init__(self, path: Path):
        self.f = Path(path).open("a")

    def write(self, rec: dict) -> None:
        self.f.write(json.dumps(rec, default=float) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()
