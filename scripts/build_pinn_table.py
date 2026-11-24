"""Tabulate dimensionless melt-pool width/depth from a trained thermal PINN.

    uv run python scripts/build_pinn_table.py --run runs/<ts>_pinn_v1 [--ckpt best.pt] [--zero]

For every (Pe, Q, f_liq) on a log grid: w* = 2 max{y : max_xi T*(xi, y, 0) >= 1/Q},
d* = max{d : max_xi T*(xi, 0, -d) >= 1/Q} (lengths in units of sigma). --zero tabulates the Eagar-Tsai
backbone alone (B = 0), which must reproduce the closed-form solver (a pipeline check).
Writes <run>/tables/melt_pool_<ckpt|zero>.npz (+ a .json with provenance).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from pinn_ded.pinn.geometry import melt_pool_table
from pinn_ded.pinn.thermal import ThermalPINN


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--zero", action="store_true")
    ap.add_argument("--n-pe", type=int, default=28)
    ap.add_argument("--n-q", type=int, default=28)
    ap.add_argument("--f", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0, 4.0])
    args = ap.parse_args()
    run = Path(args.run)
    ck_path = run / "checkpoints" / args.ckpt
    ck = torch.load(ck_path, weights_only=False)
    cfg = ck["config"]
    rg = cfg["ranges"]
    model = ThermalPINN(**cfg["model"], log_pe_range=tuple(map(math.log, rg["pe"])),
                        log_q_range=tuple(map(math.log, rg["q"])), log_f_range=tuple(map(math.log, rg["f_liq"])))
    model.load_state_dict(ck["model"])
    model.eval()
    torch.set_num_threads(cfg["train"]["threads"])

    lpe_g = np.linspace(math.log(rg["pe"][0]), math.log(rg["pe"][1]), args.n_pe)
    lq_g = np.linspace(math.log(rg["q"][0]), math.log(rg["q"][1]), args.n_q)
    lf_g = np.log(np.array(args.f))
    P, Qg, F = np.meshgrid(lpe_g, lq_g, lf_g, indexing="ij")
    t0 = time.time()
    w, d, peak = melt_pool_table(model, *(torch.tensor(a.ravel(), dtype=torch.float32) for a in (P, Qg, F)),
                                 zero=args.zero)
    shape = P.shape
    tag = "zero" if args.zero else Path(args.ckpt).stem
    out = run / "tables"
    out.mkdir(exist_ok=True)
    np.savez(out / f"melt_pool_{tag}.npz", log_pe=lpe_g, log_q=lq_g, log_f=lf_g, w=w.numpy().reshape(shape),
             d=d.numpy().reshape(shape), peak_over_melt=peak.numpy().reshape(shape))
    h = hashlib.sha256(ck_path.read_bytes()).hexdigest()
    meta = dict(run=str(run), checkpoint=str(ck_path), checkpoint_sha256=h, step=ck.get("step"), zero=args.zero,
                grid=dict(n_pe=args.n_pe, n_q=args.n_q, f=args.f), seconds=time.time() - t0)
    (out / f"melt_pool_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}/melt_pool_{tag}.npz in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
