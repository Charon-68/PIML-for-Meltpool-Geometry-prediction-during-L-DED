"""Collocation pools and parameter sampling for the thermal PINN (shared by training and hybrid fitting)."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from pinn_ded.pinn.thermal import et_field_and_grad


def make_pool(cfg: dict, n_int: int, n_surf: int, seed: int, log) -> dict[str, torch.Tensor]:
    """Collocation points in dimensionless coords: radius log-uniform around the spot (dense near the source,
    reaching the far field), direction uniform on the quarter-sphere y >= 0, z <= 0; plus surface points."""
    rng = np.random.default_rng(seed)
    pc, rg = cfg["pool"], cfg["ranges"]
    lpe = lambda n: rng.uniform(math.log(rg["pe"][0]), math.log(rg["pe"][1]), n)  # noqa: E731
    r = np.exp(rng.uniform(math.log(pc["r_min"]), math.log(pc["r_max"]), n_int))
    v = rng.normal(size=(n_int, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v[:, 1], v[:, 2] = np.abs(v[:, 1]), -np.abs(v[:, 2])
    # bias the trailing side (the melt pool and wake sit at xi < 0)
    v[:, 0] = np.where(rng.random(n_int) < 0.3, -np.abs(v[:, 0]), v[:, 0])
    xi, y, z = (r[:, None] * v).T
    rs = np.exp(rng.uniform(math.log(pc["r_min"]), math.log(pc["r_max"]), n_surf))
    phi = rng.uniform(0, math.pi, n_surf)
    xs, ys = rs * np.cos(phi), rs * np.sin(phi)
    t = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    pool = {}
    for name, (a, b, c, lp) in {"int": (xi, y, z, lpe(n_int)), "surf": (xs, ys, np.zeros(n_surf), lpe(n_surf))}.items():
        Gd = et_field_and_grad(t(a), t(b), t(c), torch.exp(t(lp)))
        keep = Gd[:, 0] > 1e-10  # far-field points where the backbone underflows carry no information
        log.info("pool[%s] seed=%d: %d points, dropped %d with G <= 1e-10 (far field)", name, seed, len(a),
                 int((~keep).sum()))
        pool[name] = {k: vv[keep].float() for k, vv in
                      {"xi": t(a), "y": t(b), "z": t(c), "lpe": t(lp), "G": Gd[:, 0], "dG": Gd[:, 1:]}.items()}
    h = hashlib.sha256()
    for name in sorted(pool):
        for k in sorted(pool[name]):
            h.update(pool[name][k].numpy().tobytes())
    pool["sha256"] = h.hexdigest()
    return pool


def sample_params(n, cfg, gen):
    rg = cfg["ranges"]
    u = torch.rand(n, 2, generator=gen)
    lq = math.log(rg["q"][0]) + u[:, 0] * (math.log(rg["q"][1]) - math.log(rg["q"][0]))
    lf = math.log(rg["f_liq"][0]) + u[:, 1] * (math.log(rg["f_liq"][1]) - math.log(rg["f_liq"][0]))
    return lq, lf
