"""Melt-pool geometry (width, depth) from a thermal PINN field by isotherm search."""

from __future__ import annotations

import math

import torch

from pinn_ded.pinn.thermal import ThermalPINN

GOLD = 0.5 * (math.sqrt(5.0) - 1.0)


@torch.no_grad()
def melt_pool_table(model: ThermalPINN, lpe, lq, lf, span=40.0, iters=24, zero=False, mfeat=None):
    """Vectorised over grid points (1-D tensors). Returns (w*, d*, peak T* * Q)."""
    n = lpe.shape[0]

    def T(xi, y, z):
        if zero:
            from pinn_ded.pinn.thermal import et_field
            return et_field(xi, y, z, torch.exp(lpe))
        return model.temperature(xi, y, z, lpe, lq, lf, mfeat)

    def peak(y, z):  # golden-section max over xi in [-span, 3]
        a, b = torch.full((n,), -span), torch.full((n,), 3.0)
        c, d = b - GOLD * (b - a), a + GOLD * (b - a)
        fc, fd = T(c, y, z), T(d, y, z)
        for _ in range(iters):
            left = fc > fd
            a, b = torch.where(left, a, c), torch.where(left, d, b)
            nc = torch.where(left, b - GOLD * (b - a), d)
            nd = torch.where(left, c, a + GOLD * (b - a))
            x = torch.where(left, nc, nd)
            fx = T(x, y, z)
            fc, fd = torch.where(left, fx, fd), torch.where(left, fc, fx)
            c, d = nc, nd
        return torch.maximum(fc, fd)

    thr = torch.exp(-lq)  # melt where T* >= 1/Q
    zeros = torch.zeros(n)
    p0 = peak(zeros, zeros)
    out = []
    for axis in ("y", "z"):
        lo, hi = zeros.clone(), torch.full((n,), span)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            val = peak(mid, zeros) if axis == "y" else peak(zeros, -mid)
            inside = val >= thr
            lo, hi = torch.where(inside, mid, lo), torch.where(inside, hi, mid)
        out.append(torch.where(p0 >= thr, 0.5 * (lo + hi), zeros))
    return 2.0 * out[0], out[1], p0 * torch.exp(lq)
