import math

import numpy as np
import torch

from pinn_ded.physics.eagar_tsai import temperature_rise
from pinn_ded.pinn.thermal import Physics, Properties, ThermalPINN, et_field, et_field_and_grad

torch.set_default_dtype(torch.float64)


def test_et_field_matches_numpy_eagar_tsai():
    # dimensional numpy ET with k = rho = cp = 1, sigma = 1, v = Pe, eta P = 1 is exactly G
    for pe in (0.05, 0.5, 3.0):
        for xi, y, z in [(-1.0, 0.5, -0.3), (0.5, 0.0, -1.0), (-4.0, 1.0, 0.0)]:
            ref = temperature_rise(xi, y, z, 1.0, pe, 1.0, 1.0, 1.0, 1.0, 1.0)
            g = et_field(*(torch.tensor(float(a)) for a in (xi, y, z, pe))).item()
            assert abs(g - ref) / ref < 1e-3, (pe, xi, y, z, g, ref)


def _laplacian(xi, y, z, pe):
    xi, y, z = (v.clone().requires_grad_(True) for v in (xi, y, z))
    g = et_field(xi, y, z, pe)
    d = torch.autograd.grad(g.sum(), (xi, y, z), create_graph=True)
    lap = sum(torch.autograd.grad(d[i].sum(), v, retain_graph=True)[0] for i, v in enumerate((xi, y, z)))
    return g, d, lap


def test_backbone_solves_linear_pde_and_flux_bc():
    rng = np.random.default_rng(0)
    n = 200
    xi = torch.tensor(rng.uniform(-6, 3, n))
    y = torch.tensor(rng.uniform(0, 4, n))
    z = torch.tensor(-rng.uniform(0.2, 4, n))
    pe = torch.tensor(np.exp(rng.uniform(np.log(0.01), np.log(10), n)))
    g, d, lap = _laplacian(xi, y, z, pe)
    rel = (lap + pe * d[0]).abs() / (d[0].abs() + d[1].abs() + d[2].abs() + g)
    assert rel.max() < 1e-4, rel.max()
    # flux BC at the surface: dG/dz (z -> 0-) = q*
    xs, ys = torch.tensor([0.0, 0.7, -1.5]), torch.tensor([0.0, 0.3, 1.0])
    q = torch.exp(-(xs**2 + ys**2) / 2) / (2 * math.pi)
    # approach the surface: one-sided derivative converges to q* linearly in |z|
    errs = []
    for zz in (-4e-2, -2e-2, -1e-2):
        zs = torch.full_like(xs, zz, requires_grad=True)
        gz = torch.autograd.grad(et_field(xs, ys, zs, torch.full_like(xs, 0.5)).sum(), zs)[0]
        errs.append(((gz - q).abs() / q).max().item())
    assert errs[-1] < 0.03 and errs[0] > errs[1] > errs[2], errs


class _ConstProps(Properties):
    """316L-shaped object but with constant properties and no latent heat."""

    def __init__(self):
        super().__init__("SS316L")

    def k(self, T, f_liq):
        return torch.full_like(T, 26.0)

    def rho_cp_app(self, T):
        return torch.full_like(T, 26.0 / 5.6e-6)

    def reference(self, T_ref):
        return 26.0, 7600.0, 26.0 / 5.6e-6 / 7600.0


def test_zero_correction_has_zero_residual_for_linear_physics():
    phys = Physics(_ConstProps(), T0=298.15, T_ref=1000.0, h_conv=0.0, emissivity=0.0)
    model = ThermalPINN().double()  # last layer zero-initialised -> B = 0
    rng = np.random.default_rng(1)
    n = 128
    xi = torch.tensor(rng.uniform(-5, 2, n))
    y = torch.tensor(rng.uniform(0, 3, n))
    z = torch.tensor(-rng.uniform(0.3, 3, n))
    lp = torch.tensor(rng.uniform(np.log(0.01), np.log(10), n))
    lq = torch.tensor(rng.uniform(0, np.log(100), n))
    lf = torch.zeros(n)
    Gd = et_field_and_grad(xi, y, z, torch.exp(lp))
    r = phys.interior(model, xi, y, z, lp, lq, lf, Gd[:, 0], Gd[:, 1:])
    assert r.abs().max() < 1e-4, r.abs().max()
    xs, ys = torch.tensor(rng.uniform(-3, 1, n)), torch.tensor(rng.uniform(0, 2, n))
    Gs = et_field_and_grad(xs, ys, torch.zeros(n), torch.exp(lp))
    rs = phys.surface(model, xs, ys, lp, lq, lf, Gs[:, 0], Gs[:, 1:], torch.tensor(5e-4))
    assert rs.abs().max() < 1e-3, rs.abs().max()


def test_properties_are_physical():
    p = Properties("SS316L")
    T = torch.linspace(300, 2500, 200)
    k = p.k(T, torch.tensor(1.0))
    assert (k > 10).all() and (k < 40).all()
    # latent heat integrates to L (per unit mass, divide by a nominal rho)
    rc = p.rho_cp_app(T)
    assert rc.max() > 3 * rc[0]
