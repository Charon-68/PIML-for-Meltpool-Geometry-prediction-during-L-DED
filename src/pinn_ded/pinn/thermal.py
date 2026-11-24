"""Dimensionless, parametric thermal PINN for a moving Gaussian laser on a semi-infinite substrate.

Frame and scales (laser moves in +x; xi = x - v t; body occupies z <= 0; symmetric in y):
    lengths  x* = x / sigma            (sigma = Gaussian std of the beam, 1/e^2 radius = 2 sigma)
    temp     T* = (T - T0) / Theta,    Theta = eta P / (k0 sigma)
    Peclet   Pe = v sigma / alpha0,    alpha0 = k0 / (rho0 cp0) at the reference temperature
    power    Q  = Theta / (T_liq - T0) -> the melt pool is {T* >= 1/Q}

Steady energy balance in the laser frame (T-dependent properties, apparent heat capacity for latent heat):
    div*( kappa(T) grad* T* ) + Pe * C(T) dT*/dxi* = 0,   kappa = k/k0,  C = rho cp_app / (rho0 cp0)
Surface z* = 0:
    kappa(T) dT*/dz* = q*(r*) - sigma / (k0 Theta) [ h (T - T0) + eps sigma_SB (T^4 - T0^4) ],
    q*(r*) = exp(-r*^2 / 2) / (2 pi)
Far field: T* -> 0.

With constant properties and no surface losses, the exact solution is the dimensionless Eagar-Tsai field
    G(x*; Pe) = 2 / (4 pi)^{3/2} int_0^inf t^{-1/2} (t + 1/2)^{-1}
                exp[-((xi* + Pe t)^2 + y*^2) / (4 (t + 1/2)) - z*^2 / (4 t)] dt,
which satisfies lap G + Pe dG/dxi = 0 and dG/dz = q* at z = 0. The PINN uses it as a hard backbone:
    T* = G(x*; Pe) * exp(B),   B = b_max * tanh(NN(x*, Pe, Q, f_liq)),
so B = 0 recovers Eagar-Tsai exactly, and the network only learns the (bounded) distortion caused by
temperature-dependent properties, latent heat, liquid conductivity enhancement f_liq and surface losses.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from pinn_ded.materials import load as load_material

SIGMA_SB = 5.670374419e-8

# ------------------------------------------------------------------------------ ET backbone (torch)
_T_LO, _T_HI, _NQ = 1e-8, 1e9, 256  # covers Pe ~1e-3..20; 256 nodes -> lap G + Pe dG/dxi rel. err ~1e-6
_gx, _gw = np.polynomial.legendre.leggauss(_NQ)
_U = np.log(_T_LO) + 0.5 * (np.log(_T_HI) - np.log(_T_LO)) * (_gx + 1.0)
_W = 0.5 * (np.log(_T_HI) - np.log(_T_LO)) * _gw
_PREF = 2.0 / (4.0 * math.pi) ** 1.5


def et_field(xi: torch.Tensor, y: torch.Tensor, z: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
    """Dimensionless Eagar-Tsai temperature G(x*; Pe). Inputs broadcast; differentiable (autograd)."""
    t = torch.exp(torch.as_tensor(_U, dtype=xi.dtype, device=xi.device))
    w = torch.as_tensor(_W, dtype=xi.dtype, device=xi.device)
    xi, y, z, pe = (a.unsqueeze(-1) for a in torch.broadcast_tensors(xi, y, z, pe))
    th = t + 0.5
    E = -((xi + pe * t) ** 2 + y**2) / (4.0 * th) - z**2 / (4.0 * t)
    # integrand in u = ln t: t * t^{-1/2} (t + 1/2)^{-1} exp(E)
    return _PREF * (torch.sqrt(t) / th * torch.exp(E) * w).sum(-1)


def et_field_and_grad(xi, y, z, pe, chunk: int = 20000):
    """G and dG/d(xi, y, z) for a pool of points (computed once; no graph kept).

    On the surface (z == 0) the normal derivative is a singular limit that autograd evaluates as 0, so it is
    replaced by its exact value dG/dz = q*(r) (the flux condition G satisfies by construction)."""
    outs = []
    for s in range(0, xi.shape[0], chunk):
        a, b, c = (v[s:s + chunk].detach().clone().requires_grad_(True) for v in (xi, y, z))
        g = et_field(a, b, c, pe[s:s + chunk])
        ga, gb, gc = torch.autograd.grad(g.sum(), (a, b, c))
        surf = c.detach() == 0
        q = torch.exp(-(a.detach() ** 2 + b.detach() ** 2) / 2.0) / (2.0 * math.pi)
        gc = torch.where(surf, q, gc)
        outs.append(torch.stack([g.detach(), ga, gb, gc], -1))
    return torch.cat(outs)


# ------------------------------------------------------------------------------ material properties
class Properties(nn.Module):
    """k(T), rho(T) cp_app(T) from materials/<name>.json, as torch functions of absolute T [K].

    Solid fits are evaluated up to their validity limit, held flat (value at the limit) up to T_solidus,
    and blended to liquid values held at their T_liquidus value; the liquid conductivity is multiplied by
    f_liq (enhanced-conductivity stand-in for Marangoni convection). Latent heat enters as a Gaussian
    apparent heat capacity centred mid-mushy-zone with std = max((Tl - Ts)/4, mush_min_K).
    """

    def __init__(self, material: str, mush_min_K: float = 25.0):
        super().__init__()
        m = load_material(material)
        s = m["solid_fits"]
        self.ck, self.ccp, self.crho = (s[n]["poly_in_T"] for n in ("k", "cp", "rho"))
        self.T_fit_hi = s["valid_T_K"][1]
        self.Ts, self.Tl = m["T_solidus_K"]["value"], m["T_liquidus_K"]["value"]
        self.L = m["latent_heat_J_kg"]["value"]
        self.mush_std = max((self.Tl - self.Ts) / 4.0, mush_min_K)
        self.T_mid = 0.5 * (self.Ts + self.Tl)

    @staticmethod
    def _poly(c, T):
        return sum(ci * T**i for i, ci in enumerate(c))

    def _solid(self, c, T):
        return self._poly(c, torch.clamp(T, max=self.T_fit_hi))

    def k(self, T, f_liq):
        ks = self._solid(self.ck, T)
        kl = self._poly(self.ck, torch.as_tensor(self.T_fit_hi)) * f_liq
        lam = torch.sigmoid((T - self.T_mid) / self.mush_std)  # smooth solid -> liquid blend
        return (1 - lam) * ks + lam * kl

    def rho_cp_app(self, T):
        rho = self._solid(self.crho, T)
        cp = self._solid(self.ccp, T)
        latent = self.L * torch.exp(-0.5 * ((T - self.T_mid) / self.mush_std) ** 2) / (
            self.mush_std * math.sqrt(2 * math.pi))
        return rho * (cp + latent)

    def reference(self, T_ref: float) -> tuple[float, float, float]:
        T = torch.as_tensor(float(T_ref), dtype=torch.float64)
        return (float(self._solid(self.ck, T)), float(self._solid(self.crho, T)), float(self._solid(self.ccp, T)))


# ------------------------------------------------------------------------------ network
class ThermalPINN(nn.Module):
    """T* = G(x*; Pe) * exp(b_max * tanh(NN)). Inputs to NN: squashed coords, y^2 (symmetry), log params."""

    def __init__(self, width: int = 64, depth: int = 5, b_max: float = 2.0,
                 log_pe_range=(math.log(5e-3), math.log(20.0)), log_q_range=(math.log(0.5), math.log(300.0)),
                 log_f_range=(0.0, math.log(4.0)), n_mat_feat: int = 0):
        super().__init__()
        self.b_max = b_max
        self.n_mat_feat = n_mat_feat  # 0 -> single-material v1 network (identical behaviour)
        self.ranges = torch.tensor([log_pe_range, log_q_range, log_f_range], dtype=torch.float32)
        layers, d_in = [], 6 + n_mat_feat
        for i in range(depth):
            layers += [nn.Linear(d_in if i == 0 else width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)  # start exactly at Eagar-Tsai (B = 0)
        nn.init.zeros_(self.net[-1].bias)

    def _norm(self, v, i):
        lo, hi = self.ranges[i]
        return 2.0 * (v - lo) / (hi - lo) - 1.0

    def correction(self, xi, y, z, log_pe, log_q, log_f, mfeat=None):
        cols = [torch.asinh(xi / 2.0), torch.asinh(y**2 / 4.0), torch.asinh(z / 2.0),
                self._norm(log_pe, 0), self._norm(log_q, 1), self._norm(log_f, 2)]
        feats = torch.stack(cols, -1)
        if self.n_mat_feat:
            feats = torch.cat([feats, mfeat.expand(*feats.shape[:-1], self.n_mat_feat)], -1)
        return self.b_max * torch.tanh(self.net(feats).squeeze(-1))

    def temperature(self, xi, y, z, log_pe, log_q, log_f, mfeat=None):
        """T* at arbitrary points (computes the ET backbone on the fly)."""
        g = et_field(xi, y, z, torch.exp(log_pe))
        return g * torch.exp(self.correction(xi, y, z, log_pe, log_q, log_f, mfeat))

    def load_v1(self, state: dict) -> None:
        """Warm start from a single-material network: copy all weights, zero the material-input columns, so
        the multi-material model starts as the v1 field for every alloy."""
        own = self.state_dict()
        for k, v in state.items():
            if k == "net.0.weight" and own[k].shape != v.shape:
                w = torch.zeros_like(own[k])
                w[:, : v.shape[1]] = v
                own[k] = w
            else:
                own[k] = v
        self.load_state_dict(own)


class Physics:
    """Residuals of the dimensionless problem for a batch of pool points with precomputed G, grad G."""

    def __init__(self, props: Properties, T0: float, T_ref: float, h_conv: float, emissivity: float):
        self.p = props
        self.T0 = T0
        self.k0, self.rho0, self.cp0 = props.reference(T_ref)
        self.dTm = props.Tl - T0
        self.h, self.eps = h_conv, emissivity

    def _abs_T(self, Ts, log_q):
        theta = torch.exp(log_q) * self.dTm  # Theta = Q (Tl - T0)
        return self.T0 + theta * Ts, theta

    def interior(self, model, xi, y, z, log_pe, log_q, log_f, G, dG):
        """Relative PDE residual. G, dG are precomputed (detached), so the G-terms of the divergence are
        expanded analytically:  T = G e^B,
            lap T = e^B (lap G + 2 grad G . grad B + G lap B + G |grad B|^2),   lap G = -Pe dG/dxi,
            div(kappa grad T) = kappa lap T + kappa'(T) Theta |grad T*|^2   (kappa' = d kappa / dT)."""
        xi, y, z = (v.clone().requires_grad_(True) for v in (xi, y, z))
        pe = torch.exp(log_pe)
        B = model.correction(xi, y, z, log_pe, log_q, log_f)
        dB = torch.autograd.grad(B.sum(), (xi, y, z), create_graph=True)
        lapB = sum(torch.autograd.grad(dB[i].sum(), v, create_graph=True)[0] for i, v in enumerate((xi, y, z)))
        eB = torch.exp(B)
        grad = [eB * (dG[:, i] + G * dB[i]) for i in range(3)]  # grad T*
        lapG = -pe * dG[:, 0]
        lapT = eB * (lapG + 2 * sum(dG[:, i] * dB[i] for i in range(3)) + G * lapB + G * sum(b * b for b in dB))
        T, theta = self._abs_T(G * eB, log_q)
        f = torch.exp(log_f)
        kappa = self.p.k(T, f) / self.k0
        # kappa'(T): kappa is elementwise in T, so d(sum kappa)/dT gives the pointwise derivative
        if kappa.requires_grad:
            dkappa = torch.autograd.grad(kappa.sum(), T, create_graph=True, allow_unused=True,
                                         materialize_grads=True)[0]
        else:  # constant conductivity
            dkappa = torch.zeros_like(T)
        C = self.p.rho_cp_app(T) / (self.rho0 * self.cp0)
        gradsq = sum(g * g for g in grad)
        r = kappa * lapT + dkappa * theta * gradsq + pe * C * grad[0]
        scale = eB * (G + dG.abs().sum(-1)) + 1e-12  # relative residual: same weight near and far
        return r / scale

    def surface(self, model, xi, y, log_pe, log_q, log_f, G, dG, sigma_m: torch.Tensor):
        z = torch.zeros_like(xi, requires_grad=True)
        B = model.correction(xi, y, z, log_pe, log_q, log_f)
        dBz = torch.autograd.grad(B.sum(), z, create_graph=True)[0]
        eB = torch.exp(B)
        Ts = G * eB
        dTz = eB * (dG[:, 2] + G * dBz)
        T, theta = self._abs_T(Ts, log_q)
        kappa = self.p.k(T, torch.exp(log_f)) / self.k0
        qstar = torch.exp(-(xi**2 + y**2) / 2.0) / (2.0 * math.pi)
        loss_flux = self.h * (T - self.T0) + self.eps * SIGMA_SB * (T**4 - self.T0**4)
        r = kappa * dTz - qstar + sigma_m / (self.k0 * theta) * loss_flux
        return r / (qstar + G * eB + 1e-12)


# ------------------------------------------------------------------------------ multiple materials
class MaterialBank:
    """Several alloys, each with its own reference state (T_ref = mid-point of T0 and its liquidus) and a
    dimensionless descriptor used to condition the correction network:
        [log(L / (cp0 dT_liq)), log(k(T_liq)/k0), log(k(T0)/k0), log(rho cp(T_liq) / rho0 cp0), 10 (Tl - Ts)/dT_liq]
    """

    N_FEAT = 5

    def __init__(self, names: list[str], T0: float, mush_min_K: float):
        self.names = list(names)
        self.T0 = T0
        self.props = [Properties(n, mush_min_K) for n in names]
        k0, rc0, dT, feats = [], [], [], []
        for p in self.props:
            T_ref = 0.5 * (T0 + p.Tl)
            k, rho, cp = p.reference(T_ref)
            k0.append(k)
            rc0.append(rho * cp)
            dT.append(p.Tl - T0)
            Tl, Tz = torch.tensor(p.Tl, dtype=torch.float64), torch.tensor(T0, dtype=torch.float64)
            kl = float(p._solid(p.ck, Tl))
            ks = float(p._solid(p.ck, Tz))
            rcl = float(p._solid(p.crho, Tl) * p._solid(p.ccp, Tl))
            feats.append([math.log(p.L / (cp * (p.Tl - T0))), math.log(kl / k), math.log(ks / k),
                          math.log(rcl / (rho * cp)), 10.0 * (p.Tl - p.Ts) / (p.Tl - T0)])
        self.k0 = torch.tensor(k0, dtype=torch.float32)
        self.rc0 = torch.tensor(rc0, dtype=torch.float32)
        self.dTm = torch.tensor(dT, dtype=torch.float32)
        self.feat = torch.tensor(feats, dtype=torch.float32)

    def index(self, names) -> torch.Tensor:
        return torch.tensor([self.names.index(n) for n in names], dtype=torch.long)

    def _gather(self, fn, T, mid):
        vals = torch.stack([fn(p) for p in self.props], -1)  # (..., M)
        return vals.gather(-1, mid.unsqueeze(-1)).squeeze(-1)

    def k(self, T, f, mid):
        return self._gather(lambda p: p.k(T, f), T, mid)

    def rho_cp_app(self, T, mid):
        return self._gather(lambda p: p.rho_cp_app(T), T, mid)


class MultiPhysics(Physics):
    """Physics residuals with a material index per point (each alloy scaled by its own reference state)."""

    def __init__(self, bank: MaterialBank, h_conv: float, emissivity: float):
        self.bank, self.T0, self.h, self.eps = bank, bank.T0, h_conv, emissivity

    def interior(self, model, xi, y, z, log_pe, log_q, log_f, G, dG, mid):
        b = self.bank
        xi, y, z = (v.clone().requires_grad_(True) for v in (xi, y, z))
        pe, mf = torch.exp(log_pe), b.feat[mid]
        B = model.correction(xi, y, z, log_pe, log_q, log_f, mf)
        dB = torch.autograd.grad(B.sum(), (xi, y, z), create_graph=True)
        lapB = sum(torch.autograd.grad(dB[i].sum(), v, create_graph=True)[0] for i, v in enumerate((xi, y, z)))
        eB = torch.exp(B)
        grad = [eB * (dG[:, i] + G * dB[i]) for i in range(3)]
        lapT = eB * (-pe * dG[:, 0] + 2 * sum(dG[:, i] * dB[i] for i in range(3)) + G * lapB
                     + G * sum(bb * bb for bb in dB))
        theta = torch.exp(log_q) * b.dTm[mid]
        T = self.T0 + theta * G * eB
        kappa = b.k(T, torch.exp(log_f), mid) / b.k0[mid]
        dkappa = torch.autograd.grad(kappa.sum(), T, create_graph=True, allow_unused=True,
                                     materialize_grads=True)[0]
        C = b.rho_cp_app(T, mid) / b.rc0[mid]
        r = kappa * lapT + dkappa * theta * sum(g * g for g in grad) + pe * C * grad[0]
        return r / (eB * (G + dG.abs().sum(-1)) + 1e-12)

    def surface(self, model, xi, y, log_pe, log_q, log_f, G, dG, sigma_m, mid):
        b = self.bank
        z = torch.zeros_like(xi, requires_grad=True)
        B = model.correction(xi, y, z, log_pe, log_q, log_f, b.feat[mid])
        dBz = torch.autograd.grad(B.sum(), z, create_graph=True)[0]
        eB = torch.exp(B)
        theta = torch.exp(log_q) * b.dTm[mid]
        T = self.T0 + theta * G * eB
        kappa = b.k(T, torch.exp(log_f), mid) / b.k0[mid]
        qstar = torch.exp(-(xi**2 + y**2) / 2.0) / (2.0 * math.pi)
        loss_flux = self.h * (T - self.T0) + self.eps * SIGMA_SB * (T**4 - self.T0**4)
        r = kappa * eB * (dG[:, 2] + G * dBz) - qstar + sigma_m / (b.k0[mid] * theta) * loss_flux
        return r / (qstar + G * eB + 1e-12)
