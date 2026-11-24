"""Eagar-Tsai (1983) moving Gaussian surface source on a semi-infinite body, quasi-steady.

Laser moves in +x at speed v; xi = x - v t is the laser-frame coordinate (pool trails at xi < 0).
Gaussian flux q(r) = eta P / (2 pi sigma^2) exp(-r^2 / (2 sigma^2))   (sigma = std; 1/e^2 radius = 2 sigma)

    T - T0 = 2 eta P / (rho c (4 pi alpha)^{3/2}) * int_0^inf t^{-1/2} (t + t0)^{-1}
             exp[-((xi + v t)^2 + y^2) / (4 alpha (t + t0)) - z^2 / (4 alpha t)] dt,   t0 = sigma^2 / (2 alpha)

The integral is evaluated in u = ln t over t in [1e-10, 1e4] s (dt = t du), where the integrand
t^{1/2} (t + t0)^{-1} exp(E) is smooth for any spot size, with fixed Gauss-Legendre quadrature. Assumptions: constant properties, no latent heat,
no fluid flow, no mass addition, no keyholing. Everything is vectorised over parameter sets.
All inputs SI (m, s, W, K).
"""

from __future__ import annotations

import numpy as np

_GL_N = 96  # rel. error ~1e-5 on w/d vs 640 nodes for the 316L DED grid (checked 2026-11-24)
_U_LO, _U_HI = np.log(1e-10), np.log(1e4)
_gl_x, _gl_w = np.polynomial.legendre.leggauss(_GL_N)
_T = np.exp(_U_LO + 0.5 * (_U_HI - _U_LO) * (_gl_x + 1.0))  # time nodes [s]
_W = 0.5 * (_U_HI - _U_LO) * _gl_w
_GOLD = 0.5 * (np.sqrt(5.0) - 1.0)


def temperature_rise(xi, y, z, P, v, sigma, eta, k, rho, cp):
    """T - T0 at laser-frame points. All args broadcast together; z <= 0 is below the surface (|z| used)."""
    xi, y, z, P, v, sigma, eta = np.broadcast_arrays(*map(np.asarray, (xi, y, z, P, v, sigma, eta)))
    alpha = k / (rho * cp)
    t0 = sigma**2 / (2.0 * alpha)
    t = _T.reshape((1,) * xi.ndim + (-1,))
    tt0 = t + t0[..., None]
    E = -((xi[..., None] + v[..., None] * t) ** 2 + y[..., None] ** 2) / (4.0 * alpha * tt0)
    E = E - z[..., None] ** 2 / (4.0 * alpha * t)
    integral = (np.sqrt(t) / tt0 * np.exp(E) * _W).sum(-1)
    return 2.0 * eta * P / (rho * cp * (4.0 * np.pi * alpha) ** 1.5) * integral


def _max_over_xi(y, z, P, v, sigma, eta, k, rho, cp, xi_lo, xi_hi, iters=40):
    """Vectorised golden-section maximisation of T(xi) (unimodal in xi for fixed y, z)."""
    a, b = xi_lo.copy(), xi_hi.copy()
    c = b - _GOLD * (b - a)
    d = a + _GOLD * (b - a)
    fc = temperature_rise(c, y, z, P, v, sigma, eta, k, rho, cp)
    fd = temperature_rise(d, y, z, P, v, sigma, eta, k, rho, cp)
    for _ in range(iters):
        left = fc > fd  # maximum lies in [a, d]; else in [c, b]
        a = np.where(left, a, c)
        b = np.where(left, d, b)
        # reuse the surviving interior point; evaluate one new point per element
        new_c = np.where(left, b - _GOLD * (b - a), d)
        new_d = np.where(left, c, a + _GOLD * (b - a))
        x_eval = np.where(left, new_c, new_d)
        f_eval = temperature_rise(x_eval, y, z, P, v, sigma, eta, k, rho, cp)
        fc, fd = np.where(left, f_eval, fd), np.where(left, fc, f_eval)
        c, d = new_c, new_d
    return np.maximum(fc, fd)


def melt_pool_wd(P, v, sigma, eta, k, rho, cp, dT_melt, span=0.02, iters=40):
    """Width and depth [m] of the region with T - T0 >= dT_melt.

    width = 2 * max{y : max_xi T(xi, y, 0) >= Tm};  depth = max{d : max_xi T(xi, 0, -d) >= Tm}.
    Returns zeros where the peak surface temperature never reaches Tm. `span` [m] bounds the search.
    """
    P, v, sigma, eta = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (P, v, sigma, eta))
    P, v, sigma, eta = np.broadcast_arrays(P, v, sigma, eta)
    n = P.shape
    xi_lo = np.full(n, -span)
    xi_hi = 3.0 * sigma
    zero = np.zeros(n)

    def peak(y, z):
        return _max_over_xi(y, z, P, v, sigma, eta, k, rho, cp, xi_lo, xi_hi)

    melts = peak(zero, zero) >= dT_melt
    out = []
    for axis in ("y", "z"):
        lo, hi = zero.copy(), np.full(n, span)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            T = peak(mid, zero) if axis == "y" else peak(zero, mid)
            inside = T >= dT_melt
            lo = np.where(inside, mid, lo)
            hi = np.where(inside, hi, mid)
        r = 0.5 * (lo + hi)
        out.append(np.where(melts, r, 0.0))
    half_w, depth = out
    return 2.0 * half_w, depth


def rosenthal_point(xi, y, z, P, v, eta, k, rho, cp):
    """Rosenthal (1946) moving point source on a semi-infinite body: reference for tests."""
    alpha = k / (rho * cp)
    R = np.sqrt(xi**2 + y**2 + z**2)
    return eta * P / (2.0 * np.pi * k * R) * np.exp(-v * (R + xi) / (2.0 * alpha))
