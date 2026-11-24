import numpy as np

from pinn_ded.physics.eagar_tsai import melt_pool_wd, rosenthal_point, temperature_rise

K, RHO, CP = 26.0, 7600.0, 610.0  # ~316L near 1000 K
P, V, ETA = 1000.0, 0.01, 0.4


def test_small_spot_converges_to_rosenthal():
    # away from the source, a tiny Gaussian spot must match the point-source solution
    pts = [(-2e-3, 0.0, 0.0), (-1e-3, 1e-3, 0.0), (0.0, 0.0, -1.5e-3), (1e-3, 0.5e-3, -0.5e-3)]
    for xi, y, z in pts:
        et = temperature_rise(xi, y, z, P, V, 1e-6, ETA, K, RHO, CP)
        ro = rosenthal_point(xi, y, z, P, V, ETA, K, RHO, CP)
        assert abs(et - ro) / ro < 2e-3, (xi, y, z, et, ro)


def test_width_depth_monotone_in_power_and_speed():
    w1, d1 = melt_pool_wd(800.0, V, 0.5e-3, ETA, K, RHO, CP, 1400.0)
    w2, d2 = melt_pool_wd(1600.0, V, 0.5e-3, ETA, K, RHO, CP, 1400.0)
    w3, d3 = melt_pool_wd(1600.0, 2 * V, 0.5e-3, ETA, K, RHO, CP, 1400.0)
    assert w2 > w1 and d2 > d1
    assert w3 < w2 and d3 < d2


def test_isotherm_consistency():
    # the returned width/depth must sit on the melting isotherm (peak over xi equals dT)
    sig, dT = 0.5e-3, 1400.0
    w, d = melt_pool_wd(P, V, sig, ETA, K, RHO, CP, dT)
    xi = np.linspace(-0.02, 3 * sig, 20001)
    Ty = temperature_rise(xi, w[0] / 2, 0.0, P, V, sig, ETA, K, RHO, CP).max()
    Tz = temperature_rise(xi, 0.0, -d[0], P, V, sig, ETA, K, RHO, CP).max()
    assert abs(Ty - dT) / dT < 1e-3 and abs(Tz - dT) / dT < 1e-3


def test_no_melting_gives_zero():
    w, d = melt_pool_wd(10.0, V, 1e-3, 0.1, K, RHO, CP, 1400.0)
    assert w[0] == 0.0 and d[0] == 0.0
