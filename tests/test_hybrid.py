import json
import math
from pathlib import Path

import torch

from pinn_ded.pinn.geometry import melt_pool_table
from pinn_ded.pinn.hybrid import HybridPINN
from pinn_ded.pinn.thermal import ThermalPINN

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "pinn_v1.json").read_text())


def _hybrid(geo_loss: str) -> HybridPINN:
    rg = CFG["ranges"]
    m = ThermalPINN(**CFG["model"], log_pe_range=tuple(map(math.log, rg["pe"])),
                    log_q_range=tuple(map(math.log, rg["q"])), log_f_range=tuple(map(math.log, rg["f_liq"])))
    h = dict(n_xi=256, geo_loss=geo_loss, newton_grad_floor=1e-9, spot_d_to_sigma=0.25)
    return HybridPINN(h, CFG, m.state_dict())  # zero-initialised correction -> exactly Eagar-Tsai


def test_newton_residual_is_relative_geometric_error():
    hp = _hybrid("newton")
    lpe = torch.log(torch.tensor([0.1, 1.0, 3.0]))
    lq = torch.log(torch.tensor([12.0, 20.0, 40.0]))
    lf = torch.zeros(3)
    w, d, _ = melt_pool_table(hp.model, lpe, lq, lf, iters=40)  # exact isotherm (sigma = 1 units)
    sig = torch.ones(3)
    for rel in (-0.05, 0.05):
        Wm, Dm = w * (1 + rel), d * (1 + rel)  # "measured" pool off by rel
        rw, rd = hp._iso_residuals(sig, lpe, lq, lf, Wm, Dm, torch.ones(3, dtype=torch.bool), torch.zeros(3, dtype=torch.long))
        expect = (1 / (1 + rel)) - 1  # predicted (true) minus measured, relative to measured
        assert torch.allclose(rw.detach(), torch.full((3,), expect), atol=0.01), (rel, rw)
        assert torch.allclose(rd.detach(), torch.full((3,), expect), atol=0.01), (rel, rd)


def test_newton_residual_zero_on_exact_isotherm():
    hp = _hybrid("newton")
    lpe, lq, lf = torch.log(torch.tensor([0.5])), torch.log(torch.tensor([15.0])), torch.zeros(1)
    w, d, _ = melt_pool_table(hp.model, lpe, lq, lf, iters=40)
    rw, rd = hp._iso_residuals(torch.ones(1), lpe, lq, lf, w, d, torch.ones(1, dtype=torch.bool), torch.zeros(1, dtype=torch.long))
    assert rw.abs().item() < 2e-3 and rd.abs().item() < 2e-3, (rw, rd)
