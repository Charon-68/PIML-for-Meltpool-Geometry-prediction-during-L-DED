"""Inference for the web app: frozen hybrid PINN + GBM bundle -> bead geometry and PINN temperature field.

Bundle (written by scripts/export_model.py): <dir>/hybrid.pt (fitted HybridPINN), <dir>/gbm.pkl, <dir>/meta.json.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pinn_ded.baselines import features
from pinn_ded.pinn.geometry import melt_pool_table

TARGETS = ["width_mm", "height_mm", "depth_mm"]


class Predictor:
    def __init__(self, bundle_dir: str | Path):
        d = Path(bundle_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.hybrid = torch.load(d / "hybrid.pt", weights_only=False)
        self.hybrid.model.eval()
        with open(d / "gbm.pkl", "rb") as f:
            self.gbm = pickle.load(f)  # {target: (model, kept feature columns)}
        self.bank = self.hybrid.bank

    # ------------------------------------------------------------------ inputs
    def machines(self) -> list[dict]:
        return self.meta["machines"]

    def materials(self) -> list[str]:
        return list(self.bank.names)

    def _row(self, q: dict) -> pd.DataFrame:
        m = next(x for x in self.meta["machines"] if x["id"] == q["machine"])
        mat = q.get("material", "SS316L")
        if mat not in self.bank.names:
            raise ValueError(f"unknown material {mat}")
        P, v = float(q["P_W"]), float(q["v_mm_s"])
        spot = float("nan") if m.get("default_spot_mm") is None else float(q.get("spot_d_mm") or m["default_spot_mm"])
        if m["feed"] == "wire":
            rho = float(self.hybrid.rho_room[self.bank.names.index(mat)])
            dw, vw = float(q["wire_d_mm"]), float(q["wire_feed_mm_s"])
            feed = rho * math.pi * (dw * 1e-3) ** 2 / 4 * vw * 1e-3 * 1e3 * 60  # g/min
        else:
            feed = float(q["powder_feed_g_min"])
        checks = (("power", P), ("speed", v), ("feed", feed)) + ((("spot", spot),) if spot == spot else ())
        for name, val in checks:
            if not val > 0:
                raise ValueError(f"{name} must be positive")
        return pd.DataFrame([dict(track_id="q", param_group="q", source=m["source"], material=mat, P_W=P, v_mm_s=v,
                                  spot_d_mm=spot, powder_feed_g_min=feed, width_mm=np.nan, height_mm=np.nan,
                                  depth_mm=np.nan)])

    # ------------------------------------------------------------------ outputs
    def predict_geometry(self, q: dict) -> dict:
        return self.predict(q, with_field=False)

    def predict(self, q: dict, with_field: bool = True) -> dict:
        row = self._row(q)
        m = next(x for x in self.meta["machines"] if x["id"] == q["machine"])
        eta = q.get("eta") if m["feed"] == "wire" else None  # what-if eta, uncalibrated machine only
        if eta is not None and not 0.02 <= float(eta) <= 1.0:
            raise ValueError("eta must be in [0.02, 1]")
        self.hybrid.eta_override = {m["source"]: float(eta)} if eta is not None else None
        p = self.hybrid.predict(row).iloc[0]
        F = features(row, self.meta["gbm_materials"], self.meta["gbm_sources"])
        gbm = {t: float(mdl.predict(F[cols])[0]) for t, (mdl, cols) in self.gbm.items()}
        sig, lpe, lq, lf, mid = self.hybrid.dimless_for(row)
        b = self.bank
        out = {
            "pinn": {t: float(p[t]) for t in TARGETS},
            "gbm": gbm,
            "inputs": {k: float(row[k].iloc[0]) for k in ("P_W", "v_mm_s", "spot_d_mm", "powder_feed_g_min")},
            "dimensionless": {"Pe": float(torch.exp(lpe)), "Q": float(torch.exp(lq)), "f_liquid": float(torch.exp(lf))},
            "linear_energy_J_mm": float(row.P_W.iloc[0] / row.v_mm_s.iloc[0]),
            "material": row.material.iloc[0],
            "T_liquidus_K": float(b.props[int(mid)].Tl),
            "envelope": self._envelope(row),
            "eta_used": float(eta) if eta is not None else None,
        }
        if with_field:
            out["field"] = self.field(sig, lpe, lq, lf, mid)
        return out

    def _envelope(self, row: pd.DataFrame) -> dict:
        """Is the query inside the public training data range (per input)?"""
        env = self.meta["envelope"]
        res = {}
        for k in ("P_W", "v_mm_s", "spot_d_mm", "powder_feed_g_min"):
            lo, hi = env[k]
            x = float(row[k].iloc[0])
            if x != x:  # unknown (learned) spot
                continue
            res[k] = {"value": x, "min": lo, "max": hi, "inside": lo <= x <= hi}
        return res

    @torch.no_grad()
    def field(self, sig, lpe, lq, lf, mid, n=72) -> dict:
        """Temperature (K) on the top surface (xi, y) and the peak temperature on the transverse cross-section (y, z)
        (maximum over the laser passing, as a cut of the finished track shows), from the fitted PINN: T = T0 + Q (T_liq - T0) T*. Coordinates in mm."""
        model, b = self.hybrid.model, self.bank
        mf = b.feat[mid]
        w, d, _ = melt_pool_table(model, lpe, lq, lf, span=40.0, iters=24, mfeat=mf)
        w, d = float(w), float(d)  # in units of sigma
        T0, dT, Q = b.T0, float(b.dTm[mid]), float(torch.exp(lq))
        s_mm = float(sig) * 1e3
        half = max(w / 2, 1.0)
        # xi of the widest point: argmax of T along y = w/2
        xs = torch.linspace(3.0, -40.0, 400)
        T_edge = model.temperature(xs, torch.full_like(xs, half * 0.999), torch.zeros_like(xs), lpe.expand(400),
                                   lq.expand(400), lf.expand(400), mf)
        xi_w = float(xs[int(T_edge.argmax())])

        def T_of(xi, y, z):
            k = xi.numel()
            t = model.temperature(xi.reshape(-1), y.reshape(-1), z.reshape(-1), lpe.expand(k), lq.expand(k),
                                  lf.expand(k), mf)
            return (T0 + Q * dT * t).reshape(xi.shape)

        # top view: xi from +3 sigma ahead to a tail long enough to show the pool
        length = 4.0 + 3.0 * max(w, 1.0)
        xi_g = torch.linspace(3.0, -length, 2 * n)
        view = max(1.6 * half, 3.0)  # at least 1.5 spot radii either side
        y_top = torch.linspace(-view, view, n)
        XI, Y = torch.meshgrid(xi_g, y_top, indexing="ij")
        top = T_of(XI, Y, torch.zeros_like(XI))
        # cross-section at xi_w
        zmax = max(1.8 * d, 0.8 * view)
        y_cs = torch.linspace(-view, view, n)
        z_cs = torch.linspace(0.0, -zmax, n)
        Yc, Zc = torch.meshgrid(y_cs, z_cs, indexing="ij")
        # what a metallographic cut of the finished track shows: the peak temperature each (y, z) reached
        xi_s = torch.linspace(3.0, -length, 48)
        cs = torch.stack([T_of(torch.full_like(Yc, float(x)), Yc, Zc) for x in xi_s]).amax(0)
        cap = 1.6 * float(b.props[int(mid)].Tl)  # the Gaussian source peak is singular-ish; clip for display
        r = lambda a: np.round(np.clip(a.numpy(), T0, cap), 1).tolist()  # noqa: E731
        return {
            "top": {"T": r(top), "x_mm": (xi_g * s_mm).tolist(), "y_mm": (y_top * s_mm).tolist()},
            "cross": {"T": r(cs), "y_mm": (y_cs * s_mm).tolist(), "z_mm": (z_cs * s_mm).tolist()},
            "pool_width_mm": w * s_mm, "pool_depth_mm": d * s_mm, "xi_widest_mm": xi_w * s_mm,
            "T_min": T0, "T_max": cap,
        }
