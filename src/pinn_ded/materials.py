"""Material property lookup from materials/<name>.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

MATERIALS_DIR = Path(__file__).resolve().parents[2] / "materials"


@dataclass(frozen=True)
class ConstProps:
    """Constant (temperature-averaged) properties for closed-form models. SI units."""

    k: float
    cp: float
    rho: float
    T_solidus: float
    T_liquidus: float
    latent: float

    @property
    def alpha(self) -> float:
        return self.k / (self.rho * self.cp)


def _poly(c: list[float], T: float) -> float:
    return sum(ci * T**i for i, ci in enumerate(c))


def load(name: str) -> dict:
    return json.loads((MATERIALS_DIR / f"{name}.json").read_text())


def const_props(name: str, T_eval: float | None = None) -> ConstProps:
    """Evaluate the solid fits at T_eval (default: midpoint of ambient and liquidus, clipped to fit range)."""
    m = load(name)
    s = m["solid_fits"]
    Tl = m["T_liquidus_K"]["value"]
    if T_eval is None:
        T_eval = 0.5 * (298.15 + Tl)
    lo, hi = s["valid_T_K"]
    T = min(max(T_eval, lo), hi)
    return ConstProps(
        k=_poly(s["k"]["poly_in_T"], T),
        cp=_poly(s["cp"]["poly_in_T"], T),
        rho=_poly(s["rho"]["poly_in_T"], T),
        T_solidus=m["T_solidus_K"]["value"],
        T_liquidus=Tl,
        latent=m["latent_heat_J_kg"]["value"],
    )
