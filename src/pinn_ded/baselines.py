"""Shared baseline models: Eagar-Tsai physics (L0), feature builders for data-driven models (L1)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from pinn_ded.materials import const_props
from pinn_ded.physics.eagar_tsai import melt_pool_wd

PHYS_MAT = "SS316L"

# Fits are deterministic given (source, training parameter sets, config): cache them so repeated
# identical training sets (e.g. "all Akhavan" in every cross-machine draw) are fitted once per process.
_FIT_CACHE: dict[tuple, dict] = {}


# ----------------------------------------------------------------------------- physics baseline
class EagarTsaiBaseline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.props = const_props(cfg["material"])
        Tm = self.props.T_liquidus if cfg["melt_isotherm"] == "liquidus" else self.props.T_solidus
        self.dT = Tm - cfg["T0_K"]
        self.rho_room = const_props(cfg["material"], T_eval=298.15).rho
        self.params: dict[str, dict] = {}
        self.transfer: dict[str, str] = {}  # target source -> source whose fitted params to borrow

    def _wd(self, g: pd.DataFrame, eta: float, sigma_m) -> tuple[np.ndarray, np.ndarray]:
        p = self.props
        w, d = melt_pool_wd(g.P_W.values, g.v_mm_s.values * 1e-3, sigma_m, eta, p.k, p.rho, p.cp, self.dT,
                            iters=self.cfg["solver_iters"])
        return w * 1e3, d * 1e3  # mm

    def _sigma(self, g: pd.DataFrame, src: str, sigma_mm: float | None):
        if sigma_mm is not None:
            return np.full(len(g), sigma_mm * 1e-3)
        return g.spot_d_mm.values * self.cfg["spot_d_to_sigma"] * 1e-3

    def fit(self, train: pd.DataFrame, eps: float, log=None) -> None:
        for src, df in train.groupby("source"):
            names = self.cfg["fit_params"][src]
            # aggregate repeats: one point per parameter set
            g = df.groupby("param_group").agg(P_W=("P_W", "first"), v_mm_s=("v_mm_s", "first"),
                                              spot_d_mm=("spot_d_mm", "first"),
                                              powder_feed_g_min=("powder_feed_g_min", "first"),
                                              w=("width_mm", "mean"), d=("depth_mm", "mean"),
                                              h=("height_mm", "mean")).reset_index()
            g = g[g.w.notna() & g.d.notna()]
            key = (src, tuple(sorted(g.param_group)), json.dumps(self.cfg, sort_keys=True), eps)
            if key in _FIT_CACHE:
                self.params[src] = dict(_FIT_CACHE[key], cached=True)
                continue
            init = {"eta": self.cfg["init"]["eta"], "sigma": self.cfg["init"]["sigma_mm"]}
            lo = {"eta": self.cfg["bounds"]["eta"][0], "sigma": self.cfg["bounds"]["sigma_mm"][0]}
            hi = {"eta": self.cfg["bounds"]["eta"][1], "sigma": self.cfg["bounds"]["sigma_mm"][1]}

            def unpack(x):
                p = dict(zip(names, x))
                return p["eta"], p.get("sigma")

            def resid(x):
                eta, sig = unpack(x)
                w, d = self._wd(g, eta, self._sigma(g, src, sig))
                return np.concatenate([np.log(w + eps) - np.log(g.w.clip(lower=0) + eps),
                                       np.log(d + eps) - np.log(g.d.clip(lower=0) + eps)])

            res = least_squares(resid, [init[n] for n in names], bounds=([lo[n] for n in names], [hi[n] for n in names]),
                                diff_step=1e-3, x_scale="jac")
            eta, sig = unpack(res.x)
            w_et, _ = self._wd(g, eta, self._sigma(g, src, sig))
            # catchment c from mass conservation, fitted in log space on rows with h > 0
            base = self._h_base(g, w_et)
            m = (g.h > 0) & (base > 0)
            c = float(np.exp(np.mean(np.log(g.h[m]) - np.log(base[m])))) if m.any() else float("nan")
            self.params[src] = dict(eta=float(eta), sigma_mm=None if sig is None else float(sig), catchment=c,
                                    n_groups=len(g), cost=float(res.cost), nfev=int(res.nfev))
            _FIT_CACHE[key] = dict(self.params[src])
            if log is not None:
                log.info("  ET fit %s: %s", src, self.params[src])

    def _h_base(self, g: pd.DataFrame, w_mm: np.ndarray) -> np.ndarray:
        mdot = g.powder_feed_g_min.values / 1000.0 / 60.0  # kg/s
        v = g.v_mm_s.values * 1e-3
        with np.errstate(divide="ignore", invalid="ignore"):
            area = mdot / (self.rho_room * v)  # m^2 if all powder deposited
            h = 1.5 * area / (w_mm * 1e-3) * 1e3  # mm, parabolic cap A = 2/3 w h
        return np.where(w_mm > 0, h, 0.0)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = []
        for src, g in df.groupby("source"):
            if src in self.params:
                p = self.params[src]
            else:  # zero-shot: borrow another source's eta/catchment; use this source's own spot if known
                p = dict(self.params[self.transfer[src]])
                if "sigma" not in self.cfg["fit_params"][src]:
                    p["sigma_mm"] = None
            u = g.drop_duplicates("param_group")
            w, d = self._wd(u, p["eta"], self._sigma(u, src, p["sigma_mm"]))
            h = p["catchment"] * self._h_base(u, w)
            pred = pd.DataFrame({"param_group": u.param_group.values, "width_mm": w, "depth_mm": d, "height_mm": h})
            out.append(g[["track_id", "param_group"]].merge(pred, on="param_group", how="left"))
        return pd.concat(out).set_index("track_id").loc[df.track_id]


# ----------------------------------------------------------------------------- data-driven
def features(df: pd.DataFrame, materials: list[str], sources: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["P_W"] = df.P_W
    X["v_mm_s"] = df.v_mm_s
    X["feed_g_min"] = df.powder_feed_g_min
    X["spot_d_mm"] = df.spot_d_mm  # NaN for Akhavan (unknown); GBM handles NaN natively
    X["E_lin_J_mm"] = df.P_W / df.v_mm_s
    X["feed_per_len"] = df.powder_feed_g_min / df.v_mm_s
    for m in materials:
        X[f"mat_{m}"] = (df.material == m).astype(float)
    for s in sources:
        X[f"src_{s}"] = (df.source == s).astype(float)
    return X


def powerlaw_design(df: pd.DataFrame, materials: list[str], sources: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["lP"] = np.log(df.P_W)
    X["lv"] = np.log(df.v_mm_s)
    X["lfeed"] = np.log(df.powder_feed_g_min)
    X["lspot"] = np.log(df.spot_d_mm).fillna(0.0)  # 0 + source one-hot absorbs unknown spot
    for m in materials[1:]:
        X[f"mat_{m}"] = (df.material == m).astype(float)
    for s in sources[1:]:
        X[f"src_{s}"] = (df.source == s).astype(float)
    return X


def log_design(df: pd.DataFrame) -> pd.DataFrame:
    """Log process inputs for low-capacity models."""
    return pd.DataFrame({"lP": np.log(df.P_W), "lv": np.log(df.v_mm_s), "lfeed": np.log(df.powder_feed_g_min)},
                        index=df.index)
