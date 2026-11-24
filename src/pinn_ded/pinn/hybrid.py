"""Data-informed thermal PINN: fit the field to measured melt-pool geometry while penalising PDE residuals.

    L = L_geo + lambda_phys * (L_pde_pool + L_bc_pool + L_pde_data)

L_geo (isotherm loss, proposal "L_iso"): for each measured parameter set, the field at the measured pool edge
must sit on the liquidus,
    r_w = log( Q * max_xi T*(xi, W / (2 sigma), 0) ),      r_d = log( Q * max_xi T*(xi, 0, -D / sigma) ),
with Pe = v sigma / alpha0, Q = eta P / (k0 sigma dT_liq). Per-source physical parameters are learned jointly
with the network: absorptivity eta, beam sigma (only where the spot size is unknown) and the liquid-conductivity
factor f, each bounded through a sigmoid.
L_pde_pool / L_bc_pool: the v1 physics loss on the global collocation pool (random Q, f).
L_pde_data: PDE residual at points around the measured pools, evaluated at those tracks' own (Pe, Q, f)
(detached), so the data cannot bend the field exactly where physics is not being checked.
lambda_phys = 0 gives a purely data-fitted correction on the Eagar-Tsai backbone (ablation).
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from pinn_ded.pinn.geometry import melt_pool_table
from pinn_ded.pinn.pool import make_pool, sample_params
from pinn_ded.pinn.thermal import MaterialBank, MultiPhysics, Physics, Properties, ThermalPINN, et_field_and_grad


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class SourceParams(nn.Module):
    """Bounded per-source physical parameters."""

    def __init__(self, sources: list[str], learn_sigma: dict[str, bool], init: dict, bounds: dict, learn_f: bool,
                 n_mat: int = 1, offset_max: float = 0.0, mat_names: list[str] | None = None):
        super().__init__()
        self.sources = list(sources)
        self.learn_sigma = learn_sigma
        self.learn_f = learn_f
        self.b = bounds
        n = len(sources)

        def raw(name, val):
            lo, hi = bounds[name]
            return nn.Parameter(torch.full((n,), _logit((val - lo) / (hi - lo))))

        self.r_eta = raw("eta", init["eta"])
        self.r_sigma = raw("sigma_mm", init["sigma_mm"])
        self.r_f = raw("f", init["f"]) if learn_f else None
        # optional per-(source, material) log-eta offset, bounded by offset_max * tanh; zero-initialised
        self.offset_max, self.mat_names = offset_max, mat_names or [str(i) for i in range(n_mat)]
        self.r_off = nn.Parameter(torch.zeros(n, n_mat)) if offset_max > 0 else None

    def _val(self, name, r, idx):
        lo, hi = self.b[name]
        return lo + (hi - lo) * torch.sigmoid(r[idx])

    def log_offset(self, idx=None, mid=None):
        """log-eta offset for (source idx, material mid); all offsets when idx is None."""
        if self.r_off is None:
            return torch.zeros(()) if idx is None else torch.zeros(len(idx))
        off = self.offset_max * torch.tanh(self.r_off)
        pres = getattr(self, "present", None)  # (n_src, n_mat) bool: alloys with training data on that source
        if pres is not None:  # centre over present alloys -> identifiable against the source eta; absent alloys
            pf = pres.float()  # get offset 0 (the source mean), single-alloy sources get no offset at all
            off = (off - (off * pf).sum(1, keepdim=True) / pf.sum(1, keepdim=True).clamp_min(1)) * pf
        return off if idx is None else off[idx, mid]

    def eta(self, idx, mid=None):
        """Base (machine) eta; times exp(offset) for material mid when given."""
        base = self._val("eta", self.r_eta, idx)
        return base if (mid is None or self.r_off is None) else base * torch.exp(self.log_offset(idx, mid))

    def f(self, idx):
        if not self.learn_f:
            return torch.ones(len(idx))
        val = self._val("f", self.r_f, idx)
        mask = getattr(self, "f_fixed", None)  # sources with too little data keep f = 1
        return torch.where(mask[idx], torch.ones_like(val), val) if mask is not None else val

    def sigma_m(self, idx, spot_sigma_m):
        learned = self._val("sigma_mm", self.r_sigma, idx) * 1e-3
        use = torch.tensor([self.learn_sigma[self.sources[i]] for i in idx.tolist()])
        return torch.where(use, learned, spot_sigma_m)

    def as_dict(self) -> dict:
        idx = torch.arange(len(self.sources))
        with torch.no_grad():
            e, f = self.eta(idx), self.f(idx)
            s = self._val("sigma_mm", self.r_sigma, idx)
            off = self.log_offset() if self.r_off is not None else None
        out = {src: dict(eta=float(e[i]), f=float(f[i]),
                         sigma_mm=float(s[i]) if self.learn_sigma[src] else None)
               for i, src in enumerate(self.sources)}
        if off is not None:
            for i, src in enumerate(self.sources):
                out[src]["eta_log_offset"] = {m: round(float(off[i, j]), 4) for j, m in enumerate(self.mat_names)
                                              if float(off[i, j]) != 0.0}
        return out


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per parameter set (repeats averaged), as in the closed-form calibration."""
    return df.groupby("param_group").agg(
        source=("source", "first"), material=("material", "first"), P_W=("P_W", "first"), v_mm_s=("v_mm_s", "first"),
        spot_d_mm=("spot_d_mm", "first"), powder_feed_g_min=("powder_feed_g_min", "first"),
        w=("width_mm", "mean"), d=("depth_mm", "mean"), h=("height_mm", "mean")).reset_index()


class HybridPINN:
    def __init__(self, cfg: dict, pinn_run_cfg: dict, init_state: dict, log=None):
        """cfg: hybrid section of the experiment config; pinn_run_cfg: config of the v1 PINN run."""
        self.cfg, self.pc, self.log = cfg, pinn_run_cfg, log
        rg = pinn_run_cfg["ranges"]
        pc = pinn_run_cfg
        multi = "materials" in pc
        bank = MaterialBank(pc["materials"] if multi else [pc["material"]], pc["T0_K"], pc["mush_min_K"])
        if not multi:  # legacy single-material run: keep its exact reference state (T_ref_K) -> identical physics
            ph = Physics(Properties(pc["material"], pc["mush_min_K"]), pc["T0_K"], pc["T_ref_K"], 0.0, 0.0)
            bank.k0 = torch.tensor([ph.k0], dtype=torch.float32)
            bank.rc0 = torch.tensor([ph.rho0 * ph.cp0], dtype=torch.float32)
        self.bank = bank
        self.model = ThermalPINN(**pc["model"], log_pe_range=tuple(map(math.log, rg["pe"])),
                                 log_q_range=tuple(map(math.log, rg["q"])),
                                 log_f_range=tuple(map(math.log, rg["f_liq"])),
                                 n_mat_feat=MaterialBank.N_FEAT if multi else 0)
        self.model.load_state_dict(copy.deepcopy(init_state))
        self.phys = MultiPhysics(bank, pc["h_conv_W_m2K"], pc["emissivity"])
        self.alpha0 = bank.k0 / bank.rc0  # per material
        self.rho_room = np.array([float(p._solid(p.crho, torch.tensor(298.15))) for p in bank.props])
        self.params: dict | None = None
        self.catchment: dict[str, float] = {}
        self.transfer: dict[str, str] = {}

    # ------------------------------------------------------------------ helpers
    def _tensors(self, g: pd.DataFrame, sources: list[str]):
        idx = torch.tensor([sources.index(s) for s in g.source], dtype=torch.long)
        t = lambda c: torch.tensor(g[c].values, dtype=torch.float32)  # noqa: E731
        spot_sigma = torch.nan_to_num(t("spot_d_mm") * self.cfg["spot_d_to_sigma"] * 1e-3, nan=1e-3)
        mid = self.bank.index(g.material)
        return idx, t("P_W"), t("v_mm_s") * 1e-3, spot_sigma, mid

    def _dimless(self, sp: SourceParams, idx, P, v, spot_sigma, mid):
        b = self.bank
        sig = sp.sigma_m(idx, spot_sigma)
        lpe = torch.log(v * sig / self.alpha0[mid])
        lq = torch.log(sp.eta(idx, mid) * P / (b.k0[mid] * sig * b.dTm[mid]))
        lf = torch.log(sp.f(idx))
        return sig, lpe, lq, lf

    def _iso_residuals(self, sig, lpe, lq, lf, W, D, dmask, mid):
        """Isotherm residuals at the measured pool edges.

        geo_loss = "logT":   r = log(Q * max_xi T*) at the measured edge (temperature space).
        geo_loss = "newton": r = relative geometric error from one Newton step along the edge normal,
            dy = (Q T* - 1) / (Q |dT*/dy|)  at (xi*, W/2sigma, 0),   r_w = dy / (W/2sigma)
            dz = (Q T* - 1) / (Q |dT*/dz|)  at (xi*, 0, -D/sigma),   r_d = dz / (D/sigma)
          (xi* = grid argmax). Positive r means the predicted pool is larger than measured. This weights width
          and depth by their geometric error instead of by temperature, where the shallow lateral gradient
          made width errors cheap.
        """
        n, nx = len(W), self.cfg["n_xi"]
        hw, dd = W / (2 * sig), D / sig
        L = 4.0 + 3.0 * (W / sig)
        s = torch.linspace(0, 1, nx)
        xi = 3.0 - (L[:, None] + 3.0) * s[None, :]  # from +3 back to -L
        rep = lambda a: a[:, None].expand(n, nx)  # noqa: E731
        Q = torch.exp(lq)
        mf = self.bank.feat[mid]
        mfg = mf[:, None, :]
        if self.cfg.get("geo_loss", "logT") == "logT":
            Tw = self.model.temperature(xi, rep(hw), torch.zeros(n, nx), rep(lpe), rep(lq), rep(lf), mfg).amax(1)
            Td = self.model.temperature(xi, torch.zeros(n, nx), rep(-dd), rep(lpe), rep(lq), rep(lf), mfg).amax(1)
            return torch.log(Q * Tw + 1e-12), torch.log(Q * Td + 1e-12)[dmask]
        with torch.no_grad():  # locate the trailing position of the maximum on each edge line
            jw = self.model.temperature(xi, rep(hw), torch.zeros(n, nx), rep(lpe), rep(lq), rep(lf), mfg).argmax(1)
            jd = self.model.temperature(xi, torch.zeros(n, nx), rep(-dd), rep(lpe), rep(lq), rep(lf), mfg).argmax(1)
        ar = torch.arange(n)
        xw, xd = xi[ar, jw].detach(), xi[ar, jd].detach()
        floor = self.cfg.get("newton_grad_floor", 1e-6)
        y = hw.clone() if hw.requires_grad else hw.clone().requires_grad_(True)
        Tw = self.model.temperature(xw, y, torch.zeros(n), lpe, lq, lf, mf)
        gy = torch.autograd.grad(Tw.sum(), y, create_graph=True)[0]
        rw = (Q * Tw - 1.0) / (Q * gy.abs().clamp_min(floor)) / hw
        z = (-dd).clone() if dd.requires_grad else (-dd).clone().requires_grad_(True)
        Td = self.model.temperature(xd, torch.zeros(n), z, lpe, lq, lf, mf)
        gz = torch.autograd.grad(Td.sum(), z, create_graph=True)[0]
        rd = (Q * Td - 1.0) / (Q * gz.abs().clamp_min(floor)) / dd.clamp_min(1e-6)
        return rw, rd[dmask]

    def _melt_hinge(self, sp: "SourceParams", sources, boxes, gen):
        """Hinge on the peak centreline surface temperature at random settings inside each machine's box."""
        n, nx, margin = self.cfg["n_melt"], 48, self.cfg["melt_margin"]
        terms = []
        for src, box in boxes.items():
            u = torch.rand(8 * n, 3, generator=gen)  # oversample, then keep settings inside the envelope
            lu = lambda lo_hi, x: math.log(lo_hi[0]) + x * (math.log(lo_hi[1]) - math.log(lo_hi[0]))  # noqa: E731
            P = torch.exp(lu(box["P_W"], u[:, 0]))
            v_mm = torch.exp(lu(box["v_mm_s"], u[:, 1]))
            d_mm = torch.exp(lu(box.get("spot_d_mm", [1.0, 1.0]), u[:, 2]))
            if src in self._psi_min:
                d_eff = d_mm if src not in self.cfg["learn_sigma_sources"] else torch.ones_like(d_mm)
                keep = (P / torch.sqrt(v_mm * d_eff**3)) >= self._psi_min[src]
                P, v_mm, d_mm = P[keep][:n], v_mm[keep][:n], d_mm[keep][:n]
            else:
                P, v_mm, d_mm = P[:n], v_mm[:n], d_mm[:n]
            if len(P) == 0:
                continue
            v, spot = v_mm * 1e-3, d_mm * self.cfg["spot_d_to_sigma"] * 1e-3
            idx = torch.full((len(P),), sources.index(src), dtype=torch.long)
            mats = self._src_mats[src]
            mid = mats[self._rand_mid(len(mats), len(P), gen)]
            sig, lpe, lq, lf = self._dimless(sp, idx, P, v, spot, mid)
            m = len(P)
            xi = torch.linspace(3.0, -12.0, nx)[None, :].expand(m, nx)
            rep = lambda a: a[:, None].expand(m, nx)  # noqa: E731
            Tpk = self.model.temperature(xi, torch.zeros(m, nx), torch.zeros(m, nx), rep(lpe), rep(lq), rep(lf),
                                         self.bank.feat[mid][:, None, :]).amax(1)
            terms.append(torch.relu(math.log(1.0 + margin) - torch.log(torch.exp(lq) * Tpk + 1e-12)) ** 2)
        return torch.cat(terms).mean() if terms else torch.tensor(0.0)

    def _data_collocation(self, sig, lpe, lq, lf, W, D, rows, gen, mid):
        """Interior points around selected measured pools, with G precomputed at those (detached) Pe."""
        k = self.cfg["pde_points_per_row"]
        r_scale = (torch.maximum(W / sig, D / sig) + 1.0)[rows].detach()
        n = len(rows) * k
        rr = torch.rand(n, generator=gen) * 2.0 * r_scale.repeat_interleave(k) + 0.05
        v = torch.randn(n, 3, generator=gen)
        v = v / v.norm(dim=1, keepdim=True)
        v[:, 1], v[:, 2] = v[:, 1].abs(), -v[:, 2].abs()
        xi, y, z = (rr[:, None] * v).T.double()
        lpe_r = lpe[rows].detach().repeat_interleave(k)
        Gd = et_field_and_grad(xi, y, z, torch.exp(lpe_r.double()))
        keep = Gd[:, 0] > 1e-10
        return (xi[keep].float(), y[keep].float(), z[keep].float(), lpe_r[keep],
                lq[rows].detach().repeat_interleave(k)[keep], lf[rows].detach().repeat_interleave(k)[keep],
                Gd[keep, 0].float(), Gd[keep, 1:].float(), mid[rows].repeat_interleave(k)[keep])

    @staticmethod
    def _rand_mid(n_mat: int, n: int, gen) -> torch.Tensor:
        """Random material indices; draws nothing when there is one material (keeps the RNG stream, and so
        single-material results, identical to the pre-multi-material code)."""
        if n_mat == 1:
            return torch.zeros(n, dtype=torch.long)
        return torch.randint(n_mat, (n,), generator=gen)

    # ------------------------------------------------------------------ fit / predict
    def fit(self, train: pd.DataFrame, metrics=None, tag: str = "") -> dict:
        c = self.cfg
        g = aggregate(train)
        g = g[g.w.notna() & (g.w > 0)].reset_index(drop=True)
        sources = sorted(g.source.unique())
        n_groups = g.source.value_counts().to_dict()
        eo = c.get("eta_offset")
        sp = SourceParams(sources, {s: s in c["learn_sigma_sources"] for s in sources}, c["init"], c["bounds"],
                          c["learn_f"], n_mat=len(self.bank.names), offset_max=eo["max"] if eo else 0.0,
                          mat_names=list(self.bank.names))
        idx, P, v, spot_sigma, mid = self._tensors(g, sources)
        self._src_mats = {s: torch.tensor(sorted(set(mid[torch.tensor((g.source == s).values)].tolist())))
                          for s in sources}
        n_mat = len(self.bank.names)
        W = torch.tensor(g.w.values * 1e-3, dtype=torch.float32)
        D = torch.tensor(np.nan_to_num(g.d.values) * 1e-3, dtype=torch.float32)
        dmask = D > c["depth_min_mm"] * 1e-3
        lam = c["lambda_phys"]
        gen = torch.Generator().manual_seed(c["seed"])
        torch.manual_seed(c["seed"])
        w_anchor, w_melt = c.get("w_anchor", 0.0), c.get("w_melt", 0.0)
        pool = make_pool(self.pc, c["pool_interior"], c["pool_surface"], self.pc["pool"]["seed"], _Quiet()) \
            if (lam > 0 or w_anchor > 0) else None
        anchor = copy.deepcopy(self.model).eval() if w_anchor > 0 else None  # frozen physics-only field
        if anchor is not None:
            for prm in anchor.parameters():
                prm.requires_grad_(False)
        boxes = {s: c["machine_boxes"][s] for s in sources if w_melt > 0 and s in c.get("machine_boxes", {})}
        if sp.r_off is not None:
            sp.present = torch.zeros(len(sources), n_mat, dtype=torch.bool)
            sp.present[idx, mid] = True
        if c["learn_f"]:
            sp.f_fixed = torch.tensor([n_groups.get(s, 0) < c.get("f_min_groups", 0) for s in sources])
        # melting envelope: only require melting at settings at least as energetic as the weakest successful
        # training track of that source, measured by psi = P / sqrt(v d^3) (d = 1 where the spot is unknown)
        self._psi_min = {}
        if c.get("melt_envelope", False):
            for s in boxes:
                gs = g[g.source == s]
                d = gs.spot_d_mm.values if s not in c["learn_sigma_sources"] else np.ones(len(gs))
                self._psi_min[s] = float(np.min(gs.P_W.values / np.sqrt(gs.v_mm_s.values * d**3)))
        eta_prior = c.get("eta_prior")
        sigma_surf = torch.tensor(self.pc["surface_loss_sigma_mm"] * 1e-3)
        opt = torch.optim.Adam([{"params": self.model.parameters(), "lr": c["lr_net"]},
                                {"params": sp.parameters(), "lr": c["lr_src"]}])
        sched = None
        if c.get("lr_schedule") == "cosine":  # decay both groups to lr_min_frac x lr; default: constant LR
            fmin, n_steps = c.get("lr_min_frac", 0.05), c["steps"]
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: fmin + (1 - fmin) * 0.5 * (1 + math.cos(math.pi * min(s, n_steps) / n_steps)))
        t0 = time.time()
        for step in range(1, c["steps"] + 1):
            sig, lpe, lq, lf = self._dimless(sp, idx, P, v, spot_sigma, mid)
            gb = c.get("geo_batch")
            if gb and gb < len(g):  # minibatch of parameter sets for the isotherm loss (stochastic, unbiased)
                bsel = torch.randperm(len(g), generator=gen)[:gb]
                rw, rd = self._iso_residuals(sig[bsel], lpe[bsel], lq[bsel], lf[bsel], W[bsel], D[bsel], dmask[bsel],
                                             mid[bsel])
            else:
                rw, rd = self._iso_residuals(sig, lpe, lq, lf, W, D, dmask, mid)
            if c.get("geo_loss", "logT") == "newton":  # Huber: Newton steps far from the edge are only a direction
                hub = lambda r: torch.nn.functional.huber_loss(r, torch.zeros_like(r), delta=c["huber_delta"])  # noqa: E731
                l_geo = hub(rw) + (hub(rd) if len(rd) else 0.0)
            else:
                l_geo = (rw**2).mean() + ((rd**2).mean() if len(rd) else 0.0)
            loss = l_geo
            l_pde = l_bc = l_pd = l_anc = l_melt = torch.tensor(0.0)
            if anchor is not None:  # keep the correction near the physics-only PINN across the parameter box
                na = c["n_anchor"]
                ai = torch.randint(len(pool["int"]["G"]), (na,), generator=gen)
                lq_a, lf_a = sample_params(na, self.pc, gen)
                Pa = pool["int"]
                mf_a = self.bank.feat[self._rand_mid(n_mat, na, gen)]
                args_a = (Pa["xi"][ai], Pa["y"][ai], Pa["z"][ai], Pa["lpe"][ai], lq_a, lf_a, mf_a)
                with torch.no_grad():
                    B0 = anchor.correction(*args_a)
                l_anc = ((self.model.correction(*args_a) - B0) ** 2).mean()
                loss = loss + w_anchor * l_anc
            if boxes:  # printed tracks melted: peak surface T >= (1 + margin) T_liq inside the melting region
                l_melt = self._melt_hinge(sp, sources, boxes, gen)
                loss = loss + w_melt * l_melt
            l_prior = torch.tensor(0.0)
            if eta_prior:  # log-normal prior on eta, worth `strength` tracks of relative noise `noise`
                ar = torch.arange(len(sources))
                z = (torch.log(sp.eta(ar)) - math.log(eta_prior["mu"])) / eta_prior["s"]
                l_prior = eta_prior["strength"] * eta_prior["noise"] ** 2 * (z**2).sum() / (2 * len(g))
                loss = loss + l_prior
            l_off = torch.tensor(0.0)
            if eo:  # Gaussian prior on the per-(machine, alloy) log-eta offsets, worth `strength` tracks
                l_off = eo["strength"] * eo["noise"] ** 2 * ((sp.log_offset() / eo["s"]) ** 2).sum() / (2 * len(g))
                loss = loss + l_off
            if lam > 0:
                bi, bs = c["batch_interior"], c["batch_surface"]
                ii = torch.randint(len(pool["int"]["G"]), (bi,), generator=gen)
                si = torch.randint(len(pool["surf"]["G"]), (bs,), generator=gen)
                lq_i, lf_i = sample_params(bi, self.pc, gen)
                lq_s, lf_s = sample_params(bs, self.pc, gen)
                Pp, S = pool["int"], pool["surf"]
                mi, ms = self._rand_mid(n_mat, bi, gen), self._rand_mid(n_mat, bs, gen)
                l_pde = (self.phys.interior(self.model, Pp["xi"][ii], Pp["y"][ii], Pp["z"][ii], Pp["lpe"][ii], lq_i,
                                            lf_i, Pp["G"][ii], Pp["dG"][ii], mi) ** 2).mean()
                l_bc = (self.phys.surface(self.model, S["xi"][si], S["y"][si], S["lpe"][si], lq_s, lf_s, S["G"][si],
                                          S["dG"][si], sigma_surf, ms) ** 2).mean()
                rows = torch.randint(len(g), (min(c["pde_rows_per_step"], len(g)),), generator=gen)
                col = self._data_collocation(sig, lpe, lq, lf, W, D, rows, gen, mid)
                l_pd = (self.phys.interior(self.model, *col) ** 2).mean()
                loss = loss + lam * (l_pde + l_bc + l_pd)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step} ({tag})")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.model.parameters()) + list(sp.parameters()), c["grad_clip"])
            opt.step()
            if sched is not None:
                sched.step()
            if metrics is not None and (step % c["log_every"] == 0 or step == 1):
                metrics.write(dict(unit=tag, step=step, loss=loss.item(), geo=float(l_geo), pde=l_pde.item(),
                                   lr_scale=opt.param_groups[0]["lr"] / c["lr_net"],
                                   anchor=l_anc.item(), melt=l_melt.item(), eta_prior=l_prior.item(), eta_off_prior=l_off.item(),
                                   bc=float(l_bc), pde_data=float(l_pd), rw_rms=float(rw.pow(2).mean().sqrt()),
                                   wall_s=time.time() - t0, **{f"{s}_{k}": v for s, d in sp.as_dict().items()
                                                               for k, v in d.items() if v is not None}))
        self.params = sp.as_dict()
        self._sp, self._sources = sp, sources
        # catchment for the mass-balance height, from predicted widths on the training sets
        pred = self._predict_groups(g)
        for src in sources:
            m = (g.source == src) & (g.h > 0)
            base = self._h_base(g[m], pred.w.values[m.values])
            ok = base > 0
            self.catchment[src] = float(np.exp(np.mean(np.log(g.h[m].values[ok]) - np.log(base[ok])))) \
                if ok.any() else float("nan")
        return dict(params=self.params, catchment=self.catchment, fit_seconds=time.time() - t0)

    def _h_base(self, g, w_mm):
        mdot = g.powder_feed_g_min.values / 1000.0 / 60.0
        rho = self.rho_room[self.bank.index(g.material).numpy()]
        area = mdot / (rho * g.v_mm_s.values * 1e-3)
        return 1.5 * area / (np.maximum(w_mm, self.cfg["h_width_floor_mm"]) * 1e-3) * 1e3

    @torch.no_grad()
    def dimless_for(self, g: pd.DataFrame):
        """(sigma [m], log Pe, log Q, log f, material index) for parameter-set rows of a fitted model."""
        sp, sources = self._sp, self._sources
        src_eff = [s if s in sources else self.transfer[s] for s in g.source]
        idx = torch.tensor([sources.index(s) for s in src_eff], dtype=torch.long)
        _, P, v, spot_sigma, mid = self._tensors(g, sources + [s for s in g.source.unique() if s not in sources])
        sig = torch.where(torch.tensor([self.params[s]["sigma_mm"] is not None and s == o
                                        for s, o in zip(src_eff, g.source)]),
                          sp.sigma_m(idx, spot_sigma), spot_sigma)
        b = self.bank
        lpe = torch.log(v * sig / self.alpha0[mid])
        eta = sp.eta(idx, mid)
        ov = getattr(self, "eta_override", None) or {}  # e.g. what-if eta for an uncalibrated machine (web app)
        if ov:
            eta = torch.where(torch.tensor([s in ov for s in g.source]),
                              torch.tensor([float(ov.get(s, 0.0)) for s in g.source]), eta)
        lq = torch.log(eta * P / (b.k0[mid] * sig * b.dTm[mid]))
        lf = torch.log(sp.f(idx))
        return sig, lpe, lq, lf, mid

    @torch.no_grad()
    def _predict_groups(self, g: pd.DataFrame) -> pd.DataFrame:
        sig, lpe, lq, lf, mid = self.dimless_for(g)
        b = self.bank
        self.model.eval()
        w, d, _ = melt_pool_table(self.model, lpe, lq, lf, span=self.cfg["span"], iters=self.cfg["iters"],
                                  mfeat=b.feat[mid])
        self.model.train()
        return pd.DataFrame({"param_group": g.param_group.values, "w": (w * sig).numpy() * 1e3,
                             "d": (d * sig).numpy() * 1e3})

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        g = aggregate(df)
        pr = self._predict_groups(g)
        src_eff = [s if s in self.catchment else self.transfer[s] for s in g.source]
        c = np.array([self.catchment[s] for s in src_eff])
        pr["h"] = c * self._h_base(g, pr.w.values)
        out = df[["track_id", "param_group"]].merge(pr, on="param_group", how="left").set_index("track_id")
        return out.loc[df.track_id].rename(columns={"w": "width_mm", "d": "depth_mm", "h": "height_mm"})


class _Quiet:
    def info(self, *a, **k):
        pass
