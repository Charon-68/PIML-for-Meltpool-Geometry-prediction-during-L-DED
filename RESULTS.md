# Results log

## baselines_v1 (2026-11-24)

- **Run:** `runs/20261124-165407_baselines_v1`
- **Code:** commit `e527750`
- **Data:** `data/processed/tracks_v3.csv` (sha256 `50eb458d…`)
- **Config:** `configs/baselines.json`

### Setup

- **Rows:** Akhavan 2023 and Feenstra 2021 laser-powder DED, all alloys: 2,255 rows in 356 parameter sets.
- **Removed (listed in `dropped.jsonl`):** 38 rows with no geometry and 1 row with no feed.
- **Split:** 5-fold GroupKFold on `param_group`, so repeated runs of the same parameter set never sit on both sides of a split.
- **Repeat floor:** predicts the mean of the other repeats of the same parameter set. It measures measurement and process noise and is not a model.

### SS316L test rows (the lab material)

MAE is in mm; MAPE only counts rows where the true value is at least 0.05 mm.

| Model | Width MAE / R² / MAPE | Depth MAE / R² / MAPE | Height MAE / R² / MAPE |
|---|---|---|---|
| repeat floor (noise) | 0.077 / 0.87 / 7.5% | 0.041 / 0.93 / 12.1% | 0.066 / 0.92 / 14.0% |
| L0 Eagar–Tsai, fitted η (σ) + mass-balance height | 0.190 / 0.56 / 18.7% | 0.129 / 0.50 / 35.7% | 0.273 / 0.09 / 52.6% |
| L1 power law | 0.154 / 0.71 / 14.9% | 0.112 / 0.10 / 25.9% | 0.175 / 0.59 / 35.7% |
| L1 GBM trained on 316L only | 0.114 / 0.83 / 11.3% | 0.065 / 0.87 / 19.9% | 0.104 / 0.83 / 23.0% |
| **L1 GBM trained on all alloys** | **0.109 / 0.85 / 11.0%** | **0.061 / 0.88 / 18.7%** | **0.102 / 0.84 / 22.4%** |
| L1 GBM 316L + Eagar–Tsai features | 0.109 / 0.86 / 10.5% | 0.063 / 0.88 / 19.0% | 0.108 / 0.81 / 23.3% |

The Feenstra 316L subset is only 85 rows, but the gap between models is larger there. Depth MAE is 0.050 for the all-alloy GBM, 0.088 for the 316L-only GBM and 0.209 for Eagar–Tsai.

### Fitted physics parameters (mean ± std over folds)

- **Akhavan:**
  - η = 0.361 ± 0.008.
  - σ = 0.241 ± 0.014 mm. This implies a spot diameter of about 4σ ≈ 0.96 mm, a plausible value for the LENS head whose spot size the paper does not state.
  - Powder catchment = 0.089.
- **Feenstra (spot taken from the data):**
  - η = 0.198 ± 0.018, with a fit cost 10× higher than Akhavan's.
  - A single η cannot fit the 1–5 mm spots and 0.8–4 kW range of this dataset with a bare-plate, constant-property model.

### What this says

1. **A tree model already gets close to the noise floor on in-distribution 316L.** Width MAE is 0.109 against a floor of 0.077 mm. The physics models' advantage will not show up in random cross-validation. It has to be shown with **data-efficiency curves** and **extrapolation splits** (held-out corners of P–v space, held-out dataset or machine). Those are the next experiments.
2. **One model trained on all alloys beats a model trained on 316L only,** most clearly on the small Feenstra 316L subset. This is early evidence for the RESEARCH.md decision: use one material-conditioned model, not one model per material.
3. **Closed-form Eagar–Tsai is a weak predictor here, especially at kW / mm-spot scale.** It ignores the powder heat sink, latent heat, temperature-dependent properties and fluid flow. That is the gap the PINN (temperature-dependent properties, apparent heat capacity, learned η) is meant to close. A fixed fit of Eagar–Tsai does not transfer between the two machines.
4. **Adding Eagar–Tsai predictions as features does not help the GBM in-distribution.** They are smooth functions of P and v, which the GBM already sees. Any benefit should appear in the low-data and extrapolation regimes.

### Caveats

- **The 316L properties are temperature-averaged constants.** T_solidus and T_liquidus are still marked "to verify".
- **The Feenstra repeat floor rests on only 2 rows.** Ignore it.
- **The 316L-only models appear in the "all_alloys" table with 316L rows only,** because they cannot predict other alloys.

## data_eff_v2 (2026-11-24): where does physics help?

- **Run:** `runs/20261124-171836_data_eff_v2`
- **Code:** commit `ea0665b`
- **Data:** `tracks_v3.csv`
- **Config:** `configs/data_efficiency.json`
- **Size:** 95 units, all completed.
- **Earlier attempt:** `data_eff_v1` was stopped partway by the app and superseded (see `STOPPED.txt` in that run).
- **Scope:** every experiment is evaluated on SS316L only.
- **Figures:** `docs/figures/data_eff_v2_learning_curve.png` and `docs/figures/data_eff_v2_cross_machine.png`. The y-axis is clipped at 0.5 mm, so off-scale curves are the models that blew up.

### 1. Learning curve: train on N Akhavan parameter sets, test on held-out folds (MAE in mm)

5-fold grouped cross-validation × 3 random draws per N.

| N sets | Eagar–Tsai | ET + correction | Power law | GBM 316L | GBM + other alloys | GBM + physics features |
|---|---|---|---|---|---|---|
| **Width** | | | | | | |
| 3 | **0.213** | 0.300 | blows up | 0.259 | 0.236 | 0.264 |
| 5 | **0.196** | 0.219 | 0.256 | 0.236 | 0.208 | 0.231 |
| 10 | 0.196 | **0.150** | 0.203 | 0.220 | 0.193 | 0.229 |
| 20 | 0.186 | **0.153** | 0.181 | 0.170 | 0.160 | 0.168 |
| 40 | 0.185 | 0.124 | 0.141 | 0.128 | **0.111** | 0.124 |
| all (~73) | 0.186 | 0.120 | 0.137 | **0.096** | **0.096** | 0.103 |
| **Depth** | | | | | | |
| 3 | **0.130** | 0.219 | blows up | 0.215 | 0.209 | 0.210 |
| 5 | **0.128** | 0.150 | 0.562 | 0.182 | 0.197 | 0.180 |
| 10 | 0.126 | **0.092** | 0.162 | 0.159 | 0.178 | 0.155 |
| 20 | 0.126 | **0.083** | 0.124 | 0.126 | 0.142 | 0.118 |
| 40 | 0.129 | 0.094 | 0.118 | 0.097 | 0.096 | **0.089** |
| all | 0.129 | 0.086 | 0.109 | 0.063 | 0.065 | **0.062** |
| **Height** | | | | | | |
| 3 | 0.296 | 0.470 | blows up | **0.258** | 0.263 | 0.263 |
| 10 | 0.296 | 0.258 | 0.254 | **0.201** | 0.214 | 0.204 |
| 40 | 0.287 | 0.188 | 0.173 | **0.106** | **0.106** | 0.115 |
| all | 0.276 | 0.183 | 0.168 | 0.096 | **0.089** | 0.095 |

- **Width and depth:**
  - With **≤5 parameter sets**, plain Eagar–Tsai (2 fitted numbers) is best. Its depth error at N = 3 is 0.13 mm, against about 0.21 mm for every data-driven model.
  - At **10–20 sets**, physics with a small learned correction is best.
  - **Data-driven models only take over at about 40 sets.**
  - This is the regime of our Meltio test (20–30 tracks planned), so the physics prior matters exactly where the lab data will sit.
- **Height:** the mass-balance height model (one fitted catchment) is weak at every N. The physics of bead height (powder catchment, bead shape) needs more than conservation of mass.
- **Power law:** unregularised OLS on 3 sets is singular and blows up. That is a reminder to regularise.

### 2. Extrapolation: hold out the top or bottom 20% of P/v or of feed/v (Akhavan)

No model dominates. Two things stand out:

- **High-energy corner (most relevant for avoiding keyholing):** every model is poor.
  - Depth MAE is 0.23–0.90 mm; GBM is best at 0.232.
  - On height, trees cannot extrapolate (0.47 mm). The power law (0.32) and Eagar–Tsai + correction (0.41) do better because they are monotone.
- **Low-energy corner (lack-of-fusion side):** physics-based models do best on depth (ET + correction 0.071 vs GBM 0.112). On width the power law is best (0.080), ahead of ET + correction (0.092) and GBM (0.128).

### 3. New machine: train on Akhavan (Optomec, ≤500 W, ~1 mm spot), test on Feenstra 316L (Trumpf, 0.8–4 kW, 1–5 mm spot)

k = number of Feenstra 316L parameter sets added for calibration; 5 draws per k.

| k | Eagar–Tsai | ET + correction | Power law | GBM 316L | GBM + Feenstra IN625/HX* |
|---|---|---|---|---|---|
| **Depth** | | | | | |
| 0 | 0.686 | 1.891 | 9.534 | 0.403 | **0.138** |
| 3 | 0.189 | 0.601 | 7.251 | 0.300 | **0.111** |
| 10 | 0.216 | 0.558 | 4.411 | 0.184 | **0.094** |
| **Width** | | | | | |
| 0 | 0.577 | 0.843 | 0.460 | 1.165 | **0.299** |
| 10 | 0.496 | 1.151 | 0.442 | 0.344 | **0.244** |

\* This model sees other alloys printed on **the target machine**, so it is not zero-shot with respect to the machine. That is the realistic Meltio scenario if we print a second alloy, and it shows that **machine and process identity carries more information than alloy identity**.

- **Eagar–Tsai with Akhavan's η fails zero-shot,** with depth error 0.69 mm.
- **Re-fitting η on just 3 Feenstra sets cuts the depth error to 0.19 mm,** beating the 316L GBM at k = 3 (0.30) and k = 0 (0.40). This is exactly the planned S3 calibration step.
- **Learned corrections in raw log(P, v) extrapolate catastrophically** across a 10× power range (ET + correction, power law).

### Implications for the PINN and the lab plan

1. **Keep a hard physics backbone, with η per machine–process, recalibrated on a handful of Meltio tracks.** Physics-only beats every data-driven model below ~10 sets.
2. **Correction terms must be bounded and expressed in dimensionless inputs** (ΔH/h_s, Péclet number, d/σ), not raw log P. Unbounded corrections blew up off-distribution.
3. **Height needs its own physics.** At minimum: catchment efficiency, a bead-shape model and the wire-feed mass balance (simpler for wire, where catchment ≈ 1).
4. **Lab DOE:** plan for at least 20 distinct parameter sets, which is where physics + correction peaked. Repeat a few to measure our own noise floor. If possible, add a second alloy on the Meltio, since same-machine data helped the most.
5. **The extrapolation results show that no current model is trustworthy at the high-energy corner.** That is the main target for the PDE-based model.

## data_eff_pinn_v2 (2026-11-24): thermal PINN v1 vs Eagar–Tsai and GBMs

- **Run:** `runs/20261124-191703_data_eff_pinn_v2`
- **Code:** commit `2aa1d10`
- **PINN:** `runs/20261124-182055_pinn_v1` (best.pt, step 20k)
- **Config:** `configs/data_efficiency_pinn.json`
- **Splits and draws:** same as data_eff_v2.
- **Size:** 95 units, all completed.
- **Invalid earlier run:** `data_eff_pinn_v1`. A fit-cache collision made `L0_pinn_f1` reuse Eagar–Tsai's fitted parameters (see `INVALID.txt` there).
- **Changes from data_eff_v2:**
  - σ is now bounded to [0.1, 1.0] mm.
  - The mass-balance height floors predicted width at 0.1 mm.
  - Eagar–Tsai numbers therefore differ slightly from data_eff_v2.

### Models compared

- **`L0_pinn`:** η, σ (Akhavan) and the liquid-conductivity factor f, fitted to geometry, with widths and depths read from the PINN table.
- **`L0_pinn_f1`:** f fixed at 1.
- **`*_corrected`:** the matching physics model plus the ridge correction in log(P, v, feed).
- Docs: `docs/PINN.md`.

### Selected MAE (mm), SS316L

| Experiment | Target | Eagar–Tsai | PINN f=1 | PINN | ET + corr | PINN + corr | GBM 316L | GBM + aux |
|---|---|---|---|---|---|---|---|---|
| learning curve, N = 3 | depth | **0.129** | 0.132 | 0.132 | 0.215 | 0.191 | 0.215 | 0.209 |
| learning curve, N = 20 | depth | 0.125 | 0.130 | 0.124 | 0.083 | **0.073** | 0.126 | 0.142 |
| learning curve, N = 40 | depth | 0.129 | 0.131 | 0.125 | 0.094 | **0.076** | 0.097 | 0.096 |
| learning curve, all | depth | 0.129 | 0.130 | 0.124 | 0.086 | 0.070 | **0.063** | 0.065 |
| learning curve, N = 20 | width | 0.184 | 0.182 | 0.185 | **0.153** | 0.166 | 0.170 | 0.160 |
| extrapolation, low E | depth | 0.146 | 0.130 | 0.138 | 0.070 | **0.063** | 0.112 | 0.102 |
| extrapolation, high feed | depth | 0.174 | 0.174 | 0.173 | 0.140 | **0.111** | 0.136 | 0.118 |
| extrapolation, high E | width | 0.196 | 0.187 | **0.178** | 0.206 | 0.221 | 0.229 | 0.279 |
| new machine, k = 10 | width | 0.496 | 0.433 | 0.419 | 1.149 | 1.186 | 0.344 | **0.244** |
| new machine, k = 3 | depth | 0.189 | 0.212 | 0.224 | 0.604 | 0.570 | 0.300 | **0.111** |

### What this says (honestly)

1. **Once η is fitted, the physics-only PINN predicts almost the same geometry as Eagar–Tsai** (within about ±0.01 mm almost everywhere).
   - The temperature-dependent properties and latent heat do change the field: pools come out 4–10% larger at fixed η (see docs/PINN.md).
   - The single fitted absorptivity absorbs most of that change.
   - The ~0.13 mm depth gap between physics-only models and the 0.04 mm noise floor is therefore **not caused by** constant properties. Its likely causes are what both models leave out: mass addition and the powder heat sink, melt-pool flow (pool shape), and the beam/powder interaction.
2. **The PINN does help as the backbone of a corrected model.**
   - Learning curve: PINN + correction is the best depth model from N = 10 to N = 40 parameter sets (0.073–0.081 mm vs 0.083–0.094 for ET + correction and 0.097–0.159 for GBMs).
   - Extrapolation: it is best on the low-energy and high-feed depth splits.
   - It still loses to GBMs with all data (0.070 vs 0.063).
3. **On a new machine, same-machine data beats all of the physics.** GBM + Feenstra's other alloys stays the best model. Physics models improve on width over Eagar–Tsai (0.42 vs 0.50 at k = 10) but not on depth.
4. **The liquid-conductivity factor f is poorly identified by width and depth alone.** Its fitted values span the whole [1, 4] range across folds. Some Akhavan fits that hit the σ = 0.1 mm bound also query off the PINN table's low-Pe edge, with up to 224 clipped rows in one fit (logged in `physics_params.jsonl`).
5. **Height is still poor for every physics model.** The mass-balance height is the weak link.

### Next for the PINN (v2 candidates)

- **Data-informed PINN:** train the field on geometry data together with the PDE (the L_geo + λ·L_PDE objective in the proposal). Let the data shape the correction where the physics is incomplete, rather than calibrating a pure-physics table.
- **Physics that is actually missing:**
  - powder/wire mass addition and its heat sink (an energy term proportional to feed rate);
  - anisotropic liquid conductivity, which produces wider, shallower pools from flow;
  - a bead-shape model for height.
- **Multi-material conditioning** (FiLM on property vectors) so IN625 and Hastelloy X data can train the physics too, plus a defect head.

## hybrid_v1 (2026-11-24): data-informed PINN (geometry + physics loss)

- **Run:** `runs/20261124-195714_hybrid_v1`
- **Code:** commit `8a6af78`
- **Warm start:** `runs/20261124-182055_pinn_v1/best.pt`
- **Config:** `configs/hybrid_v1.json`
- **Size:** 46 fits, all completed. Mean fit time is 78 s with physics and 32 s data-only.
- **Comparison:** `scripts/compare_matched.py`. It averages over the 23 units shared with `data_eff_pinn_v2`, which have identical splits, random draws and test rows (test rows verified).

### Models

- **`L2_hybrid_pinn`:** L = L_geo + 1·(L_PDE,pool + L_BC + L_PDE,data).
  - L_geo forces the liquidus isotherm through each measured W and D.
  - η, σ (Akhavan) and f are learned for each source together with the network.
- **`L2_data_only_backbone`:** the same model with λ = 0. It keeps the Eagar–Tsai backbone but has no physics penalty.

### MAE (mm), matched units

| Experiment | Target | Eagar–Tsai | PINN (calibrated) | PINN + ridge | Data-only (λ=0) | **Hybrid (λ=1)** | GBM 316L | GBM + aux |
|---|---|---|---|---|---|---|---|---|
| learning curve, N = 5 | depth | 0.131 | 0.135 | **0.129** | 0.245 | 0.134 | 0.185 | 0.193 |
| learning curve, N = 20 | depth | 0.122 | 0.125 | **0.065** | 0.245 | 0.126 | 0.125 | 0.147 |
| learning curve, all | depth | 0.129 | 0.124 | 0.070 | 0.239 | 0.103 | **0.063** | 0.065 |
| learning curve, all | width | 0.186 | 0.187 | 0.128 | 0.437 | 0.225 | **0.096** | **0.096** |
| extrapolation, low E | depth | 0.146 | 0.138 | **0.063** | 0.118 | 0.098 | 0.112 | 0.102 |
| extrapolation, low feed | width | 0.316 | 0.297 | 0.124 | 0.300 | 0.077 | 0.119 | **0.070** |
| extrapolation, high feed | width | 0.208 | 0.214 | 0.353 | 0.705 | 0.457 | 0.183 | **0.142** |
| new machine, k = 3 | width | 0.500 | 0.437 | 1.328 | 0.827 | 0.276 | 0.646 | **0.269** |
| new machine, k = 10 | width | 0.637 | 0.546 | 1.280 | 1.708 | 0.458 | 0.355 | **0.241** |
| new machine, k = 10 | depth | 0.174 | 0.205 | 0.429 | 0.342 | 0.170 | 0.183 | **0.097** |

### What this says

1. **The physics term is essential.** Removing it (λ = 0) makes the field overfit the measured edges: training residual goes to about 1e-4 while test error is 2–4× worse than with physics on, in every experiment.
2. **Where the hybrid PINN helps:**
   - **New machine, width:** 0.276 mm with 3 calibration sets, vs 0.44–0.50 for calibrated physics and 0.65 for a 316L GBM. It essentially matches the GBM that also sees other alloys printed on the new machine (0.269), without using them.
   - **Depth with all data:** 0.103 vs 0.124–0.129 for calibrated physics.
   - **The low-feed and low-energy extrapolation splits.**
3. **Where it does not:**
   - **In-distribution width is worse than calibrated physics** (0.225 vs 0.186 with all data).
   - **It does not beat PINN + ridge correction or GBMs in-distribution.**
   - **Height (mass balance) gets worse on the new machine.**
4. **Likely cause of the width/depth trade-off:** L_geo is a log-temperature residual at the measured edge. Near the width edge the surface temperature gradient is shallow, so a small temperature error corresponds to a large width error, and the loss under-weights width.
   - **Fix:** convert each residual to a length with one Newton step, Δ = (Q·T\* − 1) / (Q·|∂T\*/∂n|). The loss is then in mm for both dimensions.

### Next steps

- **Geometry-space isotherm loss** (Newton-distance), then re-run the matched units.
- **A learned height model.** Height from mass balance is now the weakest output.
- **Before the Meltio test:** run the same pipeline with the Meltio parameter range, so that 3–10 Meltio tracks can calibrate η, σ and f, in the "new machine" setup above.

## hybrid_v2 (2026-11-24): geometry-space (Newton-distance) isotherm loss

- **Run:** `runs/20261124-204208_hybrid_v2`
- **Code:** commit `a3f2122`
- **Config:** `configs/hybrid_v2.json`
- **Size:** 23 units, all completed, matched to hybrid_v1 and data_eff_pinn_v2.
- **The loss:** the edge temperature mismatch becomes a relative width/depth error via one Newton step, Δ = (Q·T\* − 1) / (Q·|∂T\*/∂n|), with a Huber loss (δ = 0.3).
  - `tests/test_hybrid.py` checks that it equals the relative geometric error to within 0.01 on the Eagar–Tsai field.

### MAE (mm), matched units

| Experiment | Target | Calibrated PINN | PINN + ridge | Hybrid, logT loss (v1) | **Hybrid, Newton loss (v2)** | GBM 316L | GBM + aux |
|---|---|---|---|---|---|---|---|
| learning curve, N = 5 | width | 0.200 | 0.247 | 0.208 | **0.182** | 0.225 | 0.208 |
| learning curve, N = 20 | width | 0.184 | **0.148** | 0.255 | 0.200 | 0.175 | 0.165 |
| learning curve, all | width | 0.187 | 0.128 | 0.225 | 0.182 | **0.096** | **0.096** |
| learning curve, all | depth | 0.124 | 0.070 | 0.103 | 0.081 | **0.063** | 0.065 |
| extrapolation, low feed | depth | 0.098 | 0.071 | 0.110 | 0.053 | 0.055 | **0.048** |
| extrapolation, high E | height | 0.439 | 0.435 | 0.383 | **0.288** | 0.472 | 0.536 |
| new machine, k = 3 | width | 0.437 | 1.328 | 0.276 | 0.536 | 0.646 | **0.269** |
| new machine, k = 10 | width | 0.546 | 1.280 | 0.458 | 1.221 | 0.355 | **0.241** |

### What this says

1. **The fix worked in-distribution.**
   - Width error with all data falls from 0.225 to 0.182 mm, back to the calibrated-physics level.
   - Depth falls from 0.103 to 0.081 mm.
   - Width at N = 5 (0.182) is now the best of any model.
   - Low-feed depth (0.053) matches the GBMs, and high-energy height (0.288) is the best of any model.
2. **It broke new-machine transfer.**
   - **15.7% of Feenstra test tracks are predicted to have no melt pool at all** (hybrid_v1: 4.6%; learning curve: 0.4%).
   - Fitting the field tightly to a few calibration edges bends it, so at unseen high-power / large-spot settings the peak temperature drops below the liquidus.
   - The two k = 3 draws differ widely (width MAE 0.215 vs 0.856), so transfer is fragile.
3. **So neither loss is a uniform win.** The PDE penalty alone does not keep the field physical away from the data.

### Next fix (not yet run)

- **Anchor regularisation:** penalise the correction for drifting from the physics-only PINN (‖B − B_v1‖²) at parameters away from the training tracks.
- **Melting-existence hinge:** every printed track melted, so add a hinge that keeps the peak surface temperature above the liquidus across the target machine's parameter box.
- **Then re-run the same 23 units.**

## hybrid_v3 (2026-11-24): anchor + melting-existence regularisers

- **Run:** `runs/20261124-210912_hybrid_v3`
- **Code:** commit `eb3ce30`
- **Config:** `configs/hybrid_v3.json`
- **Size:** 27 units, all completed: 23 matched units plus 4 hinge-only ablation units.
- **Models:**
  - **`L2_hybrid_newton_reg`** = hybrid_v2 (Newton loss) + 0.3·‖B − B_v1‖² (anchor to the physics-only PINN) + 1.0·hinge (peak surface temperature ≥ 1.1·T_liq inside each machine's operating box). The weights were fixed in advance.
  - **`L2_hybrid_newton_melt`** = hinge only, cross-machine units only.

### Collapse fixed

Share of test rows predicted to have no melt pool (new machine):

| Model | Share |
|---|---|
| hybrid_v1 | 4.6% |
| hybrid_v2 | 15.7% |
| hinge only | 7.5% |
| **anchor + hinge** | **0.3%** |

The anchor does most of the work.

### MAE (mm), matched units (selected; full tables via `scripts/compare_matched.py`)

| Experiment | Target | Calibrated PINN | PINN + ridge | Hybrid v1 | Hybrid v2 | **Hybrid v3 (reg)** | GBM 316L | GBM + aux |
|---|---|---|---|---|---|---|---|---|
| learning curve, N = 20 | depth | 0.125 | **0.065** | 0.126 | 0.118 | 0.108 | 0.125 | 0.147 |
| learning curve, N = 20 | width | 0.184 | **0.148** | 0.255 | 0.200 | 0.188 | 0.175 | 0.165 |
| learning curve, all | depth | 0.124 | 0.070 | 0.103 | 0.081 | 0.089 | **0.063** | 0.065 |
| learning curve, all | width | 0.187 | 0.128 | 0.225 | 0.182 | 0.187 | **0.096** | **0.096** |
| extrapolation, low feed | depth | 0.098 | 0.071 | 0.110 | 0.053 | 0.057 | 0.055 | **0.048** |
| new machine, k = 10 | width | 0.546 | 1.280 | 0.458 | 1.221 | 0.401 | 0.355 | **0.241** |
| new machine, k = 10 | height | 0.595 | 9.257 | 1.054 | 1.775 | 0.276 | 0.175 | **0.127** |
| new machine, k = 3 | width | 0.437 | 1.328 | **0.276** | 0.536 | 0.766 | 0.646 | 0.269 |
| new machine, k = 3 | depth | 0.275 | 0.699 | 0.298 | 0.261 | 0.740 | 0.303 | **0.125** |

### What this says

1. **The regularisers keep the field physical away from the data.**
   - The collapse is gone.
   - In-distribution accuracy is roughly unchanged from v2: within about ±0.01 mm, with depth at N = 20 better (0.108).
   - At k = 10 on the new machine, the regularised hybrid is now the best physics-based model for width (0.401) and height (0.276).
2. **k = 3 is dominated by one bad draw.** In repeat 1, Feenstra's η was fitted at 0.59 (typical: 0.19–0.29), overpredicting depth by about 1.3 mm. The other draw is reasonable (depth 0.21, width 0.63). There are two causes:
   - **(a) Too few points:** with 3 calibration sets, η and f are not separately identifiable.
   - **(b) The machine box was too generous.** The hinge asks every corner of the Feenstra box to melt, including 400 W / 33 mm/s / 5 mm spot, which forces η up. Feenstra's own "Excluded" (unmeasured, likely failed) tracks sit near that corner (400 W, 3.5 mm spot). So the "every setting melts" assumption is wrong there.

### Next fixes (not run)

- **Shrink the hinge region** to the energy range where tracks are known to have formed: the observed successful-deposit envelope, e.g. a minimum ΔH/h_s.
- **Add an η prior,** e.g. a log-normal around 0.3, and fix f = 1 when fewer than about 5 calibration sets are available.
- **Meltio plan:** collect at least 10 calibration parameter sets rather than 3, because k = 10 is where the hybrid becomes reliable.

## hybrid_v4 (2026-11-24): melting envelope + η prior + f fixed for sparse sources

- **Run:** `runs/20261124-215019_hybrid_v4`
- **Code:** commit `e92ee1f`
- **Config:** `configs/hybrid_v4.json`
- **Size:** 23 matched units, all completed.
- **Changes from v3:**
  - The melting hinge only samples settings with ψ = P/√(v·d³) ≥ the weakest successful training track of that source.
  - Log-normal η prior (μ 0.3, s 0.5), weighted as about 2 tracks.
  - f is held at 1 when a source has fewer than 5 training sets.
  - All settings were fixed in advance.

### MAE (mm), matched units

| Experiment | Target | Calibrated PINN | PINN + ridge | Hybrid v1 | Hybrid v3 | **Hybrid v4** | GBM 316L | GBM + aux |
|---|---|---|---|---|---|---|---|---|
| new machine, k = 3 | depth | 0.275 | 0.699 | 0.298 | 0.740 | 0.270 | 0.303 | **0.125** |
| new machine, k = 3 | width | 0.437 | 1.328 | 0.276 | 0.766 | 0.335 | 0.646 | **0.269** |
| new machine, k = 10 | depth | 0.205 | 0.429 | 0.170 | 0.198 | 0.170 | 0.183 | **0.097** |
| new machine, k = 10 | width | 0.546 | 1.280 | 0.458 | 0.401 | 0.550 | 0.355 | **0.241** |
| new machine, k = 10 | height | 0.595 | 9.257 | 1.054 | 0.276 | 1.027 | 0.175 | **0.127** |
| learning curve, all | depth | 0.124 | 0.070 | 0.103 | 0.089 | 0.087 | **0.063** | 0.065 |
| learning curve, N = 5 | width | 0.200 | 0.247 | 0.208 | 0.193 | **0.191** | 0.225 | 0.208 |
| extrapolation, low feed | depth | 0.098 | 0.071 | 0.110 | 0.057 | 0.161 | 0.055 | **0.048** |
| extrapolation, low feed | width | 0.297 | 0.124 | 0.077 | 0.174 | 0.083 | 0.119 | **0.070** |

### What this says

1. **The k = 3 failure is fixed.**
   - Feenstra η is now 0.20 / 0.25 in the two draws, against 0.59 in v3's bad draw.
   - k = 3 depth is 0.270, the best physics-based value. Width is 0.335.
   - Neither draw is catastrophic: depth 0.18 / 0.36, width 0.47 / 0.20.
2. **It costs some accuracy elsewhere.**
   - At k = 10 (f learned again), width (0.550) and mass-balance height (1.027) are worse than v3 (0.401 / 0.276).
   - Low-feed depth is worse (0.161 vs 0.057).
   - The no-melt rate on the new machine is 4.6% (v3: 0.3%), because the hinge now covers less of the parameter box.
3. **No hybrid variant is uniformly best,** and none beats the GBM that sees other alloys from the same machine.

| Variant | Strength |
|---|---|
| v4 | Most robust with very few calibration tracks |
| v3 | Most accurate at k = 10 |
| v2/v3 | Best in-distribution low-feed depth |

### Caveat on model selection

v1 → v4 were each designed after looking at the previous variant's matched-unit test results. The choice among them is therefore optimistically biased on these units. **The Meltio SS316L tracks must stay completely unseen** until one configuration is frozen. The current recommendation for few-track Meltio calibration is **v4**.

### Status of the PINN line

The data-informed PINN works and is physically well-behaved:
- the physics term is essential;
- the anchor prevents collapse;
- the prior handles very few tracks.

Its clearest advantage is a stable physics-based geometry model that calibrates from 3–10 tracks on a new machine. Remaining gaps:
- **Height:** the mass balance is the weakest output.
- **Same-machine multi-alloy data** beats every physics model. That argues for multi-material conditioning as the next PINN step.

## hybrid_mm_v1 — multi-material data-informed PINN

- **Run:** `runs/20261124-225045_hybrid_mm_v1` at commit `c093be2`. The backbone is `runs/20261124-222846_pinn_mm_v1` (SS316L, IN625 and Hastelloy X, conditioned on a 5-dim material descriptor).
- **Setup:** v4 regularisers and η shared per machine across alloys.
  - Auxiliary data goes into training the same way as for L1_gbm_aux: all Feenstra data in learning-curve and extrapolation units, and only Feenstra IN625 and Hastelloy X in cross-machine units.
  - The isotherm loss uses a minibatch of 96 parameter sets per step.
- **Units:** the same 24 units as v4, plus cross-machine k = 0, which is newly possible because Feenstra's η is learned from its other alloys.
- **No-melt rate:** zero predicted no-melt pools in every unit (v4: 4.6% on the new machine).

MAE in mm on matched units (`compare_matched.py`, 23 units shared with v4, v3 and data_eff_pinn_v2; k = 0 against data_eff_pinn_v2 only):

| Unit | Target | ET | hybrid v3 | hybrid v4 | **mm hybrid** | GBM target | GBM + aux |
|---|---|---|---|---|---|---|---|
| new machine, k = 0 | depth | 0.685 | – | – | 0.164 | 0.403 | **0.138** |
| new machine, k = 0 | width | 0.575 | – | – | 0.674 | 1.165 | **0.299** |
| new machine, k = 0 | height | 0.565 | – | – | 0.270 | 0.228 | **0.177** |
| new machine, k = 3 | depth | 0.228 | 0.740 | 0.270 | 0.155 | 0.303 | **0.125** |
| new machine, k = 3 | width | 0.500 | 0.766 | 0.335 | 0.374 | 0.646 | **0.269** |
| new machine, k = 3 | height | 0.376 | 0.364 | 0.610 | 0.237 | 0.240 | **0.143** |
| new machine, k = 10 | depth | 0.174 | 0.198 | 0.170 | 0.158 | 0.183 | **0.097** |
| new machine, k = 10 | width | 0.637 | 0.401 | 0.550 | 0.541 | 0.355 | **0.241** |
| new machine, k = 10 | height | 0.369 | 0.276 | 1.027 | 0.262 | 0.175 | **0.127** |
| learning curve, all | width | 0.186 | 0.187 | 0.196 | 0.686\* | 0.096 | 0.096 |
| extrapolation, high feed | width | 0.208 | 0.377 | 0.347 | 1.216\* | 0.183 | 0.142 |

\* These two cells come from units whose fit diverged; see below.

### What this says

1. **Other alloys calibrate the new machine.** With no Feenstra 316L track at all (k = 0):
   - depth error falls from 0.685 (Eagar–Tsai) to 0.164 and height from 0.565 to 0.270;
   - width gets worse (0.674).
2. **Best physics-based model at k = 3 and k = 10 for depth and height.**
   - k = 3 depth is 0.155 vs 0.270 for v4; k = 10 height is 0.262 vs 1.027.
   - Width is about the same as v4.
3. **GBM + aux is still best** in every new-machine cell.
4. **Fitted parameters are consistent:**
   - Feenstra η is 0.16–0.19 in 23 of 24 units;
   - Akhavan η is about 0.42 (v4: about 0.31);
   - liquid-conductivity factor f is about 2–3.
5. **Optimisation is unstable.** In 2 of 24 units the loss spiked in the last 100 steps:
   - learning-curve all, fold 3: training loss 0.16 → 1.21, Feenstra η 0.17 → 0.58;
   - extrapolation high-feed: training loss 0.15 → 0.76.

   The final parameters were evaluated at the spike, so width is over-predicted by 2–3×. Smaller spikes appear mid-training in other units. The likely cause is the minibatched isotherm loss with a constant learning rate and no decay.
   - Excluding fold 3, learning-curve-all MAE is width 0.185 / depth 0.093 / height 0.231, against v4's 0.196 / 0.080 / 0.272.
   - The divergence is visible in the training loss alone (`train_metrics.jsonl`), not only in test error.

### Caveat on model selection

The same caveat as v1–v4 applies. A fix for the instability, such as a learning-rate decay, would be chosen after seeing these units, so it is biased the same way.

## hybrid_mm_v2 — multi-material hybrid with learning-rate decay

- **Run:** `runs/20261125-001116_hybrid_mm_v2` at commit `6737e6a`.
- **Change from hybrid_mm_v1:** both learning-rate groups decay on a cosine schedule to 5% over the 1,500 steps. Everything else is identical, on the same 24 units plus k = 0.

**The divergence is gone.**
- The largest training loss after step 1,000 is 0.24 in any unit. In v1 it reached 1.21.
- Final-step loss is within 1.25× of step 1,400 in every unit.
- No unit predicts a no-melt pool.
- Fitted parameters across the 24 units:
  - Feenstra η 0.171–0.192;
  - Akhavan η 0.38–0.47;
  - liquid-conductivity factor f about 1.1–2.9.

MAE in mm on matched units (23 shared with v1, v4 and data_eff_pinn_v2; k = 0 against data_eff_pinn_v2):

| Unit | Target | ET | hybrid v4 | mm v1 | **mm v2** | GBM target | GBM + aux |
|---|---|---|---|---|---|---|---|
| new machine, k = 0 | depth | 0.685 | – | 0.164 | 0.154 | 0.403 | **0.138** |
| new machine, k = 0 | width | 0.575 | – | 0.674 | 0.589 | 1.165 | **0.299** |
| new machine, k = 0 | height | 0.565 | – | 0.270 | 0.279 | 0.228 | **0.177** |
| new machine, k = 3 | depth | 0.228 | 0.270 | 0.155 | 0.153 | 0.303 | **0.125** |
| new machine, k = 3 | width | 0.500 | 0.335 | 0.374 | 0.513 | 0.646 | **0.269** |
| new machine, k = 3 | height | 0.376 | 0.610 | 0.237 | 0.258 | 0.240 | **0.143** |
| new machine, k = 10 | depth | 0.174 | 0.170 | 0.158 | 0.162 | 0.183 | **0.097** |
| new machine, k = 10 | width | 0.637 | 0.550 | 0.541 | 0.601 | 0.355 | **0.241** |
| new machine, k = 10 | height | 0.369 | 1.027 | 0.262 | 0.271 | 0.175 | **0.127** |
| learning curve, all | width | 0.186 | 0.196 | 0.686 | 0.185 | 0.096 | 0.096 |
| learning curve, all | height | 0.276 | 0.285 | 0.228 | 0.237 | 0.096 | 0.089 |
| extrapolation, high feed | width | 0.208 | 0.347 | 1.216 | 0.343 | 0.183 | 0.142 |
| extrapolation, high feed | depth | 0.174 | 0.204 | 0.282 | 0.156 | 0.136 | 0.118 |

### What this says

1. **Same-machine results are stable now.** On every learning-curve and extrapolation unit, v2 is close to or better than v4. Taking those units together, it is the best physics-based variant so far.
2. **On the new machine, depth and height are best among the physics models,** about the same as v1: k = 3 depth 0.153 against v4's 0.270.
3. **New-machine width is consistently too narrow.**
   - The median predicted-to-true width ratio is 0.73–0.82 in every cross-machine unit, at k = 0, 3 and 10 alike.
   - The 3 or 10 316L calibration tracks hardly move the solution. Feenstra's η is shared across alloys and set mostly by about 400 IN625 and Hastelloy X parameter sets.
   - So the model fits those alloys' depth well, but carries a 316L width bias it cannot correct.
   - v1's better k = 3 width (0.374) came from fits that had not converged; v2 converges to the biased answer.
4. **GBM + aux is still best** in every new-machine cell.

### Implication for Meltio calibration

Shared-η multi-material training is the right choice when there are no or almost no target-alloy tracks: it gives the best physics-based depth and height. As built, though, a few same-alloy calibration tracks barely change it, which is a problem for width.

Possible fixes, both not yet run:
- give calibration tracks of the target alloy extra weight;
- add a small per-(machine, alloy) η offset with a prior that pulls it toward zero.

### Caveat on model selection

The learning-rate decay was chosen after seeing hybrid_mm_v1's units. It was motivated by the training-loss divergence, but the same optimism caveat as v1–v4 applies, and the Meltio tracks stay unseen.

## hybrid_mm_v3 — per-(machine, alloy) η offset (identifiability bug)

- **Run:** `runs/20261125-010755_hybrid_mm_v3` at commit `d340350`.
- **Change from v2:** a per-(machine, alloy) log-η offset with a Gaussian prior (s = 0.2, worth 2 tracks).
- **Training:** stable. The largest loss after step 1,000 is 0.27.

**The offsets are not identifiable against the machine η.** Their sum with the base is fixed by the data, but the split is not. Both priors are worth only about 2 tracks against hundreds of parameter sets, so Adam's per-parameter dynamics decided the split.

- **Feenstra:** base η drifted to about 0.265, and every alloy offset went to about −0.4 to −0.55. Effective η stayed about 0.16–0.17, as in v2.
- **At k = 0,** the 316L tracks have no offset and so get the inflated base η:
  - width MAE 0.280, the best physics value and on par with GBM + aux (0.299);
  - but this is an artifact: depth is over-predicted 1.6× (MAE 0.254 vs 0.154 in v2).
- **At k = 3,** the 316L offset moved (−0.26 and −0.09):
  - width 0.241, the best of any model including GBM + aux at 0.269;
  - depth 0.179.
- **At k = 10,** the offset went back to about −0.41 / −0.52 and width was 0.562.
- **Akhavan (single alloy):** the offset is fully redundant with η. In one unit (learning curve N = 20, fold 2) it drifted to +0.52, and width MAE averaged 0.448 there.

**Verdict:** not usable as is. The k = 3 width gain is suggestive, but it comes from an unidentified parameter and cannot be trusted. The fix is to centre the offsets over the alloys each machine has data for:
- a single-alloy machine gets no offset;
- an alloy unseen on a machine gets the machine's mean η.

That fix is hybrid_mm_v4.

## hybrid_mm_v4 — centred per-alloy η offsets

- **Run:** `runs/20261125-015053_hybrid_mm_v4` at commit `7d35310`.
- **Change from v3:** each machine's offsets are centred over the alloys it has data for.
  - Identifiability is fixed: Feenstra η is 0.166–0.231 again, offsets stay within ±0.28, and Akhavan has none.
- **Training:** the largest loss after step 1,000 is 0.40; no-melt predictions are 0.05%.

New machine (MAE in mm; k = 0 against data_eff_pinn_v2):

| k | Target | ET | mm v2 | **mm v4** | GBM + aux |
|---|---|---|---|---|---|
| 0 | depth / width / height | 0.685 / 0.575 / 0.565 | 0.154 / 0.589 / 0.279 | 0.152 / 0.555 / 0.348 | 0.138 / 0.299 / 0.177 |
| 3 | depth / width / height | 0.228 / 0.500 / 0.376 | 0.153 / 0.513 / 0.258 | 0.186 / **0.254** / 0.297 | 0.125 / 0.269 / 0.143 |
| 10 | depth / width / height | 0.174 / 0.637 / 0.369 | 0.162 / 0.601 / 0.271 | 0.163 / 0.622 / 0.487 | 0.097 / 0.241 / 0.127 |

The k = 3 and k = 10 rows are matched units (2 draws each).

### What this says

1. **At k = 3 the 316L offset does its job for width.** It moves to +0.18 / +0.28, and the median width ratio goes 0.76 / 0.82 → 0.92 / 1.07.
   - Width MAE is 0.254, the first physics model at or below GBM + aux (0.269) in any new-machine cell.
   - But depth overshoots (median ratio 1.04 / 1.43), so depth and height MAE get worse.
   - The width/depth bias is therefore not purely a heat-input (η) bias: the pool *shape* on Feenstra's machine also differs from the model.
2. **At k = 10 the offset hardly moves** (+0.04 / −0.03), and both width and depth stay under-predicted (ratios 0.69–0.77 and 0.46–0.71).
   - With more calibration sets, the 316L tracks disagree among themselves about η. The parameter-dependent part of the error cannot be absorbed by a single scalar.
3. **The same-machine small-N unit got worse** (learning curve N = 5, width 0.493 vs 0.186):
   - two of five folds landed in poor optima, with Akhavan η 0.77 / 0.66, a training loss that stayed at 0.33, and width MAE 1.23 / 0.56;
   - Akhavan has no offset in v4, so this is optimisation variance in the weakly identified (η, σ) trade-off at 5 parameter sets, which v2 happened to avoid;
   - each unit is a single seed, so the variance across seeds is unmeasured for every hybrid variant.

### Status of the multi-material line (v1–v4)

- mm v2 is the most consistent physics model: the best physics depth and height on the new machine, and v4-level or better on the same machine.
- The per-alloy offset (mm v4) gives the best k = 3 width but trades away depth and is not robust at small N.
- No variant beats GBM + aux overall.

**Eight hybrid variants have now been designed against these same units, so the numbers above are optimistic.** Further variants should not be selected on these units. Freeze a candidate, measure the variance across seeds, and keep the Meltio tracks for the final test.

## Seed check and frozen model (deadline-reduced)

- **Full seed run stopped.** The planned 96-fit seed-variance run (`runs/20261125-023724_hybrid_mm_seeds`, STOPPED.txt) was stopped after 1 fit, because of the deadline.
- **Reduced check instead.** `runs/20261125-024039_hybrid_mm_seeds_k3` refits only the decisive cell, new machine at k = 3 (2 calibration draws), with training seed 1.

| MAE (mm), k = 3 | mm v2 seed 0 | mm v2 seed 1 | mm v4 seed 0 | mm v4 seed 1 |
|---|---|---|---|---|
| depth | 0.153 | 0.152 | 0.186 | 0.179 |
| width | 0.513 | 0.483 | 0.254 | 0.250 |
| height | 0.258 | 0.260 | 0.297 | 0.296 |

The training-seed spread is ≤ 0.03 mm, so the v2 vs v4 trade-off at k = 3 is real and not seed noise:
- v4 halves width error;
- v4 costs about 0.03 mm in depth.

Seed variance in the other units, including the N = 5 failures of v4, was not measured.

**Frozen model for the lab test: hybrid_mm_v2** (`configs/lab.json`, `scripts/predict_lab.py`, protocol in `docs/LAB_PROTOCOL.md`).
- The Meltio is a single-alloy machine, so v4's centred offset is identically zero there and v2 = v4.
- Calibration tracks set the Meltio η directly. The dilution by other alloys that hurt v2 on the Feenstra machine does not apply.
