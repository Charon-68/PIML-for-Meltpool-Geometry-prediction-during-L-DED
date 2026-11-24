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
