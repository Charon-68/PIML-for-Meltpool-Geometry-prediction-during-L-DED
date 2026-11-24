# ME 323 Group 2: research findings and proposed design (fresh start)

*Compiled 2026-11-24. The goal is unchanged from the abstract: a PINN that predicts L-DED melt-pool geometry (w, d, h) and defect class from process parameters and material. Its final validation is against our own Meltio M450 single tracks. Nothing here carries over from the old dataset or pipeline.*

Verification legend:
- **[V]** means a landing page, DOI or repo was opened and checked.
- **[P]** means partially checked.
- **[U]** means not verified.

---

## 0. TL;DR

1. **No large public laser-wire DED dataset with width, height and depth exists.** Public DED geometry data with depth labels adds up to only a few hundred tracks. That is exactly why a physics prior matters, and it gives the project a clear story: physics-only → hybrid → PINN, compared through data-efficiency curves.
2. **Should we use L-DED data only?** No, but use the data in tiers. The heat-conduction and isotherm physics is the same for every laser process. The scale is not: an LPBF spot is about 0.1 mm and DED is 1–4 mm, and LPBF speeds are about 100× faster. So we use:
   - laser-wire DED and laser-powder DED for training and validation;
   - LPBF only for pretraining, with dimensionless inputs;
   - wire-arc AM (WAAM) not at all for geometry.
   No published study measures whether LPBF data helps DED, so our ablation would itself be a contribution.
3. **Separate models per material?** No. Each alloy has too few tracks. We would build **one material-conditioned model**:
   - material properties enter through dimensionless groups and FiLM conditioning;
   - each material–process pair gets its own learnable absorptivity η;
   - a short per-material fine-tune (an adapter or the last layer) is optional.
   Per-material models become an ablation baseline. We evaluate with leave-one-material-out splits.
4. **DECIDED (2026-11-24): the lab validation set is SS316L single tracks on the Meltio M450.** 316L is also the alloy with the most public data:
   - Akhavan: 1,997 cross-sections / 92 parameter sets;
   - Feenstra: 86 rows at kW / mm-spot scale, the closest match to the Meltio;
   - MeltpoolNet;
   - the Lancaster Meltio 316L study.
   The 316L Meltio tracks are **test-only**, apart from an optional small calibration subset (stage S3). Other alloys (IN625, Hastelloy X, Ti64, IN718) are used only to help the shared model learn the physics.

---

## 1. Datasets

### Tier 1: laser-wire DED (same process as the Meltio)

| Dataset | Material, size | Inputs | Labels | Access |
|---|---|---|---|---|
| **NIST AM-Bench 2025, AMB2025-05**: laser hot-wire single beads [V] | IN718, 5 settings × 3 beads | P, v, fixed wire feed | Width and depth (8 sections averaged), surface topography, **thermocouples** | **Not released yet.** Email the AM-Bench team. Ideal as a held-out benchmark |
| **DaRUS-2242**: IR imaging of laser-wire DED of AlMg5 [V] doi:10.18419/DARUS-2242 | AlMg5 wire, 31 parameter sets (walls) | P 2.4–4.2 kW, v, wire feed | **Calibrated IR surface temperature fields** (30 Hz CSV), 4 cross-sections | CC BY 4.0, 30 GB. Use it for the **temperature data loss**; there is no width/depth table |
| **Abuabiah et al. 2024**, JMMP 8:204, zenodo 13332919 [V, material unconfirmed] | Laser wire-feed, DoE | P, wire feed, travel speed, angle | Bead W, H (no depth) | CC BY 4.0, 713 kB xlsx |
| **Tampere LW-DED melt-pool images**: zenodo 8058411, 15321517 [V] | IN625 wire | (in README) | Segmented melt-pool images | Open. Lower priority |
| **Liu, Brice & Zhang (Colorado School of Mines)**: arXiv 2103.12662 [V; data not public] | Ti-6Al-4V laser-wire, **179 beads** | P, v, wire feed, hot-wire power | **W, H, depth, dilution, quality label** | **Ask the authors.** Best laser-wire table if they share it |
| **Roberts, Xia & Kennedy (Lancaster)**: ICAC 2022 [V; data not public] | **316L on a Meltio M450**, 246 + 151 tracks | P 550–950 W, v 5–35 mm/s, wire feed 5–55 mm/s | Good/bad label, H, W | **Ask the authors.** Same machine as ours |

### Tier 2: laser-powder DED (same physics and scale, different feedstock)

| Dataset | Material, size | Inputs | Labels | Access |
|---|---|---|---|---|
| **Akhavan et al. 2023**, *Sci. Data* 10:776 [V] doi:10.57760/sciencedb.07121 | **316L, 328 single tracks** (Optomec LENS) | P 200–500 W, v, powder feed | **W, H, D** from etched cross-sections, coaxial melt-pool images | Open. **Main training set** |
| **Feenstra, Molotnikov & Birbilis 2021**, *Mater. Des.* 198 [V] doi:10.17632/8nxk8f36j7.4 | **IN625, Hastelloy X, 316L** (Trumpf) | P, v, **beam diameter**, deposition rate | Melt-pool cross-section dimensions | CC BY 4.0. **Multi-material with spot size** |
| **MeltpoolNet DED subset** [V, rows counted] github.com/BaratiLab/MeltpoolNet | 108 rows: Ti64 90, IN718 7, 316L 6, K403 5 (LENS and electron-beam wire) | P, v, beam D, feed, ρ, Cp, k, Tm | 71 depth, 52 width | No licence file. Cite it |
| **SUPSI LMD IN718** [V] zenodo 3978982 (+3980733, 5607279) | IN718, about 36 P×v conditions | P, v, powder | Position-resolved W, H, melt-pool images (no depth) | CC BY 4.0 |
| **CMU Ancalmo & Narra 2025** [V] doi:10.1184/R1/26065804 | 316L, 45 tracks, **spot 1.5/2.5/3.5 mm** | P, spot, gas | Height, volume | CC BY 4.0 |
| **Texas A&M NSF data challenge** [P] zenodo 21285367 | 316L, P 200–400 W | — | Thermal melt-pool image sequences, height maps | CC BY 4.0 |
| **Mississippi State Ti64**: Dataverse AHYXL9, BWHYEH [V] | Ti64 thin walls | Fixed process | Pyrometer + IR temperatures; 1,564 frames with CT porosity labels | CC0. Temperature-loss and defect sanity checks |
| **Kassel DaKS 316L** doi:10.48662/daks-501; **VUB hyperspectral** zenodo 10409569 [V] | 316L | — | Calibrated MWIR temperature / thermal-anomaly labels | CC BY 4.0, 30–43 GB |

### Tier 3: LPBF (pretraining only, never for validation)

- **MeltpoolNet** (Akbari et al., *Addit. Manuf.* 55, 2022) [V]:
  - regression: 1,796 rows, 25 alloys, 1,688 of them PBF;
  - classification: 1,249 rows, **all PBF**, labelled keyhole 439, desirable 364, LOF 305, balling 133.
  - It includes scalar ρ, Cp, k and Tm per row. It is the only large labelled defect set.
- **NIST AM-Bench 2018/2022** single tracks (IN625, IN718; width, depth, cooling rate) [P/V]. Few conditions, but high quality.

### Simulation (optional PINN sanity check)

- **FLOW-3D DED thermal fields**, zenodo 21549522 [P]: 316, 36 single-track cases, P 2–4.5 kW, nodal temperature histories (HDF5). Useful for checking that our PINN temperature field is reasonable.

### Material properties

**None of the datasets above includes temperature-dependent properties.** Sources:
- Mills 2002 (paywalled; check the library);
- Kim 1975 ANL-75-55, free on OSTI: 304L/316L from 300 to 3000 K, including liquid;
- open Ti64 tables (e.g. *Materials* 12:2052);
- MeltpoolNet's scalar columns, which give consistent room-temperature features.

**Action items:**
- Email NIST AM-Bench for AMB2025-05.
- Email Liu/Brice/Zhang for the 179-bead table.
- Email Roberts (Lancaster) for the Meltio 316L data.

---

## 2. Should the data be L-DED only? (the long answer)

**Same across processes:**
- the conduction PDE;
- the Gaussian surface-flux boundary condition;
- the liquidus-isotherm definition of the pool;
- the dimensionless scaling. Normalized enthalpy ΔH/h_s = ηP / (π h_s √(α v σ³)) and the Péclet number vσ/α collapse melt-pool data across machines and alloys (Hann 2011; King 2014; Rubenchik, Wu & King 2018). Gan et al. 2021 (*Nat. Commun.*) did the same for keyhole depth with a single "keyhole number".

**Different across processes:**

| | LPBF | Laser-powder DED | Laser-wire DED (Meltio) |
|---|---|---|---|
| Spot | 0.05–0.1 mm | 1–4 mm | about 1–2 mm |
| Speed | 500–2000 mm/s | 2–20 mm/s | 5–35 mm/s |
| Péclet | high (≫1) | about 1–3 | about 1–3 |
| Mass addition | Powder layer | Catchment-limited powder stream | Close to 100% catchment; wire enthalpy is a heat sink |
| Main defects | Keyhole, LOF, balling | LOF, excess dilution, porosity | LOF, **dripping / stubbing / humping**, excess dilution |

**Evidence:**
- Transfer *within* DED (across alloys, and between wire and powder) clearly helps with small data:
  - Menon, Mondal & Basak 2022: 316L→IN718 with 10% of the data.
  - Huang, Menon & Basak 2025, *Eng. Comput.* 41:703: +22–40%.
  - Huang et al. 2025, *IJAMT* 138:315: laser-wire synthetic data → laser-powder experiments.
  - Al Saadi & Basak 2025, arXiv 2512.22241 [V]: meta-learning across powder, wire and hybrid L-DED gives R² ≈ 0.9 from only 3–9 target samples.
- No study quantifies LPBF→DED transfer.
- Weaver, Heigel & Lane 2022 found that the scaling laws are about 50% off even within LPBF when spot size changes. So raw LPBF inputs would extrapolate badly.

**Decision:**
- Train and validate on DED (Tiers 1 and 2).
- Use LPBF only as a low-fidelity pretraining source, with dimensionless inputs and normalized targets (d/σ, w/σ).
- Run the ablation "DED-only vs LPBF-pretrained".
- Do **not** transfer the LPBF defect classifier as is; DED needs its own defect definitions (see §4).
- WAAM is excluded: an arc heat source is a different boundary condition. Electron-beam wire data has no public geometry anyway.

---

## 3. Lessons from the literature (PINN methods)

| Paper / repo | What we take from it |
|---|---|
| **Liao et al. 2023**, *Comput. Mech.* 72:499 [V], **github.com/ShuhengLiao/Physics_informed_AM** (PyTorch, 32★, no licence) | Closest to our plan. DED conduction PINN with Gaussian flux, convection and radiation; **η as a trainable parameter** recovered from IR images (0.404 vs 0.40 true); Softplus output; collocation points concentrated near the spot; warm-starting to a new P, v takes fewer than 1/5 of the epochs |
| **Lee & Jeong 2026**, *Addit. Manuf.* 127:105289, arXiv 2604.14562 [V], github.com/hsleecri/MaterialAgnosticTempPred (PolyForm-NC) | **Material-conditioned parametric PINN**: material properties enter through FiLM modulation; output scaled by the Rosenthal peak ηP/(2πkr); Adam → L-BFGS; boundary-condition-first curriculum. Trained on Ti64, IN718 and 316L; generalises zero-shot to AlSi10Mg and Cu. **This is our multi-material template** |
| **Tang … Hosseini 2024**, *Addit. Manuf.* 96:104574 [V] | Label-free PINN that predicts melt-pool size, then infers heat-source parameters from **measured melt-pool dimensions only**. This is our case: geometry labels without temperature |
| **Zhu, Liu & Yan 2021**, *Comput. Mech.* 67:619 [V] | First AM PINN (heat + flow, AM-Bench 2018); hard-constraint boundary conditions |
| **MeltpoolNet**, Akbari 2022 [V] | Geometry-based defect rules: keyhole if d > w/2, LOF if d < layer thickness, balling if l/w is high. Baselines: R² 0.96–0.98 (geometry), 88% accuracy (classification) |
| **Menon, Mondal & Basak 2022**, *Materials* 15:2902 [V] | Multi-fidelity GP with **Eagar–Tsai as low fidelity** for L-DED: –55% RMSE. A strong non-PINN baseline we must beat |
| **Manav et al., MeltpoolINR**, arXiv 2411.18048 [V] | Fourier-feature implicit network; melt-pool boundary as a level set, differentiable in the process parameters |
| Wang, Teng & Perdikaris (grad-norm weighting), the NTK paper, causal training, "Expert's guide to PINNs" arXiv 2308.08468; **jaxpi** repo; **DeepXDE** (residual-based adaptive refinement, hard constraints) | Training recipe |

**Gaps we can claim** (nothing verified in the literature does these):
- a quasi-steady **moving-frame** PINN for DED;
- a PINN with a **joint defect head**;
- a measured LPBF→DED transfer result.

---

## 4. Proposed architecture and pipeline

### 4.1 Inputs

- Process vector p = (P, v, r_b, feed), where feed is the wire feed speed × wire area (or powder rate), plus a process one-hot {laser-wire, laser-powder, LPBF}.
- Material vector m = (ρ, k, Cp, T_s, T_l, L_f), with k(T) and Cp(T) curves used inside the physics loss.
- Derived dimensionless features:
  - ΔH/h_s;
  - Péclet number Pe = v r_b / α;
  - linear energy E_l = P/v;
  - wire-to-travel speed ratio;
  - the Rosenthal/Eagar–Tsai prediction (w_ET, d_ET).

### 4.2 Model (three levels, matching the README's plan)

**L0, physics baseline.** Eagar–Tsai with η fitted per material (already prototyped in the proposal deck).

**L1, data-driven multi-task network.** A shared MLP trunk on the dimensionless features, with three outputs:
- regression head: w/r_b, d/r_b, h/r_b;
- classification head: defect class;
- residual mode: predict a correction to Eagar–Tsai rather than the raw value. This makes it the "physics-guided" level.

**L2, parametric PINN** T̂(ξ, y, z; p, m):
- **Laser frame** ξ = x − vt with the quasi-steady equation ρ C_eff v ∂T/∂ξ + ∇·(k∇T) = 0 (sign set by the scan direction). This removes time and the moving singularity.
- Coordinates scaled by r_b; output T = T₀ + T_ref·Softplus(net), with T_ref = ηP/(2πk r_b).
- Material and process vectors enter through **FiLM** layers. Fourier features on (ξ, y, z).
- **Loss terms:**
  - L_PDE: the heat-equation residual, with apparent C_eff smoothed over a widened solidus–liquidus band that narrows over training (continuation);
  - L_BC: Gaussian flux, convection and radiation on the top surface; T → T₀ far away;
  - L_iso: T̂(ξ*, ±ŵ/2, 0) = T_l and T̂(ξ*, 0, −d̂) = T_l. These differentiable isotherm constraints tie the field to the measured w and d;
  - L_IR: on DaRUS, Kassel and Mississippi State frames only; a surface-temperature data loss with saturation and emissivity masking;
  - L_geo, L_cls: data losses on the measured labels.
- **η_m**: one learnable, sigmoid-bounded absorptivity per material–process (an embedding table). An optional small network gives η(P, v).
- **Height, from mass conservation for wire DED**: bead area A = catchment × A_wire × v_wire / v. With a parabolic cap, A = ⅔·w·h, so h = 1.5A/w. A small learned correction is added. Pure conduction cannot give h, so this is our second physics constraint.
- **Defect head**: an MLP on [ŵ, d̂, ĥ, dilution d/(d+h), ΔH/h_s, E_l, wire/travel ratio]. Labels come from rules (see 4.3), with optional measured labels where they exist.
- **Training:** grad-norm loss weighting; residual-based adaptive collocation near the spot; boundary-condition-first curriculum; Adam → L-BFGS.

### 4.3 Defect classes: needs a team decision

DED datasets rarely carry explicit defect labels, so they must be **derived from geometry rules** (dilution, d/w, d/h, track continuity). The LPBF class set {LOF, sound, keyhole, balling} does not map cleanly onto wire DED:
- keyholing is rare at 1–2 mm spots;
- the wire-specific failures are **dripping, stubbing and humping**.

Proposed class set: **{lack of fusion, sound, over-melt/excess dilution, unstable bead (dripping/stubbing/humping)}**. We would label it the same way on the Akhavan tracks and on our Meltio tracks.

### 4.4 Multiple materials: the design

The candidate approaches, with the evidence for each:

| Option | Verdict |
|---|---|
| Separate model per material | Data per alloy is tens to a few hundred tracks, so it overfits, and it can't predict a new alloy. **Ablation baseline only** |
| **One model conditioned on (m, dimensionless groups) + per-material η_m** | **Default.** Shares physics across alloys; Lee & Jeong show it generalises zero-shot |
| + per-material fine-tune (a small adapter / last layer, with η_m refit on a few tracks) | **Used for Meltio calibration.** Liao: fewer than 1/5 of the epochs; Basak group: 10% of the data |
| Meta-learning (MAML/Reptile) | Stretch goal. Best published few-shot DED result (Al Saadi & Basak 2025) |

### 4.5 Training stages

1. **S0, physics-only.** Pretrain the PINN on the PDE and boundary conditions over the DED parameter box × {316L, IN718, IN625, Ti64, AlMg5}. No labels.
2. **S1 (optional).** Pretrain the geometry/defect heads on LPBF MeltpoolNet with dimensionless inputs and normalized targets.
3. **S2, joint training on Tier 1 + 2 DED.** Geometry and isotherm losses, plus the IR loss where frames exist.
4. **S3, Meltio calibration.** Refit η_316L,wire and the adapter on a small calibration subset of our tracks; test on the rest.

### 4.6 Evaluation

- **Metrics:** R² and MAPE for w, d, h; macro-F1 for defects; RMSE in K on IR frames.
- **Splits:**
  - random 5-fold;
  - **leave-one-material-out**;
  - **process-corner extrapolation** (hold out the high-P/low-v corner);
  - **leave-one-dataset-out**, i.e. across machines.
- **Data-efficiency curve:** error vs number of training tracks for L0 / L1 / L2. This is the headline result promised in the abstract.
- **Final validation:** Meltio tracks never seen in training (only the calibration subset used in S3).

### 4.7 Lab DOE (Meltio M450) so the data matches

- **Material:** SS316L wire (decided). Record the wire diameter and the substrate grade.
- **Overlap with public data:** choose P and v so the linear energy P/v overlaps the Feenstra 316L range (P 0.8–4 kW at 3–32 mm/s) where the Meltio allows it. The model is then tested inside its training envelope as well as outside it.
- **Factors:** P (for example 500–1000 W), v (5–30 mm/s), wire feed speed. Use a Latin-hypercube or face-centred central-composite design of about 20–30 single tracks, plus 3 repeats of the centre point to estimate noise.
- **Measurements per track:** cross-section w, h, d and dilution (etched, measured in Gwyddion/ImageJ); top-surface profile; a defect label from §4.3; photos. Log the wire diameter, standoff, substrate and any pyrometer output.

---

## 5. Proposed repo layout

```
323/
  data/            raw/ (downloaded, untouched; one folder per source)  interim/  processed/
  data/manifest.yaml   sources, DOIs, licences, sha256 of every raw file
  materials/       per-alloy property curves (yaml/csv) + citation
  src/pinn_ded/
    data/          per-source loaders → one unified track table schema; derived defect labels
    physics/       eagar_tsai.py, rosenthal.py, dimensionless.py, heat_residual.py, bc.py
    models/        mlp_multitask.py, pinn.py (FiLM, Fourier features), heads.py
    train/         losses.py, weighting.py (grad-norm), sampling.py (adaptive collocation), stages S0–S3
    eval/          splits.py (leave-one-material-out, corner, dataset), metrics.py, plots.py
  configs/         one yaml per experiment
  notebooks/       EDA only
  app/             Flask API + frontend (last phase)
  RESEARCH.md
```

---

## 6. Open questions for the team

1. Defect class set for wire DED (§4.3).
2. Which alloy(s) we can actually get as Meltio wire.
3. Who sends the three data-request emails (NIST AM-Bench, Colorado School of Mines, Lancaster).
