<p align="center">
  <img src="docs/assets/hero.svg" width="100%" alt="Animated laser directed energy deposition banner"/>
</p>

<p align="center">
  <b>Predict the width, height and depth of a laser-deposited track before you print it.</b><br/>
  A physics-informed neural network that obeys the heat equation, learns from real melt pools,<br/>
  and recalibrates to a new machine from a handful of tracks.
</p>

<p align="center">
  <a href="https://meltpool-geometry-prediction-using-piml.streamlit.app/">
    <img src="https://img.shields.io/badge/%E2%96%B6%20%20Try%20the%20live%20app-meltpool--geometry--prediction--using--piml.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Try the live app"/>
  </a>
</p>

> [!TIP]
> **Live app: [meltpool-geometry-prediction-using-piml.streamlit.app](https://meltpool-geometry-prediction-using-piml.streamlit.app/)**
> Set power, speed, spot and feed, and get bead width, height and depth from the PINN, plus its live temperature field. The app is private, so ask the team for an invite.

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12"/>
  <img src="https://img.shields.io/badge/PyTorch-PINN-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/physics-Eagar%E2%80%93Tsai%20%2B%20heat%20equation-f08a2c" alt="Physics"/>
  <img src="https://img.shields.io/badge/data-2%2C294%20L--DED%20tracks-7a1f3d" alt="Data"/>
  <img src="https://img.shields.io/badge/app-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/env-uv%20locked-6e56cf" alt="uv"/>
  <img src="https://img.shields.io/badge/ME%20323-Group%202-0b0d17" alt="ME 323 Group 2"/>
</p>

<p align="center">
  <a href="#-results">Results</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-the-physics">Physics</a> ·
  <a href="#-quickstart">Quickstart</a> ·
  <a href="#-live-app">Live app</a> ·
  <a href="#-lab-validation-meltio-m450">Lab validation</a> ·
  <a href="#-repository-map">Repo map</a>
</p>

---

## ⚡ At a glance

| | In one line |
|:--|:--|
| **🎯 Problem** | Melt-pool geometry decides whether an L-DED part is sound (lack of fusion, dilution, porosity), but finding a process window costs dozens of printed, sectioned and measured tracks per machine, alloy and spool. |
| **💡 Idea** | Put the physics into the loss: a neural network that must satisfy the heat equation *and* pass its melting-point surface through the measured pool edge. |
| **📦 Data** | 2,294 measured tracks · 375 process settings · SS316L, IN625, Hastelloy X · two industrial machines (Optomec LENS, Trumpf TruLaser) |
| **🏆 Headline** | With 10–20 experiments, physics-informed models **roughly halve depth error** compared with data-only models. On a **new machine** with 3 calibration tracks, depth error falls from **0.23 → 0.15 mm**. |
| **🧪 Final test** | Our own SS316L single tracks on a **Meltio M450** (laser-wire). The model never sees them during development. |
| **🌐 Deployed** | Private Streamlit app: sliders in, bead geometry and a live PINN temperature field out. |

---

## 🔥 See the model think

<p align="center">
  <img src="docs/assets/laser_scan.gif" width="92%" alt="PINN temperature field as the laser scans a track"/>
</p>
<p align="center"><sub>The PINN's temperature field in the lab frame as the laser scans an SS316L plate (3 kW, 10 mm/s, 2.5 mm spot). The cyan outline is every point that has melted: the fused track.</sub></p>

<p align="center">
  <img src="docs/assets/meltpool_3d.png" width="92%" alt="3D PINN temperature landscape"/>
</p>
<p align="center"><sub>Surface temperature as a 3D landscape. Where the landscape rises above the liquidus plane the metal is molten; the white ring is the predicted melt-pool edge.</sub></p>

Both figures are rendered straight from the frozen network by [`scripts/make_readme_assets.py`](scripts/make_readme_assets.py). Nothing is hand-drawn.

---

## 📊 Results

> Every number below comes from process settings the model **never saw** in training, split by setting (not by track) so repeated prints can't leak. Error = mean absolute error (MAE) in mm on SS316L.

### 1 · Few experiments: physics wins

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/learning_curve_dark.png">
  <img src="docs/assets/learning_curve_light.png" width="88%" alt="Learning curve: depth error vs number of training settings">
</picture>

| Training settings | Best model | Depth MAE | Data-only trees |
|:--:|:--|:--:|:--:|
| 3–5 | Eagar–Tsai (2 fitted numbers) | **0.13** | 0.18–0.22 |
| 10–40 | PINN + small correction | **0.07–0.08** | 0.10–0.16 |
| all (~73) | Gradient-boosted trees | **0.06** | (this is it) |

The trees need **40+ settings** to match what the PINN-based model reaches with **10**. A typical lab campaign (20–30 tracks) sits right in the physics zone.

### 2 · New machine: calibrate from 3 tracks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/new_machine_dark.png">
  <img src="docs/assets/new_machine_light.png" width="88%" alt="New-machine errors by model">
</picture>

We trained on a 500 W Optomec and predicted SS316L tracks on a **4 kW Trumpf**: ten times the power and up to five times the spot size.

- **Zero shot:** the multi-material PINN learns the Trumpf's laser absorption from its IN625 and Hastelloy X tracks alone. Depth error drops **0.69 → 0.15 mm** with **no SS316L calibration at all**.
- **3 tracks:** the lowest depth error of any physics-based model (0.15 mm) and height 0.26 mm.
- **Honest caveat:** trees that also see the new machine's other alloys stay best overall, and width remains our weakest output (about 25% under-predicted). Details in [`RESULTS.md`](RESULTS.md).

### 3 · All data, one machine: trees ≈ noise floor

| Model | Width | Depth | Height |
|:--|:--:|:--:|:--:|
| Noise floor (repeat-to-repeat spread) | 0.077 | 0.041 | 0.066 |
| Eagar–Tsai, physics only | 0.190 | 0.129 | 0.273 |
| Gradient-boosted trees, all alloys | **0.109** | **0.061** | **0.102** |

With plenty of same-machine data there's little left for physics to add. We report that rather than hide it: **physics is a win when data is scarce or the machine is new.**

---

## 🧠 How it works

```mermaid
flowchart LR
    A["⚙️ Process inputs<br/>power · speed · spot<br/>feed · alloy"] --> B["📐 Physics numbers<br/>Péclet Pe · power Q<br/>η learned per machine"]
    B --> C["🔥 PINN temperature<br/>Eagar–Tsai field ×<br/>learned correction"]
    C --> D["🫧 Melt pool<br/>T ≥ T_liquidus<br/>→ width · depth"]
    D --> E["📏 Bead height<br/>mass balance"]
    P["🧮 Physics loss<br/>heat equation + BCs<br/>at random points"] -. trains .-> C
    M["🔬 Data loss<br/>pool edge must hit<br/>measured width & depth"] -. trains .-> C
    D -. compared with .-> M
    style C fill:#f08a2c22,stroke:#f08a2c,stroke-width:2px
```

**Three levels of model, one fair comparison:**

| Level | Model | Knows | Learns from data |
|:--|:--|:--|:--|
| **L0** physics | Eagar–Tsai moving Gaussian heat source (+ small correction) | conduction from a moving laser | η, catchment, beam size |
| **L1** data | Gradient-boosted decision trees | nothing about physics | everything |
| **L2** PIML | **Our PINN** | heat equation, T-dependent k(T) and c<sub>p</sub>(T), latent heat, convection and radiation losses | a bounded correction to physics + η per machine |

**Training in two stages:**
1. **Physics only.** The network learns the 3D temperature field for *any* (Pe, Q, alloy) by minimising heat-equation and boundary-condition residuals at tens of thousands of collocation points. It sees zero measurements.
2. **Data informed.** The network is fine-tuned so its liquidus isotherm passes through each measured pool edge, while the physics residual stays in the loss so data can't bend the field into nonsense.

**Robustness tricks, each motivated by a failure we actually hit:**
- **Anchor:** keeps the correction near pure physics where there's no data.
- **Melting rule:** settings that printed a track must melt the metal.
- **η prior:** absorption stays near typical values (around 0.3) unless the data insists otherwise.
- **Cosine learning-rate decay:** removed late-training spikes.

---

## 📐 The physics

In the frame moving with the laser the temperature field is steady. Our PINN solves

$$
\nabla \cdot \big(k(T)\,\nabla T\big) \;=\; \rho c_p^{\mathrm{app}}(T)\; \mathbf{v}\cdot\nabla T
$$

with a Gaussian laser flux, plus convection and radiation losses, on the top surface. The **apparent heat capacity** $c_p^{\mathrm{app}}$ absorbs latent heat over the melting range. Two dimensionless groups collapse machines and alloys onto one map:

$$
\mathrm{Pe} = \frac{v\,\sigma}{\alpha_0}, \qquad
Q = \frac{\eta P}{k_0\,\sigma\,(T_\mathrm{liq}-T_0)}, \qquad
\text{melt pool} = \{\, T^* \ge 1/Q \,\}
$$

The network predicts a bounded multiplicative correction to the analytical **Eagar–Tsai** solution $G$:

$$
T^*(\mathbf{x}) \;=\; G_{\mathrm{ET}}(\mathbf{x};\,\mathrm{Pe})\;\cdot\;\exp\!\big(b_{\max}\tanh \mathrm{NN}(\mathbf{x},\,\mathrm{Pe},\,Q,\,f,\,\text{alloy})\big)
$$

So it can never stray more than a factor of $e^{2}$ from known physics, and it collapses back to Eagar–Tsai where nothing better is known.

<details>
<summary><b>Material models</b> (click)</summary>

| Alloy | Solidus / liquidus (K) | Latent heat (kJ/kg) | Property source |
|:--|:--:|:--:|:--|
| SS316L | 1658 / 1723 | 260 | Mills (2002), NPL fits |
| IN625 | 1563 / 1623 | 290 | Special Metals datasheet |
| Hastelloy X | 1533 / 1628 | 276 | Haynes datasheet |

k(T), c<sub>p</sub>(T) and ρ(T) are least-squares fits to datasheet tables (`materials/*.json`, generated by `scripts/fit_material_props.py`). Each alloy enters the multi-material network as a five-number descriptor (latent-heat ratio, liquid and solid conductivity ratios, heat-capacity ratio, melting range).
</details>

---

## 🌐 Live app

**[meltpool-geometry-prediction-using-piml.streamlit.app](https://meltpool-geometry-prediction-using-piml.streamlit.app/)** (private; ask the team for an invite).

- **Inputs:** machine, alloy, power, speed, spot, and wire or powder feed.
- **Instant output:** bead width, height and depth from the PINN, with a GBM baseline for comparison.
- **Live physics:** the PINN cross-section (fusion boundary) and the top-surface temperature map.
- **Guard rails:** a warning when inputs leave the training envelope, and an η "what-if" slider for the uncalibrated Meltio.
- **Batch:** upload a CSV of settings and download the predictions.

The app code lives on the [`web`](../../tree/web) branch (`streamlit_app.py`, plus a local Flask version), together with deployment notes in `DEPLOY.md`.

---

## 🧪 Lab validation: Meltio M450

The final, unbiased test: **SS316L single tracks on our lab's Meltio M450**, which is **laser-wire** where the training data is laser-powder.

| Step | What we do |
|:--|:--|
| 1 · Design | 20–30 tracks over P ≈ 500–1000 W, v = 5–30 mm/s and wire feed, plus 3 centre-point repeats to measure the noise floor |
| 2 · Calibrate | 3–10 settings spread across the design learn the Meltio's absorption η (the key unknown on a new machine) |
| 3 · Predict blind | Every other track is predicted before its cross-section is measured |
| 4 · Score | Width, height and depth from etched cross-sections → MAE, R², MAPE |

```bash
uv run python scripts/predict_lab.py --config configs/lab.json --lab data/lab/meltio_tracks.csv --name lab_k3
```

Wire feed is converted to an equivalent mass feed (ρ · πd²/4 · v<sub>wire</sub>). Full protocol, CSV format and known limitations: [`docs/LAB_PROTOCOL.md`](docs/LAB_PROTOCOL.md).

---

## 🚀 Quickstart

```bash
git clone <this repo> && cd PIML-for-Meltpool-Geometry-prediction-during-L-DED
uv sync                                  # exact, locked environment (Python 3.12, CPU PyTorch)
uv run pytest -q                         # physics solver, PINN residuals, geometry extraction
```

<details>
<summary><b>Rebuild everything from raw data</b></summary>

```bash
uv run python scripts/hash_raw.py                                   # fingerprint data/raw (see data/README.md for sources)
uv run python scripts/build_tracks.py --config configs/data.json    # unified track table + dropped-row log
uv run python scripts/run_baselines.py --config configs/baselines.json --name baselines
uv run python scripts/run_data_efficiency.py --config configs/data_efficiency_pinn.json --name data_eff
uv run python scripts/train_pinn.py --config configs/pinn_mm_v1.json --name pinn_mm        # stage 1: physics only
uv run python scripts/run_hybrid_eval.py --config configs/hybrid_mm_v2.json --name hybrid  # stage 2: data informed
uv run python scripts/compare_matched.py --runs runs/<hybrid> runs/<data_eff>              # matched-unit tables
uv run python scripts/export_model.py --config configs/lab.json --name model_bundle       # frozen model for the app
uv run python scripts/make_readme_assets.py                                                 # the figures above
```
Every run writes its own `runs/<timestamp>_<name>/` with the git commit, resolved config, dataset hashes, logs and results, and long jobs resume where they stopped.
</details>

---

## 🗺️ Repository map

```text
├── src/pinn_ded/
│   ├── data/          loaders + unified schema (unit fixes, leakage-safe grouping)
│   ├── physics/       Eagar–Tsai moving heat source (log-time quadrature)
│   ├── pinn/          thermal PINN, multi-material physics, isotherm geometry, hybrid fine-tuning
│   ├── baselines.py   L0 physics and L1 data models
│   ├── serve.py       inference: geometry + temperature field for the app
│   └── runlog.py      run directories, provenance, resumable logging
├── scripts/           one entry point per experiment (see Quickstart)
├── configs/           every experiment as a JSON config (incl. failed/superseded versions)
├── materials/         temperature-dependent property fits per alloy
├── data/              processed track tables + provenance (raw data stays local)
├── docs/              PINN design notes, lab protocol, README assets
├── tests/             unit tests
├── RESEARCH.md        literature + dataset survey that shaped the design
└── RESULTS.md         every run, its numbers and its caveats
```

---

## 🔬 Engineering practice

<table>
<tr>
<td width="50%" valign="top">

**Reproducible by construction**
- Every experiment runs from committed code; the commit hash is stored with each run.
- Locked environment (`uv.lock`), no ad-hoc installs.
- SHA-256 fingerprint of every input file; every dropped row logged with its reason.

</td>
<td width="50%" valign="top">

**Honest evaluation**
- Splits by *process setting*: 1,997 Akhavan tracks are only 92 settings.
- All models scored on identical splits with replayed random draws.
- Failed versions stay in `RESULTS.md`; model-selection bias is stated next to the numbers.

</td>
</tr>
</table>

---

## 📚 Data & references

- **Akhavan et al. (2023)**, *Scientific Data* 10:776: SS316L L-DED, 1,997 cross-sections. [doi:10.1038/s41597-023-02672-4](https://doi.org/10.1038/s41597-023-02672-4)
- **Feenstra et al. (2021)**, *Materials & Design* 198: SS316L / IN625 / Hastelloy X at kW scale. Data [doi:10.17632/8nxk8f36j7.4](https://doi.org/10.17632/8nxk8f36j7.4) (CC BY 4.0)
- **Akbari et al. (2022)**, MeltpoolNet, *Additive Manufacturing* 55 (surveyed; powder-bed, not used for training)
- **Eagar & Tsai (1983)**, *Welding Journal* 62(12): temperature fields of travelling distributed heat sources
- **Raissi, Perdikaris & Karniadakis (2019)**, *J. Comput. Phys.* 378: physics-informed neural networks

Raw datasets are not redistributed here; see [`data/README.md`](data/README.md) for sources, licences and the unit corrections we applied.

---

<p align="center">
  <sub>ME 323 · Group 2 · Physics-Informed Machine Learning for Melt-Pool Geometry in Laser Directed Energy Deposition</sub>
</p>
