# Physics-Informed Machine Learning for Melt Pool Geometry & Defect Prediction in L-DED

> **ME 323 — Group 2**
>
> **Project:** PIML for Melt Pool Geometry Prediction during Laser Directed Energy Deposition (L-DED)

## 1. Project Overview

Laser Directed Energy Deposition (L-DED) is a highly nonlinear additive-manufacturing process in which localized thermal behavior strongly influences melt-pool geometry, defect formation, microstructure, and final part integrity.

The goal of this project is to develop an ML-based surrogate model that predicts melt-pool behavior and manufacturing defects from L-DED process parameters, and to progressively incorporate physical knowledge into the learning process.

The project is organized around three levels of modeling:

1. **Data-driven baseline:** a multi-task neural network that predicts melt-pool width, defect type, and defect severity.
2. **Physics-guided ML:** physically meaningful constraints/features are introduced where they can be supported by the available dataset.
3. **Physics-informed neural network (PINN/PIML):** a rigorous heat-equation-based physics loss is introduced only when the required thermal-field and material/boundary-condition information is available.

The original project proposal targets a dual-objective model for melt-pool geometry and defect classification, with physics embedded through the governing transient heat-conduction equation and surface boundary condition.

---

## 2. Project Objectives

### Primary objectives

- Predict melt-pool geometry from L-DED process parameters.
- Classify the manufacturing defect type.
- Predict defect severity.
- Compare a conventional data-driven neural network against physics-guided / physics-informed approaches.
- Investigate whether physical constraints improve generalization and data efficiency.
- Expose the final trained predictor through an inference API and lightweight web application.

### Scientific objective

The central hypothesis is that incorporating valid physical knowledge into the learning objective can reduce reliance on purely empirical patterns and improve generalization, especially when labeled experimental data are limited.

### Engineering objective

Provide a fast surrogate model that can evaluate candidate process settings without requiring a new physical print for every parameter combination.

--

## Web app

A local website for the frozen model: sliders for the process parameters; predicted bead width, height and depth (physics-informed PINN, with the GBM baseline alongside); the PINN temperature field as a cross-section and a top view; a warning when inputs fall outside the training data; and CSV batch prediction.

```bash
uv run python app/server.py            # http://127.0.0.1:5050, loads the latest runs/*_model_bundle/bundle
```

The bundle is built once (about 3 minutes on CPU) from the frozen config:

```bash
uv run python scripts/export_model.py --config configs/lab.json --name model_bundle
```

- **Meltio (uncalibrated):** η is unknown, so the page has a what-if η slider (default 0.3, the training prior mean). Predictions are very sensitive to it. After the lab calibration tracks are measured, use `scripts/predict_lab.py`, which learns η from them; see `docs/LAB_PROTOCOL.md`.
- **API:** `POST /api/predict` (JSON) and `POST /api/batch` (CSV).
