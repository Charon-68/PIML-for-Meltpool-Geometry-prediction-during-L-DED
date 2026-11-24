# Lab validation: Meltio M450, SS316L wire

The final test of the project. The models are frozen; nothing is tuned on lab test tracks.

## Frozen models

| Name in output | What | Config |
|---|---|---|
| `pinn_*` | Multi-material data-informed PINN (hybrid_mm_v2: Eagar–Tsai backbone + PINN correction, PDE/BC residual loss, isotherm loss on measured w/d, learned laser efficiency η per machine, cosine LR) | `configs/lab.json` → `configs/hybrid_mm_v2.json` |
| `gbm_*` | Gradient-boosted trees on all public data (GBM + aux), the strongest data-only baseline | `configs/lab.json` |

Both are trained on all public laser-powder DED data:
- Akhavan 316L;
- Feenstra 316L, IN625 and Hastelloy X.

Calibration tracks are added to training when there are any.

The Meltio is a single-alloy machine, so the per-alloy η offset of hybrid_mm_v4 is identically zero there and v2 = v4.

## What to record per track (CSV columns)

| Column | Unit | Notes |
|---|---|---|
| `track_id` | – | unique |
| `P_W` | W | total laser power |
| `v_mm_s` | mm/s | travel speed |
| `spot_d_mm` | mm | beam diameter at the substrate. **Required by the physics model**; take it from the Meltio spec for the standoff used |
| `wire_feed_mm_s` | mm/s | wire feed speed |
| `wire_d_mm` | mm | optional; default 1.0 in `configs/lab.json`, so **check against the spool** |
| `width_mm`, `height_mm`, `depth_mm` | mm | from etched cross-sections; leave blank if not measured |
| `calib` | 0/1 | 1 = calibration track (used for fitting); 0 = test track |

Also log, outside the CSV: substrate grade and thickness, standoff, shielding gas, interlayer/preheat, and a defect label (lack of fusion / sound / over-melt / unstable bead).

## DOE recommendation

- **Size:** 20–30 single tracks over P (for example 500–1000 W), v (5–30 mm/s) and wire feed, plus 3 repeats of the centre point (noise floor).
- **Calibration subset:** mark about 3–10 parameter sets as `calib = 1`, spread across the design (corners plus centre), never all at one setting.
  - 3 sets is the minimum. η is then learned for the Meltio, and the liquid-conductivity factor f stays at 1 below 5 sets.
  - 10 sets is preferable.
- **Test tracks:** the rest. Report results on these only.

## Run

```bash
uv run python scripts/predict_lab.py --config configs/lab.json --lab data/lab/meltio_tracks.csv --name lab_k<N>
```

- **Run time:** about 3 minutes on CPU.
- **Outputs:** `runs/<ts>_lab_k<N>/predictions.csv` (both models, every track) and `metrics.csv` (MAE, RMSE, R², MAPE on test tracks with measurements).
- **Zero-shot first:** run once with no calibration tracks (all `calib = 0`) to get the zero-shot result, then once with the calibration subset.
  - **Without calibration tracks,** the Meltio borrows Feenstra's η and assumes 100% wire catchment. Expect a scale bias: on the public cross-machine test, zero-shot width was the weakest output.

## Known limitations to state in the report

- **Wire vs powder:** the training data is powder-fed. Wire feed is converted to an equivalent mass feed (ρ·πd²/4·v_wire), and height comes from mass balance (h = 1.5·A/w) with a fitted catchment.
- **Error is not only heat input:** on the public new-machine test, a single η correction fixed width but over-deepened pools. Part of the error is pool shape, so expect depth and width errors that partly trade off.
- **Optimistic public numbers:** model variants were selected on the public test units, so those numbers are optimistic. The lab tracks are the only unbiased test.

## Zero-shot sensitivity

η is borrowed and nothing is calibrated, so the Meltio prediction is very uncertain. At 800 W, 10 mm/s, 1.6 mm spot and 20 mm/s of 1 mm wire, η = 0.17 → 0.5 moves the predicted width from 0.7 to 2.0 mm and the depth from about 0 to 0.7 mm. Calibration tracks are therefore essential, not optional. The web app's η slider shows this sensitivity.
