# Data

`data/raw/` is gitignored. Every file in it is fingerprinted in `data/manifest.json`, which is committed; run `uv run python scripts/hash_raw.py` after adding raw data. The unified table is built with:

```bash
uv run python scripts/build_tracks.py --config configs/data.json
```

It writes `data/processed/tracks_<version>.csv` plus a `.provenance.json` (input hashes, counts, git commit) and a `.dropped.jsonl`. Columns, units and flags are defined in `src/pinn_ded/data/schema.py`.

## Sources in `data/raw/`

### `akhavan2023/`: SS316L laser-powder DED

- **Machine:** Optomec LENS MTS 500 (1070 nm, ≤500 W).
- **Paper:** Akhavan et al., *Sci. Data* 10:776 (2023), doi:10.1038/s41597-023-02672-4.
- **Data:** doi:10.57760/sciencedb.07121. Only the measurement xlsx (plus the authors' image-processing script) is here; the melt-pool and cross-section images are not downloaded.
- **Size:** 327 printed parts, 1,997 cross-sections, but only **92 unique (P, v, feed) sets**.
  - Median width variation between repeats of one set is about 7.7%, which gives a noise floor for geometry error.
  - Repeat sets span many parts, so **split on `param_group`, not `group_id`**.
- **Conversions:**
  - Pixels → mm: 1 mm = 1202 px (paper, 5X microscope).
  - Feed rpm → g/min: paper Table 4, interpolated linearly. Values below 0.5 rpm are extrapolated and flagged.
  - Speed: the column is in mm/min. This matches the paper's Table 1 and its stated 40–100 J/mm. The paper body says mm/s, which looks like a typo.
- **Unknown:** spot diameter (not in the paper text; Fig. 1 not read). Needed for the physics model, so find it from the Optomec spec or the authors.
- **Measurement quirks, kept as reported and flagged:** 14 negative heights, 16 zero heights, 66 zero depths (candidates for lack of fusion).

### `feenstra2021/`: SS316L, IN625 and Hastelloy X laser-powder DED

- **Machine:** Trumpf TruLaser Cell 7040.
- **Source:** Mendeley doi:10.17632/8nxk8f36j7.4, CC BY 4.0. Paper: *Mater. Des.* 198 (2021).
- **Size:** 297 rows (283 unique sets), with beam diameter 1–5 mm and power 0.4–4 kW. This is the **closest scale match to the Meltio**.
- **Units:** the header says mm, but the values are µm. Areas in µm² confirm this (build area ≈ ⅔·w·h). The loader divides by 1000.
- **Not imported:** columns H1–H12 and "Modelled …" are the authors' ANN internals and outputs, so they would leak predictions into our inputs.
- **17 rows tagged "Excluded"** have no measurements, most likely failed deposits. They are kept with the `source_excluded` flag as a possible "no track" label.
- **Images:** the SEM cross-section images (TIF, 3 folders) are present but not yet used.

### `meltpoolnet/`: multi-alloy compilation, mostly LPBF

- **Paper:** Akbari et al., *Addit. Manuf.* 55 (2022). Source: github.com/BaratiLab/MeltpoolNet, **no licence file**, so cite it and use it for research only.
- **Regression CSV:** 1,796 rows, of which 1,606 LPBF, 82 EBM, 69 "DED-LENS" and 39 EBAM (electron-beam wire).
- **Suspect labels:** some "DED-LENS" Ti64 and IN718 rows run at 100–1000 mm/s with 50–100 µm-deep pools. Those are LPBF-like conditions, so treat the MeltpoolNet DED labels as suspect.
- **Use:** pretraining and ablation only (see RESEARCH.md §2).
- **Classification CSV:** not imported yet. All of it is PBF.

## Not downloaded yet (see RESEARCH.md §1)

- **DaRUS-2242** (laser-wire IR fields, 30 GB). The disk has about 24 GB free, so it needs a selective download.
- **SUPSI IN718**, **CMU 316L spot study**, **Abuabiah laser-wire DoE** (all small).
- **NIST AMB2025-05** (not released yet).
