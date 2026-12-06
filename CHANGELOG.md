# Changelog

## 1.1.0 (December 2026): revision for IJIES

- Added `notebooks/08_revision_analyses.ipynb`. It re-runs notebooks 06 and 07 from their caches and adds:
  - part A: the combined detector's alarms in the calibration rotations, and the truck allowance computed from the recorded 14.9 h;
  - part B: alarm counting with one true alarm per episode;
  - part C: the delay of the autoencoder's score;
  - part D: the feature-selection test and stability over the 11 held-out scenarios;
  - part E: machine-readable records.
- Added `results/08_revision/` with every table of the supplementary material and `records/` (folds, file lists, attack plan, fitted models and configurations, per-file and per-episode results).
- Added `src/jlsm.py`, J-LSM as an importable module (code unchanged from notebook 06).
- Added `CITATION.cff` and `.zenodo.json`; the README now separates the primary datasets from the dataset used only for the diagnostic.
- No change to the code or the results of notebooks 01 to 07.

## 1.0.0 (November 2026)

- Notebooks 01 to 07, the results of notebook 07, and the figure sources, as submitted with the original manuscript.
