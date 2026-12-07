# Changelog

## 1.2.0 (December 2026): second review round

- Added `revision2/` (scripts and outputs) for the analyses of the second review round:
  - `csu/`: download and extraction of the Colorado State University heavy vehicle CAN logs, and the frozen evaluation of J-LSM on a second truck (2014 Kenworth T270), with diagnosis and sensitivity runs;
  - `paired/`: simulator results by attack file and family with bootstrap intervals and sign-flip tests; truck episodes merged into distinct events; exact McNemar tests;
  - `abl/`: component ablation and a calibrated hand-written rule set under the main protocols; the timing detectors Gmiden16/Song16 and Moore17; sensitivity to calibration choices and training length; contiguous test periods; transfer between the trucks.
- The scripts use `src/jlsm.py` and the settings of notebook 06 unchanged. No change to the code or results of notebooks 01 to 08.
- Fig. 3 of the submitted manuscript is Supplementary Fig. S1 of the revised one (same figure, same script).

## 1.1.0 (December 2026): revision for IJIES

- Added `notebooks/08_revision_analyses.ipynb`. It re-runs notebooks 06 and 07 from their caches and adds:
  - part A: the combined detector's alarms in the calibration rotations, and the truck allowance computed from the recorded 14.9 h;
  - part B: alarm counting with one true alarm per episode;
  - part C: the delay of the autoencoder's score;
  - part D: the feature-selection test and stability over the 11 held-out scenarios;
  - part E: machine-readable records;
  - part F: processing cost and size of the parser state.
- Added `results/08_revision/` with every table of the supplementary material and `records/` (folds, file lists, attack plan, fitted models and configurations, per-file and per-episode results).
- Added `src/jlsm.py`, J-LSM as an importable module (code unchanged from notebook 06).
- Added `CITATION.cff` and `.zenodo.json`; the README now separates the primary datasets from the dataset used only for the diagnostic.
- Fig. 2 (figures/diagrams/overview.tex): the parser is labelled with its fixed J1939-21 rules, and detection is labelled as per frame on arrival.
- No change to the code or the results of notebooks 01 to 07.

## 1.0.0 (November 2026)

- Notebooks 01 to 07, the results of notebook 07, and the figure sources, as submitted with the original manuscript.
