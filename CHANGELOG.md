# Changelog

## 1.3.1 (December 2026): complete upload

- Release 1.3.0 (and 1.2.0) on GitHub lacked files that a web upload had not transferred: `paper/J-LSM_IJIES_supplementary.pdf`, `revision2/paths.py`, `revision2/README.md`, `revision2/paired/` (script and outputs), `revision2/csu/run_kw.py`, `revision2/csu/sens_kw.py`, three folders of `revision2/csu/out/sens/`, and `.gitignore` and `.zenodo.json`. Release 1.3.1 contains them; its file list was checked against the package.
- `revision3/alarm_accounting.py` now writes its outputs to `revision3/out/` (in 1.3.0 a variable imported from `revision2/paths.py` sent them to `revision2/out/`). The numbers are unchanged.
- The supplement's source notes now name release 1.3.1.

## 1.3.0 (December 2026): third review round

- Added `paper/J-LSM_IJIES_supplementary.pdf`, the Supplementary Material of the revised manuscript.
- Added `revision3/alarm_accounting.py` and its outputs: true alarms per episode on the simulator (the extra true alarms are Aborts of the attacked node 1.25 to 1.44 s after a forged RTS or CTS) and alarm-level accounting on the truck (31 alarms of J-LSM: 27 true, one per distinct event, 3 of them over several episodes, 4 false).
- Added `revision3/reconciliation/`: the recorded outputs from which the feature-selection values of the submitted manuscript (p = 0.50, stability 0.36) were taken, with a table of submitted and revised values and their sources.
- No change to the code or results of notebooks 01 to 08 or of `revision2/`.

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
