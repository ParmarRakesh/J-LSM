# Revision 2 analyses (release 1.2.0)

Scripts and outputs for the analyses added in response to the second round of review (Supplementary Sections S6 to S10
of the paper). Every script uses `src/jlsm.py` unchanged and the settings of notebook 06; every model is fitted on benign
training traffic only and locked before the test traffic. The scripts read the caches that the notebooks write under the
base folder (`J1939_COLAB_DIR`, default `/content/drive/MyDrive/Colab Notebooks`; see `paths.py`) and write their
results to `<part>/out/`. The outputs in this release are those reported in the paper.

| Folder / script | What it does | Paper |
|---|---|---|
| `csu/csu_extract.ipynb` | (summary of every extracted log: `out/csu_logs_summary.json`) Downloads the public Colorado State University heavy vehicle CAN logs (https://www.engr.colostate.edu/~jdaily/J1939/candata.html) and keeps the Request, TP.CM and TP.DT frames of each log (writes `J1939 revision/csu/` under the base folder) | Section 6.3, S6 |
| `csu/csu_eval.py` | The frozen protocol for a new vehicle: joining of recordings, first third learned, 36 inserted attacks (code and seed of notebook 06), scoring | S6 |
| `csu/run_kw.py` | Kenworth T270: J-LSM, zero budget, hand-written checker, Isolation Forest (`out/kw/`) | Table S10(a) |
| `csu/sens_kw.py`, `csu/forced.py`, `csu/forced2.py` | Sensitivity runs after the first result: training share, budget, blocks, later start, forced allowlist (`out/kw_sensitivity.csv`, `out/kw_forced_*.csv`) | Table S10(b) |
| `csu/diag_kw.py`, `csu/diag2.py` | Diagnosis: when the connection-mode traffic and the overlapping BAM transfers occur, and which states fail the rotation | S6 |
| `paired/part_g.py` | Simulator results by attack file and family with file-bootstrap intervals and sign-flip tests; truck episodes merged into distinct events, isolated episodes, exact McNemar tests (`out/G*`) | Section 6.1, 6.2, S7, Tables S11, S12 |
| `abl/ablation.py`, `abl/run_sim.py`, `abl/run_truck.py`, `abl/run_kw_abl.py` | Components of J-LSM and the calibrated hand-written rule set under the five simulator folds, the Turku protocol and the Kenworth protocol (`out/H*`) | Section 6.4, S8, Table S14 |
| `abl/timing.py`, `abl/run_timing.py` | Timing detectors Gmiden16/Song16 and Moore17 from Pollicino et al. (ACM TCPS 2024) on the same protocols (`out/I*`) | Section 6.1, S9, Table S15 |
| `abl/run_r25.py`, `abl/run_r25_sim.py` | Calibration choices, training length, nine contiguous test periods, transfer between the trucks (`out/J*`) | Section 6.5, S10, Table S16 |

Inputs (caches written by the notebooks): `SAE J1939 attack dataset/_learned/states/` (notebook 03),
`SAE J1939 attack dataset/_baselines/raw/` (notebook 07), `Turku truck dataset/_lsm/truck_frames_600*.parquet`
(notebook 05) and `J1939 revision/csu/` (`csu/csu_extract.ipynb`). Run order: `paired/part_g.py` first (the truck event
table it writes is used by `abl/run_truck.py` and `abl/run_r25.py`), then any other script. Each runs in seconds to a
minute on a CPU.

Criteria: the protocol of the second truck was fixed before its first result (see `csu/csu_eval.py`); it had no pass
line. All runs in `csu/sens_kw.py`, `csu/forced*.py` and the calibration and training-length runs are sensitivity
analyses, not results of the method.
