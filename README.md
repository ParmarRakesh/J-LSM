# J-LSM: a learned session model for SAE J1939 intrusion detection

Code, records and results for the paper:

> R. Parmar and N. Bhatt, "Learning the Protocol, Not the Attacks: Session-Level Intrusion Detection for SAE J1939 Heavy-Duty Vehicle Networks", International Journal of Intelligent Engineering and Systems, under review, 2026.

Version 1.3.1 (December 2026) accompanies the revised manuscript. The Supplementary Material of the paper is `paper/J-LSM_IJIES_supplementary.pdf`. Cite the archived release on Zenodo (see `CITATION.cff`). `CHANGELOG.md` lists what changed since version 1.0.0.

J-LSM is an intrusion detector for the SAE J1939 transport protocol (Request, TP.CM and TP.DT frames). It learns only from benign traffic of the vehicle it protects:

1. A session parser describes every transport frame in its session context. The parser applies fixed session rules from J1939-21 and has no fitted parameters.
2. The model learns two things from benign traffic: which descriptions occur (a state allowlist), and the ranges of eight rate and gap quantities (eight envelopes).
3. A label-free calibration over rotated blocks of benign traffic chooses the level of detail and the envelope slacks under a false-alarm budget of 0.2 alarms per hour per condition.

The full specification is in Section S2 of the paper's supplementary material.

The repository also contains every baseline in the paper:
- a re-implementation of the J1939DB-IDS dual-branch autoencoder;
- an LSTM in the style of DeepLog;
- both deep models with J-LSM's session features added;
- identifier k-sequences;
- CANDID-style interval bounds;
- an Isolation Forest;
- a hand-written J1939-21 checker;
- supervised LightGBM models with filter, wrapper and metaheuristic feature selection.

## Repository layout

```
src/
  jlsm.py                  J-LSM as an importable module: parser, allowlist, envelopes, calibration, alarm grouping
                           (copied unchanged from the definition cell of notebook 06)
notebooks/
  01_sae_dataset_inspection.ipynb                       unpack and describe the SAE J1939 Attack Dataset
  02_supervised_classifiers_and_feature_selection.ipynb supervised LightGBM, leave-one-scenario-out; feature selection
  03_jlsm_v1_feasibility.ipynb                          session parser (writes the parsed-state cache), J-LSM v1, components, training-traffic curve
  04_jlsm_v2_rotation_calibration.ipynb                 J-LSM v2: rotating-block calibration, 5-part rotation of the benign file
  05_truck_false_alarms_and_transfer.ipynb              Turku truck: false alarms, training traffic needed, transfer between simulator and truck
  06_jlsm_v3_budget_and_truck_attacks.ipynb             J-LSM v3 (false-alarm budget): 900 unseen truck files, 36 inserted attacks
  07_strong_baselines.ipynb                             J-LSM against all benign-only baselines on the simulator and the truck
  08_revision_analyses.ipynb                            analyses added for the revision; re-runs 06 and 07 from their caches
paper/                     J-LSM_IJIES_supplementary.pdf, the Supplementary Material of the revised paper
revision3/                 alarm-level accounting and the reconciliation of the feature-selection values (third review round);
                           see revision3/README.md
revision2/                 analyses added for the second review round (second truck, paired results, ablation,
                           timing detectors, calibration and training-length sensitivity); see revision2/README.md
results/
  07_strong_baselines/     result tables written by notebook 07 (Tables 1 and 2, Fig. 3)
  08_revision/             result tables written by notebook 08 (revision, supplementary tables)
    records/               fold and file assignments, attack plan, fitted models and configurations, per-file and per-episode results
figures/
  make_fig3_curves.py      draws Supplementary Fig. S1 (Fig. 3 of the submitted manuscript) from figures/data/*.csv
  data/                    curve tables written by notebook 07
  diagrams/                TikZ sources of Figs. 1 and 2
```

## Using J-LSM on your own traffic

```python
import sys; sys.path.insert(0, 'src')
import jlsm
# T: pandas DataFrame of transport frames in time order, columns t (s), pf, ps, sa, b0..b7 (255 when missing)
model = jlsm.LSM(budget_per_hour=0.2).fit(jlsm.parse_states(T_train))
print(model.summary())                      # level of detail, number of states, slack of each envelope
flags = model.flag(jlsm.parse_states(T_test))
alarms = jlsm.alarms(T_test.t.to_numpy()[flags])   # flagged frames less than 1 s apart form one alarm
```

## Where each result of the paper comes from

| Paper result | Source |
|---|---|
| Table 1 and Supplementary Fig. S1(a): the simulator, deployable and matched thresholds | notebook 07; `results/07_strong_baselines/6_simulator_*.csv` |
| Table 2 and Supplementary Fig. S1(b): the Turku truck with 36 inserted attacks | notebook 07; `results/07_strong_baselines/7_truck_*.csv` |
| Truck results with a zero budget; the hand-written checker's 287 false alarms | notebook 06 |
| Combined-detector alarms in the calibration rotations; truck allowance of 2 versus 3 (Sections 6.1 and 6.3) | notebook 08, part A; `results/08_revision/A*.csv` |
| Table S1: per-fold results and precision with one true alarm per episode | notebook 08, part B; `results/08_revision/B*.csv` |
| Tables S5 and S6: matched operating points and curve points | `results/07_strong_baselines/*matched*.csv`, `*curve*.csv` |
| Table S7: delay of the autoencoder's score | notebook 08, part C; `results/08_revision/C_autoencoder_score_delay.csv` |
| Table S8 and Section 6.4: feature selectors against random search; stability | notebooks 02 and 08 (part D); `results/08_revision/D*.csv` |
| Table S9 and Section 4.2: processing cost and size of the parser state | notebook 08, part F; `results/08_revision/F_*.csv` |
| Components of J-LSM (allowlist only, envelopes only); 7 minutes of simulator training traffic | notebook 03 |
| Truck training traffic needed (10, 30, 60, 180 minutes); simulator model on the truck; truck model on the simulator | notebook 05 |
| Section 6.3 and Table S10: the second truck (Kenworth T270) | `revision2/csu/` |
| Tables S11 to S13: paired results, distinct truck events, criteria | `revision2/paired/`; criteria from notebooks 03, 04, 06, 07 |
| Section 6.4 and Table S14: components and the calibrated rule set | `revision2/abl/` (`run_sim.py`, `run_truck.py`, `run_kw_abl.py`) |
| Table S15: timing detectors of Pollicino et al. | `revision2/abl/run_timing.py` |
| Section 6.5 and Table S16: calibration choices, training length, contiguous periods, transfer | `revision2/abl/run_r25.py`, `run_r25_sim.py` |
| Section 5.3, Supplementary S1 and Table S12b: alarm-level accounting (several true alarms per episode; alarms over several truck episodes) | `revision3/alarm_accounting.py` |
| Supplementary Table S8b: values of the submitted manuscript and their sources | `revision3/reconciliation/` |

The macro-F1 of 0.9984 of the rule "flag every Request or TP.CM frame" on the J1939DB-IDS truck files (Section 5.1) is a diagnostic from an earlier feature-selection study. Its code is not part of this repository.

## Records for reproduction (`results/08_revision/records/`)

| File | Content |
|---|---|
| `simulator_folds.csv` | The five contiguous parts of the benign simulator file: frame range and time range |
| `truck_files_training.csv`, `truck_files_test.csv` | The 600 training and 900 test files of the truck, in the order used, with duration and frame counts |
| `truck_insertion_plan.csv` | Type, time and number of frames of the 36 inserted attacks |
| `jlsm_fitted_models.json` | The fitted J-LSM of every simulator fold and of the truck: allowance, level, states, slacks, envelope extremes, rotation alarms |
| `baselines_simulator_fold*.json`, `baselines_truck.json` | Fitted settings and thresholds of every baseline, as stored with the scores by notebook 07 |
| `configuration_notebook06.json`, `configuration_notebook07.json` | All settings and seeds |
| `simulator_results_per_file.csv` | Per fold, detector, threshold setting and file: episodes, episodes caught, alarms, true alarms, false alarms |
| `truck_results_per_episode.csv` | Per detector and inserted episode: type, time and whether it was caught |

## Recorded outputs

Notebooks 01 to 06 and 08 are the executed copies, with the outputs of the runs reported in the paper. Notebook 08 re-executes notebooks 06 and 07 from their caches, so its output also records a complete run of notebook 07. The results of notebook 07 are also in `results/07_strong_baselines/`, exactly as the notebook wrote them.

## Data

The evaluation uses three public datasets:

| Dataset | Use | Source |
|---|---|---|
| SAE J1939 Attack Dataset (simulator testbed): H. Lee, H. Lee, S. Jun and H. K. Kim, 2025 | Primary evaluation (simulator) | IEEE DataPort, doi: 10.21227/jj6f-dh66 |
| CAN bus dataset collected from a heavy-duty truck (Renault T520): University of Turku, 2021 | Primary evaluation (truck) | Fairdata, doi: 10.23729/3160254e-85e9-4268-a636-5b3e54091706 |
| Heavy Vehicle CAN Data (2014 Kenworth T270 cross-country log): J. Daily, Colorado State University | Second truck (Section 6.3); downloaded by `revision2/csu/csu_extract.ipynb` | https://www.engr.colostate.edu/~jdaily/J1939/candata.html |
| J1939DB-IDS Dataset (SAE J1939-Decoded Commercial Vehicle Signals for Intrusion Detection): H. Lee and H. K. Kim, 2025 | Only the diagnostic in Section 5.1; not used to evaluate J-LSM | IEEE DataPort, doi: 10.21227/sd9k-ct72 |

The notebooks expect this layout under one base folder:

```
<base>/
  SAE J1939 datasets.zip        the SAE J1939 Attack Dataset archive as downloaded (notebook 01 unpacks it)
  SAE J1939 attack dataset/     created by notebook 01; caches and results go into its _learned, _experiment and _baselines subfolders
  Turku truck dataset/          the truck recordings (CSV files, or the downloaded .zip/.tar archives)
```

On Google Colab the base folder is `/content/drive/MyDrive/Colab Notebooks`, and the notebooks mount Google Drive themselves. To run anywhere else, set an environment variable before starting Jupyter:

```
export J1939_COLAB_DIR=/path/to/base
```

## Running

Run the notebooks in numerical order. Each one reads caches written by the ones before it:
- Notebooks 02 and 03 need the files unpacked by 01.
- Notebooks 04 to 07 need the parsed simulator states written by 03.
- Notebook 05 caches the truck files, and notebooks 06 and 07 read that cache.
- Notebook 08 needs the caches of 06 and 07.
- The scripts in `revision2/` need the caches of 03, 05 and 07 and the extracted CSU logs (see `revision2/README.md`).

The runs used Google Colab. Notebook 07 trains the deep baselines with PyTorch and was run on a T4 GPU. The other notebooks run on a CPU; notebook 08 takes about three minutes once the caches exist.

Install the packages with `pip install -r requirements.txt`. All settings and seeds are in the configuration cell of each notebook and in `results/08_revision/records/`. No hyperparameter was searched.

To check notebook 07 quickly before a full run, set `J1939_QUICK=1`. The deep models then use tiny settings, so the numbers are not those of the paper.

## Use of generative AI

The analysis code in this repository was written with the assistance of a generative AI system (Claude, Anthropic). The authors designed the study, ran every notebook and checked the reported numbers against the notebook outputs. The paper's Acknowledgments give the details.

## Citation and license

Please cite the paper and the archived release; `CITATION.cff` gives both. The code is under the MIT License; see `LICENSE`.
