# J-LSM: a learned session model for SAE J1939 intrusion detection

This repository has the code for the paper:

> R. Parmar and N. Bhatt, "Learning the Protocol, Not the Attacks: Session-Level Intrusion Detection for SAE J1939 Heavy-Duty Vehicle Networks", manuscript under review, 2026.

J-LSM is an intrusion detector for the SAE J1939 transport protocol (Request, TP.CM and TP.DT frames). It learns only from benign traffic of the vehicle it protects.

1. A session parser describes every transport frame in its session context.
2. The model learns which descriptions occur (a state allowlist) and which ranges of rates and gaps occur (eight envelopes).
3. A label-free calibration over rotated blocks of benign traffic chooses the level of detail and the envelope slacks under a false-alarm budget of 0.2 alarms per hour.

The repository also contains every baseline in the paper:
- a re-implementation of the J1939DB-IDS dual-branch autoencoder;
- a DeepLog-style LSTM, and both deep models with J-LSM's session features added;
- identifier k-sequences;
- CANDID-style interval bounds;
- an Isolation Forest;
- a hand-written J1939-21 checker;
- supervised LightGBM models with metaheuristic feature selection.

## Repository layout

```
notebooks/
  01_sae_dataset_inspection.ipynb                       unpack and describe the SAE J1939 Attack Dataset
  02_supervised_classifiers_and_feature_selection.ipynb supervised LightGBM, leave-one-scenario-out; feature selection
  03_jlsm_v1_feasibility.ipynb                          session parser (writes the parsed-state cache), J-LSM v1, components, training-traffic curve
  04_jlsm_v2_rotation_calibration.ipynb                 J-LSM v2: rotating-block calibration, 5-part rotation of the benign file
  05_truck_false_alarms_and_transfer.ipynb              Turku truck: false alarms, training traffic needed, transfer between simulator and truck
  06_jlsm_v3_budget_and_truck_attacks.ipynb             J-LSM v3 (false-alarm budget): 900 unseen truck files, 36 injected attacks
  07_strong_baselines.ipynb                             J-LSM against all benign-only baselines on the simulator and the truck
results/
  07_strong_baselines/     result tables written by notebook 07 (Tables 1 and 2, Fig. 3)
figures/
  make_fig3_curves.py      draws Fig. 3 from figures/data/*.csv
  data/                    curve tables written by notebook 07
  diagrams/                TikZ sources of Figs. 1 and 2
```

## Recorded outputs

Notebooks 01 to 06 are the executed copies, with the outputs of the runs reported in the paper. The saved copy of notebook 07 has no cell outputs. Its result tables are in `results/07_strong_baselines/`, exactly as the notebook wrote them:
- `6_simulator_deployable.csv` and `6_simulator_matched.csv` give Table 1. The `_per_fold` files give the same results per fold.
- `7_truck_deployable.csv` and `7_truck_matched.csv` give Table 2 and the matched-threshold results on the truck.
- `6_simulator_curve.csv` and `7_truck_curve.csv` give Fig. 3.

## Where each result of the paper comes from

| Paper result | Notebook |
|---|---|
| Table 1 and Fig. 3(a): J-LSM and the benign-only baselines on the simulator, deployable and matched thresholds | 07 (`results/07_strong_baselines/6_simulator_*.csv`) |
| Table 2 and Fig. 3(b): J-LSM and the baselines on the truck with 36 injected attacks | 07 (`results/07_strong_baselines/7_truck_*.csv`) |
| Truck results with a zero budget (the "J-LSM with zero budget" row), and the hand-written checker's 287 false alarms | 06 |
| Supervised LightGBM rows of Table 1; metaheuristic selectors against random search; stability of the selected subsets | 02 |
| Components of J-LSM (allowlist only, envelopes only); 7 minutes of simulator training traffic | 03 |
| Truck training traffic needed (10, 30, 60, 180 minutes); simulator model on the truck; truck model on the simulator | 05 |

The macro-F1 of 0.9984 of the rule "flag every Request or TP.CM frame" on the J1939DB-IDS truck files comes from an earlier feature-selection study on the J1939DB-IDS dataset. That code is not part of this repository.

## Data

All three datasets are public. Download them from their publishers:

| Dataset | Source |
|---|---|
| SAE J1939 Attack Dataset (simulator testbed) | IEEE DataPort, doi: 10.21227/jj6f-dh66 |
| CAN bus data of a heavy-duty truck (Renault T520), University of Turku | Fairdata, doi: 10.23729/3160254e-85e9-4268-a636-5b3e54091706 |
| J1939DB-IDS dataset (used only for the dataset audit mentioned above) | IEEE DataPort, doi: 10.21227/sd9k-ct72 |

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
- Notebook 05 caches the truck files.
- Notebooks 06 and 07 read the truck cache.

The runs used Google Colab. Notebook 07 trains the deep baselines with PyTorch and was run on a T4 GPU. The other notebooks run on a CPU.

Install the packages with `pip install -r requirements.txt`. On Colab most of them are already installed, and the notebooks install LightGBM and XGBoost when needed.

Random choices use fixed seeds, set in each notebook's configuration cell. Notebooks 03, 04, 06 and 07 state their pass criteria before their results, and the experiment notebooks end with a verdict or summary.

To check notebook 07 quickly before a full run, set `J1939_QUICK=1`. The deep models then use tiny settings, so the numbers are not those of the paper.

## Use of generative AI

The analysis code in this repository was written with the assistance of a generative AI system (Claude, Anthropic). The authors designed the study, ran every notebook and checked the reported numbers against the notebook outputs. The paper's Acknowledgments give the details.

## Citation

If you use this code, please cite the paper above. The full reference will be added here when the paper is published.

## License

MIT License; see `LICENSE`.
