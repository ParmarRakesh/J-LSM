"""Locations used by the revision-2 analyses. Inputs are the caches written by notebooks 03, 05 and 07 and by
csu/csu_extract.ipynb under the same base folder as the notebooks (environment variable J1939_COLAB_DIR, default the
Colab Drive folder). Outputs are written next to the scripts, in revision2/<part>/out/."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (os.path.join(REPO, 'src'), os.path.join(HERE, 'csu'), os.path.join(HERE, 'abl')):
    if p not in sys.path:
        sys.path.insert(0, p)
BASE = os.environ.get('J1939_COLAB_DIR', '/content/drive/MyDrive/Colab Notebooks')
SIM_STATES = f'{BASE}/SAE J1939 attack dataset/_learned/states'      # notebook 03: <file>_states.parquet, <file>_base.parquet
SIM_TP = f'{BASE}/SAE J1939 attack dataset/_baselines/raw'           # notebook 07: <file>_tp.parquet (transport frames with identifiers)
TRUCK = f'{BASE}/Turku truck dataset/_lsm'                          # notebook 05: truck_frames_600.parquet, truck_frames_600_1500.parquet
CSU = f'{BASE}/J1939 revision/csu'                                  # csu/csu_extract.ipynb: summary.json and one parquet file per log
KW_PARQUET = f'{CSU}/2014_KW_T270_cross_country_can_log_2014_KW_T270_cross_country_can_log.txt.parquet'
REC = os.path.join(REPO, 'results', '08_revision', 'records')
CSU_OUT, PAIRED_OUT, ABL_OUT = (os.path.join(HERE, k, 'out') for k in ('csu', 'paired', 'abl'))
for d in (CSU_OUT, PAIRED_OUT, ABL_OUT):
    os.makedirs(d, exist_ok=True)
