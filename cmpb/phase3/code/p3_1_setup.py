# Phase 3 (revision), part 1: settings, platform, BraTS listing, ugls.py check, libraries.
# Identical to phase 2, part 1, except the list of models and the new reference model trained with 4000 steps.
import os, sys, shutil, glob, json, tarfile, re, zipfile, subprocess, time, random, urllib.request, hashlib
SEED_CASE   = 2026
SEED_NEW    = 2027
N_CS, SPLIT = 300, (0.70, 0.10, 0.20)
N_TEST      = 60
N_VAL       = 15
N_SIZES     = [5, 10, 25]
SEEDS       = [0, 1, 2]
N_EXTRA     = [50]
STEPS_SMALL = 4000
BATCH, LR, DROPOUT_P, MC_T, CROP, KEEP_EMPTY = 16, 3e-4, 0.2, 10, (24, 216), 0.2
REF_EPOCHS  = 15
COVERAGES   = [0.10, 0.25, 0.50]
LS_GATED    = dict(zeta=5.0, n_iter=10)          # phase 1 / case study
CV_PARAMS   = dict(mu=0.1, n_iter=100)           # case study best_params.json (Chan-Vese)
DRLSE_PARAMS = dict(alfa=0.0, n_iter=50)         # case study best_params.json (DRLSE)
RETHRESH    = 0.4                                # U6, fixed before the run
GATE_COV    = 0.25                               # variance gate of phase 1
LS_FULL     = dict(zeta=5.0, n_iter=50)          # phase 1, ungated LSMSC
NEW_REF     = 'N210_s4k'                         # N = 210 retrained with the same 4000 steps as the other models
N_RERUN_TEST = 17                                # phase 1: the 15 validation and first 17 test patients were run without seeded dropout
RUN_CAPACITY, CAP_BASES = False, [4, 8, 16]
N_JOBS      = 2
ALLOW_MISSING_EXPLORATORY = False
STAGE, SHARD = 'all', None
SMOKE = os.environ.get('UGLS_SMOKE') == '1'
if SMOKE:
    N_CS, N_TEST, N_VAL, N_SIZES, SEEDS, N_EXTRA = 10, 2, 1, [2], [0, 1], []
    STEPS_SMALL, BATCH, MC_T, REF_EPOCHS = 4, 2, 2, 1
    N_RERUN_TEST = 1

KAGGLE_IN = os.environ.get('UGLS_KAGGLE_INPUT', '/kaggle/input')
IN_KAGGLE = os.path.exists(KAGGLE_IN)
IN_COLAB = False
if IN_KAGGLE:
    BASE = os.environ.get('UGLS_ROOT', '/kaggle/working')
    DATA_DIR, CACHE = os.environ.get('UGLS_DATA', '/tmp/BraTS2021'), '/tmp/cache_phase1'
    N_JOBS = max(N_JOBS, min(4, os.cpu_count() or 2))
else:
    BASE = os.environ.get('UGLS_ROOT', './UG_LSMSC')
    DATA_DIR = os.environ.get('UGLS_DATA', f'{BASE}/BraTS2021'); CACHE = f'{BASE}/phase1/cache'
try:
    import nibabel
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'nibabel'], check=True)
CASE_ROOT  = f'{BASE}/final'
ROOT       = f'{BASE}/phase1'
MODELS_DIR, OUT = f'{ROOT}/models', f'{ROOT}/results'
OUT3 = f'{BASE}/phase3/results'
for d in (ROOT, CACHE, MODELS_DIR, OUT, OUT3, CASE_ROOT): os.makedirs(d, exist_ok=True)
if IN_KAGGLE:   # reference U-Net, exploratory IDs, trained U-Nets and the phase-1 split, from the inputs (files or .zip)
    for f in glob.glob(f'{KAGGLE_IN}/**/unet_WT*.pt', recursive=True):
        if not os.path.exists(f'{CASE_ROOT}/unet_WT.pt'): shutil.copy(f, f'{CASE_ROOT}/unet_WT.pt'); print('reference model found:', f)
    for f in glob.glob(f'{KAGGLE_IN}/**/exploratory_ids*.txt', recursive=True):
        shutil.copy(f, f'{BASE}/exploratory_ids.txt'); print('exploratory IDs found:', f)
    found = [f for f in glob.glob(f'{KAGGLE_IN}/**/*', recursive=True) if os.path.isfile(f)]
    for z in [f for f in found if f.endswith('.zip') and os.path.getsize(f) < 3e9]:
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if m.endswith(('.pt', '.json', '.csv')):
                    dst = f'/tmp/unzipped/{m}'; os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with zf.open(m) as a, open(dst, 'wb') as b: shutil.copyfileobj(a, b)
    found += [f for f in glob.glob('/tmp/unzipped/**/*', recursive=True) if os.path.isfile(f)]
    for f in found:
        n = re.sub(r' \(\d+\)(?=\.\w+$)', '', os.path.basename(f))
        if re.fullmatch(r'N\d{3}_(s\d|ref|b\d{2}|s4k)\.pt', n): dst = f'{ROOT}/models/{n}'
        elif n == 'phase1_split.json': dst = f'{ROOT}/{n}'
        elif n in ('results_phase1_rerun.csv', 'results_phase3_p2.csv', 'uq_metrics.csv', 'training_exposure.csv', 'training_log_N210_s4k.csv'): dst = f'{OUT3}/{n}'   # resume an earlier phase-3 session
        else: continue
        if not os.path.exists(dst): shutil.copy(f, dst); print('earlier work found:', dst)
WORKDIR = os.getcwd()
import torch
HAS_GPU = torch.cuda.is_available()

def n_cases(): return len(glob.glob(f'{DATA_DIR}/BraTS2021_*/'))
ALL_F, TAR = f'{CACHE}/all_cases.json', None
if IN_KAGGLE:
    tars = glob.glob(f'{KAGGLE_IN}/**/BraTS2021_Training_Data.tar', recursive=True)
    if tars:
        TAR = tars[0]
        if not os.path.exists(ALL_F):
            with tarfile.open(TAR) as t:
                ids = sorted({m.name.split('/')[-2] for m in t.getmembers() if m.name.endswith('_seg.nii.gz')})
            json.dump(ids, open(ALL_F, 'w'))
    print('patients in the Kaggle dataset:', len(json.load(open(ALL_F))) if TAR else n_cases())

# ugls.py: the tested version, checked by its fingerprint
UGLS_SHA = '5c906d5c71f21b75f4d2b212cefad59059f041ba4fab87e8eb25f1206d257a45'
if os.environ.get('UGLS_LOCAL_UGLS'):
    shutil.copy(os.environ['UGLS_LOCAL_UGLS'], 'ugls.py')
else:
    urllib.request.urlretrieve('https://raw.githubusercontent.com/MESSALARBI/level-set-dl-review/506350f7378ea2ac659081909d8bb6a6384aec00/code/ugls.py', 'ugls.py')
assert hashlib.sha256(open('ugls.py', 'rb').read()).hexdigest() == UGLS_SHA, 'ugls.py differs from the tested version: STOP'
for f in glob.glob(f'{KAGGLE_IN}/**/ugls_p2.py', recursive=True) + glob.glob(os.environ.get('UGLS_P2_DIR', '/nonexistent') + '/ugls_p2.py'):
    shutil.copy(f, 'ugls_p2.py')
assert os.path.exists('ugls_p2.py'), 'ugls_p2.py not found in the inputs: STOP'
if WORKDIR not in sys.path: sys.path.insert(0, WORKDIR)
import importlib, ugls, ugls_p2; importlib.reload(ugls); importlib.reload(ugls_p2)
import numpy as np, nibabel as nib, pandas as pd
from scipy.ndimage import binary_dilation, gaussian_filter
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score
print('platform:', 'Kaggle' if IN_KAGGLE else 'local', '| GPU:', HAS_GPU, '| CPU workers:', N_JOBS)
print('part 1 OK')
