"""
242_cluster_cnmf.py - 242_cluster_cnmf.ipynb as a terminal script (2026-10-09).

    cd 02_FBM_Clustering
    python 242_cluster_cnmf.py                              # K 5..30, the 13 feature sets (four base + nine scaling variants), then the held-out curve
    python 242_cluster_cnmf.py --no-heldout                 # the fits only (section 3, make_heldout_variance.py, is the long part)
    python 242_cluster_cnmf.py --ks 5 6 7 8 9 10 11 12      # a shorter K range
    python 242_cluster_cnmf.py --feature-set concat_hg      # one feature set

The notebook's code cells, in their order, with only what a terminal needs changed: ROOT is
this file's folder instead of the kernel's cwd, matplotlib draws off-screen (Agg), the held-out
table is printed instead of display()ed, and three flags. Everything else - the cache
resolution, the skip-if-run-exists rule, the fit parameters - is the notebook's. Regenerate
from the notebook when it changes; do not edit the two apart.
Run AFTER 240: run_decomposition.py takes its matrix from the newest k-means run of the
current cache, and the last check here asserts the two electrode sets are the same.
"""

import argparse, os, sys, json, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')          # terminal: draw off-screen
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
assert (ROOT / 'functions').exists(), f'run this from 02_FBM_Clustering, not {ROOT}'
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'functions'))
# cfg is lf_blob_clustering_config here - 02_FBM_Clustering has no config.py;
# that name belongs to 01_FBM_Analysis. RANDOM_STATE lives in this one.
import lf_concat as CC, lf_cluster_run as R, lf_runs as LR
import lf_blob_clustering_config as cfg

SCRIPT_NAME = '242_cluster_cnmf.py'
METHOD      = 'cnmf'
METHOD_LBL  = 'convex NMF'
# the cache lf_concat points at - the newest concat_source_v<N> built by
# rebuild_concat_cache.py. Pinned here until 2026-09-06, which meant a refit
# after a rebuild silently used the previous cohort. Set LF_CONCAT_CACHE to
# reproduce a published run on its own cache.
CACHE_DIR   = CC.DEFAULT_CONCAT_CACHE
FEATURE_SETS= ['concat_bands15', 'concat_bands5', 'concat_bands2', 'concat_hfa']
# ---- the HFA time-bin sweep (2026-10-13) -----------------------------------------------
# concat_hfa at other time resolutions, same 70-150 Hz band, same anti-aliased resize.
# Not in FEATURE_SETS: they are fitted only when named with --feature-set, e.g.
#     python 242_cluster_cnmf.py --feature-set concat_hfa300 concat_hfa30 --ks 5 6 7 8 9 10
TIMEBIN_SETS = {'concat_hfa300': 300, 'concat_hfa200': 200, 'concat_hfa150': 150, 'concat_hfa100': 100, 'concat_hfa30': 30, 'concat_hfa10': 10}

K_RANGE     = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
N_ITER      = 1000          # convex NMF fit iterations (final fits)
RANDOM_STATE= cfg.RANDOM_STATE

# ---- terminal flags (the notebook has none; defaults reproduce it) ----------------------
ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
ap.add_argument('--ks', type=int, nargs='+', default=K_RANGE, help='K values to fit (default: the notebook\'s 5..30)')
# ---- the nine scaling variants (11-02 / 11-20) - IN THE DEFAULT since 2026-11-21 (Lora: every
# clustering fits every feature set). Name sets to fit fewer; a partial run must keep
# --no-heldout, because make_heldout_variance.py writes heldout_variance_<method>.csv whole and
# 249 merges that file - a subset run would drop the other sets' curves (and 242 runs AFTER 240: run_decomposition takes its matrix from the newest k-means run).
#     python 242_cluster_cnmf.py --feature-set concat_bands15nu concat_bands15s --ks 5 6 7 8 9 10 11 12 --no-heldout
VARIANT_SETS = ['concat_bands15z', 'concat_bands15s', 'concat_bands15t',
                'concat_bands15n',      # + noise-normalised (2026-11-20; needs <cache>/band_noise.json)
                'concat_bands15nu', 'concat_bands5s', 'concat_bands5n', 'concat_bands5nu', 'concat_hfas',   # the scaling grid, 2026-11-20
                'concat_bands15dct', 'concat_bands15grad', 'concat_bands15mom']   # the 2D shape sets (DCT block / smoothed gradients / moments), 2026-11-21
ap.add_argument('--feature-set', nargs='+', default=FEATURE_SETS + VARIANT_SETS, choices=FEATURE_SETS + list(TIMEBIN_SETS) + VARIANT_SETS,
                help='feature sets to fit (default: the 13-set grid - the four base sets and the nine scaling variants)')
ap.add_argument('--no-heldout', action='store_true', help='skip section 3, the bi-cross-validated held-out curve (make_heldout_variance.py)')
args = ap.parse_args()
K_RANGE = sorted(set(args.ks))
FEATURE_SETS = [f for f in list(FEATURE_SETS) + list(TIMEBIN_SETS) + VARIANT_SETS
                if f in args.feature_set]


INPUT_DIR = Path(r'\\nasac-m2.unige.ch\m-HumanNeuronLab\ANALYSIS\FLM\Analysis_LoraFanda\01_FBM_Analysis\outputs\03_ERSP')
if not INPUT_DIR.exists():
    INPUT_DIR = (ROOT.parent / '01_FBM_Analysis' / 'outputs' / '03_ERSP').resolve()

print('method      :', METHOD_LBL)
print('feature sets:', FEATURE_SETS)
print('K range     :', K_RANGE[0], '..', K_RANGE[-1], f'({len(K_RANGE)} values)')
print('cache       :', CACHE_DIR)

# ========================================================================================
# ## 1 - Load the shared cohort
# ========================================================================================

# The cache MUST already exist. rebuild_concat_cache.py builds it once, serially.
# Building it here would mean three kernels racing to write the same files, and
# prepare_dataset's cache key carries no patient list, so a half-written cache would
# be picked up as a hit by whichever kernel arrived second.
assert CACHE_DIR.exists() and (CACHE_DIR / 'X_3d.npy').exists(), (
    f'{CACHE_DIR} missing - run:  python rebuild_concat_cache.py --apply')

df_contacts, X_concat = CC.build_concat_dataset(
    INPUT_DIR, conditions=('audio','picture','reading'),
    require_high_activity=True, cache_dir=CACHE_DIR, verbose=True)

X = {# 2026-10-13: the four sets differ in FREQUENCY RESOLUTION ONLY - 15 / 5 / 2 / 1
     # bands on one shared 30-bin time grid, 1350 / 450 / 180 / 90 features. concat_hg
     # (the same HFA band at the cube's 300 bins) and concat_rawds / concat_bands5z are
     # still in lf_concat and every run fitted on them still resolves; they are just not
     # in this comparison any more.
     'concat_bands15': CC.concat_bands15_features(X_concat, n_blocks=3, fmax_hz=398.4375),
     # the same builder with 5 band edges instead of 15, each a union of contiguous
     # 15-band edges. It averages the ORIGINAL frequency bins, so a wide band is
     # weighted by the bins it contains rather than giving a 3 Hz sub-band the same say
     # as a 40 Hz one - and the two sets stay nested.
     'concat_bands5': CC.concat_bands5_features(X_concat, n_blocks=3, fmax_hz=398.4375),
     # low gamma 30-50 Hz and HFA 70-150 Hz, nothing else. 50-70 Hz is left out rather
     # than averaged in: it is the least informative stretch of the spectrum (eta2
     # 0.11-0.14, bottom two of fifteen).
     'concat_bands2': CC.concat_bands2_features(X_concat, n_blocks=3, fmax_hz=398.4375),
     # 70-150 Hz on the same 30-bin grid as the band sets - NOT concat_hg, which is the
     # same band at 300 bins and is what the time-bin sweep varies.
     'concat_hfa': CC.concat_hfa_features(X_concat, n_blocks=3, fmax_hz=398.4375)}
# the sweep sets are built only when asked for: each one is a full pass over the
# cohort's cubes, and the four standard sets are what a plain run is for
for _fs in FEATURE_SETS:
    if _fs in TIMEBIN_SETS:
        X[_fs] = CC.concat_hfa_features(X_concat, n_blocks=3, fmax_hz=398.4375,
                                        time_bins_out=TIMEBIN_SETS[_fs])
    elif _fs == 'concat_bands15z':      # the 15 bands, each z-scored across the cohort
        X[_fs] = CC.concat_bands15z_features(X_concat, n_blocks=3, fmax_hz=398.4375)
    elif _fs == 'concat_bands15s':      # the 15 bands as per-band shape within each electrode
        X[_fs] = CC.concat_bands15s_features(X_concat, n_blocks=3, fmax_hz=398.4375)
    elif _fs == 'concat_bands15t':      # ternary map (+1 / 0 / -1) on the z-scored 15 bands
        X[_fs] = CC.concat_bands15t_features(X_concat, n_blocks=3, fmax_hz=398.4375)
    elif _fs == 'concat_bands15n':      # each band / its split-half noise sd (weight 1 + SNR)
        X[_fs] = CC.concat_bands15n_features(X_concat, n_blocks=3, fmax_hz=398.4375,
                                             noise_path=CACHE_DIR / 'band_noise.json')
    elif _fs == 'concat_bands15nu':     # bands15n then unit length per electrode
        X[_fs] = CC.concat_bands15nu_features(X_concat, n_blocks=3, fmax_hz=398.4375,
                                              noise_path=CACHE_DIR / 'band_noise.json')
    elif _fs == 'concat_bands5s':       # 5 bands, per-band shape
        X[_fs] = CC.concat_bands5s_features(X_concat, n_blocks=3, fmax_hz=398.4375)
    elif _fs == 'concat_bands5n':       # 5 bands, noise-normalised
        X[_fs] = CC.concat_bands5n_features(X_concat, n_blocks=3, fmax_hz=398.4375,
                                            noise_path=CACHE_DIR / 'band_noise.json')
    elif _fs == 'concat_bands5nu':      # bands5n then unit length per electrode
        X[_fs] = CC.concat_bands5nu_features(X_concat, n_blocks=3, fmax_hz=398.4375,
                                             noise_path=CACHE_DIR / 'band_noise.json')
    elif _fs == 'concat_hfas':          # 70-150 Hz as shape
        X[_fs] = CC.concat_hfas_features(X_concat, n_blocks=3, fmax_hz=398.4375)
    elif _fs == 'concat_bands15dct':    # 2D DCT low block of the noise-normalised image, per coefficient noise sd
        X[_fs] = CC.concat_bands15dct_features(X_concat, n_blocks=3, fmax_hz=398.4375,
                                               noise_path=CACHE_DIR / 'band_noise.json')
    elif _fs == 'concat_bands15grad':   # smoothed noise-normalised image + d/dt + d/df, per channel-band noise sd
        X[_fs] = CC.concat_bands15grad_features(X_concat, n_blocks=3, fmax_hz=398.4375,
                                                noise_path=CACHE_DIR / 'band_noise.json')
    elif _fs == 'concat_bands15mom':    # moments of the thresholded activity per phase and sign, per feature noise sd
        X[_fs] = CC.concat_bands15mom_features(X_concat, n_blocks=3, fmax_hz=398.4375,
                                               noise_path=CACHE_DIR / 'band_noise.json')


print(f'\ncohort: {len(df_contacts)} electrodes · '
      f'{df_contacts.patient_id.nunique()} patients')
for k_, v in X.items():
    print(f'  {k_:<14} {v.shape}')

# ========================================================================================
# ## 2 - Fit convex NMF at every K
# ========================================================================================

# convex NMF: run_decomposition creates the run, sweep_decomposition fills in
# loadings_by_k / components_by_k / cluster_labels_by_k for EVERY K.
#
# REFITTING A FEATURE SET DOES NOT UPDATE ITS RUN - IT SUPERSEDES IT. Run ids are
# timestamps and lf_runs.newest_run takes the last, so a second pass over concat_hg
# leaves the first run's statistics, stability sweeps and coverage-manifest entry
# stranded on a run nothing resolves any more. Set SKIP_IF_RUN_EXISTS = False only
# when you actually mean to replace one.
SKIP_IF_RUN_EXISTS = True

def sh(cmd):
    print('$', ' '.join(str(c) for c in cmd), flush=True)
    r = subprocess.run([sys.executable, *[str(c) for c in cmd]],
                       cwd=str(ROOT), env={**os.environ, 'PYTHONIOENCODING':'utf-8'})
    assert r.returncode == 0, f'failed: {cmd}'

skipped = []
for fs in FEATURE_SETS:
    if SKIP_IF_RUN_EXISTS:
        try:
            rd_ = LR.newest_run('cnmf', fs)
            have_ = {int(p.stem[3:]) for p in (rd_/'loadings_by_k').glob('G_k*.npy')}
            # THE COHORT, NOT ONLY THE K RANGE. run_decomposition.py takes its matrix from
            # the newest k-means run, so a cnmf run made from an older cohort covers every K
            # and still has the wrong electrodes (v4 = 1693 rows, v5 = 1675). Skip only if
            # the rows and the patient|electrode keys match the newest k-means run.
            km_ = LR.newest_run('kmeans', fs)
            key_ = lambda d: pd.read_csv(d/'labels.csv', usecols=['patient_id', 'electrode']).astype(str).agg('|'.join, axis=1).tolist()
            same_ = (np.load(rd_/'X_train.npy', mmap_mode='r').shape[0] == np.load(km_/'X_train.npy', mmap_mode='r').shape[0]
                     and key_(rd_) == key_(km_))
            if set(K_RANGE).issubset(have_) and same_:
                skipped.append(fs)
                print(f'{fs:<15} SKIPPED - {rd_.name} already covers this K range')
                continue
            print(f'{fs:<15} refitting - {rd_.name} '
                  + ('was fitted on a different electrode set than the newest k-means run' if not same_
                     else f'is missing K={sorted(set(K_RANGE) - have_)}'))
        except (FileNotFoundError, LR.StaleRunError):
            pass
    t0 = time.time()
    sh(['run_decomposition.py', '--feature-set', fs])
    # PUBLISH before sweeping. run_decomposition writes decomposition/<fset>/;
    # publish_decomposition turns that into a REGISTERED run under cnmf/<fset>/runs/.
    # Without it sweep_decomposition --run defaults to 'newest', which is whatever
    # cnmf run already existed - so the K sweep lands in a stale run and lf_runs keeps
    # resolving cnmf to a cohort that no longer matches k-means and Ward.
    sh(['publish_decomposition.py', '--feature-set', fs])
    sh(['sweep_decomposition.py', '--feature-set', fs,
        '--ks', *[str(k) for k in K_RANGE], '--n-iter', str(N_ITER)])
    print(f'{fs} done in {time.time()-t0:.0f}s')

if skipped:
    print(f'\n{len(skipped)} already fitted and left alone: {skipped}')

import numpy as np
for fs in FEATURE_SETS:
    rd = LR.newest_run('cnmf', fs)
    have = sorted(int(p.stem[3:]) for p in (rd/'loadings_by_k').glob('G_k*.npy'))
    n_cnmf = np.load(rd/'X_train.npy', mmap_mode='r').shape[0]
    n_km   = np.load(LR.newest_run('kmeans', fs)/'X_train.npy', mmap_mode='r').shape[0]
    tag = '(skipped)' if fs in skipped else ''
    print(f'{fs:<15} {rd.name}   loadings K {have[0]}..{have[-1]} ({len(have)})   '
          f'n={n_cnmf} vs kmeans n={n_km} {tag}')
    assert set(K_RANGE).issubset(have), f'{fs}: missing loadings_by_k'
    # the check that would have caught the stale-source bug immediately
    assert n_cnmf == n_km, (f'{fs}: cnmf fitted on {n_cnmf} electrodes but k-means on '
                            f'{n_km} - the decomposition used a stale source run')

# ========================================================================================
# ## 3 - Held-out variance, K=5..30
# ========================================================================================

if args.no_heldout:
    print('\nsection 3 (held-out variance, make_heldout_variance.py) skipped: --no-heldout')
else:
    # Held-out variance, K=5..30, HOME SPACE only, bi-cross-validated.
    # --tag keeps this kernel's output in its own file so the three notebooks running in
    # parallel never write to the same CSV.
    cmd = [sys.executable, 'make_heldout_variance.py',
           '--from-cache', str(CACHE_DIR),
           '--feature-set', *FEATURE_SETS,
           '--method', METHOD, '--tag', METHOD,
           '--ks', *[str(k) for k in K_RANGE],
           '--spaces', 'home', '--n-iter', '300']
    print('$', ' '.join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT), env={**os.environ, 'PYTHONIOENCODING':'utf-8'})
    assert r.returncode == 0

    pk = pd.read_csv(ROOT/'outputs'/'clustering'/'bsf_comparison'/f'heldout_peaks_{METHOD}.csv')
    print(pk.to_string(index=False))

# ========================================================================================
# ## 4 - Done
# ========================================================================================

print('DONE:', METHOD_LBL)
print('When ALL THREE of 240 / 241 / 242 have finished, run 249.')
