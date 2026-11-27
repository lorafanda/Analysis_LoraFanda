"""
lf_concat.py — CONDITION-CONCATENATED clustering representations.

Every other clustering track (210 raw / 212 rawds / 231 minus101 / 232 hg) treats
one sample = one **electrode x condition**, so the strongest structure available to
find is the condition/modality axis. This module builds the complementary view:

    one sample = one ELECTRODE, features = [audio | picture | reading] stitched in time

which asks "what functional TYPE is this contact across the whole task?" instead of
"which condition is this response?". It is the same sample construction the stage-03
parcellation decoding and the stage-04 pooling already use, so clusters from this
track are directly comparable to those results.

Sample filter (mirrors 03's parcellation task):
    keep an electrode iff it has ALL THREE conditions present, and (by default) is
    high-activity in >= 1 of them. The per-condition high-activity gate is computed
    the usual way but applied at the ELECTRODE level, so a contact that only responds
    in one condition still contributes its full three-condition profile.

Three feature sets, mirroring the per-condition tracks:
    concat_hg     1 x 900   HG line (70-150 Hz mean) per condition, stitched
    concat_rawds  15 x 90   15 canonical bands x 30 time bins per condition (the
                            SAME grid stage-04 pooling matches roles on)
    concat_bands5 5 x 90    the SAME grid coarsened to 5 bands, each a union of
                            contiguous 15-band edges. Averages the ORIGINAL frequency
                            bins, so it is bandwidth-weighted rather than a mean of
                            pre-averaged bands - and it is the same builder with
                            different edges, not a second code path.
    concat_bands5z 5 x 90   the same five bands, each z-scored to equal weight. The
                            single biggest lever in the feature definition: raw against
                            z-scored changes the partition more (ARI 0.37) than changing
                            the algorithm does.
    concat_bands15z 15 x 90 concat_bands15 with each band z-scored across the cohort:
                            the bands5z recipe on the fifteen bands (2026-11-02)
    concat_bands15s 15 x 90 concat_bands15 as per-band shape within each electrode: each
                            band's course divided by sqrt(rms^2 + m_b^2), m_b the cohort
                            median rms of that band (2026-11-02)
    concat_bands15t 15 x 90 concat_bands15 as a ternary map on the z-scored bands: +1 / -1
                            where |z| >= 1 and two neighbours agree, else 0 (2026-11-02)
    concat_bands15n 15 x 90 concat_bands15 with each band divided by its split-half NOISE
                            sd across the cohort (noise normalisation, weight = 1 + SNR per
                            band; <cache>/band_noise.json from band_reliability.py) (2026-11-20)
    concat_bands15nu 15 x 90 concat_bands15n then unit length per electrode (2026-11-20)
    concat_bands5s   5 x 90 concat_bands5 per-band shape (the bands15s recipe) (2026-11-20)
    concat_bands5n   5 x 90 concat_bands5 noise-normalised (2026-11-20)
    concat_bands5nu  5 x 90 concat_bands5n then unit length per electrode (2026-11-20)
    concat_hfas      1 x 90 concat_hfa as shape (2026-11-20)
    concat_bands15dct  6 x 3 x 10 concat_bands15n -> 2D DCT per condition image, the low block, each coefficient / its noise sd (2026-11-21)
    concat_bands15grad 3 x 15 x 90 concat_bands15n smoothed -> [map, d/dt, d/df], each channel-band / its noise sd (2026-11-21)
    concat_bands15mom  3 x 2 x 2 x 6 per condition, phase and sign the moments of the thresholded activity: mass, centre, spread, tilt (2026-11-21)
    concat_raw    103 x 900 full-resolution ERSP, stitched (baseline; very high-dim; 129 before 2026-09-18)

Feed the flattened matrix to lf_cluster_run.fit_and_save(feature_set='concat_*').
The orchestrator is representation-agnostic, so everything downstream (index.json
registry, MOBA, 211 validation, 252 recon) works unchanged.

NB for 213 ranking: the condition-selectivity axis is meaningless here (every sample
spans all three conditions) and degrades to n_conditions=0 -- drop or replace that
axis when ranking a concat_* run.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from functions.lf_dataset import (prepare_dataset, is_non_neural_electrode,
                                  is_micro_electrode, is_grid_electrode)
from functions.lf_features import (FREQ_BANDS_15_TO_400HZ, FREQ_BANDS_5_TO_400HZ,
                                   downsample_ersp_to_bands)
from functions.lf_hg import build_hg_feature_matrix

DEFAULT_CONDITIONS: Tuple[str, ...] = ("audio", "picture", "reading")
# Subdural GRID contacts are excluded from the concatenated track: a grid contact is
# physically a different measurement from a depth contact (larger surface area, cortical
# surface potential rather than intraparenchymal), so its ERSP is not comparable.
#
# The exclusion is at CONTACT level wherever possible, because the sample unit is one
# ELECTRODE. A depth contact in a mixed-implant patient is exactly as comparable to
# other depth contacts as anyone else's, so throwing the whole patient away costs real
# data for no methodological gain.
#
#   EL044     ECoG THROUGHOUT (Pa 51, T 46, P 6, postP 5) — no depth contacts to keep,
#             so it stays a whole-patient exclusion.
#   PAT_3415  MIXED IMPLANT, split at CONTACT level. It is the only patient carrying
#             both a subdural grid and depth shafts: 64 grid contacts (GA..GH) and 57
#             depth contacts, of which IMG, TA and IPG are blacklisted as noisy,
#             leaving OI, OS, TM, TP - 18 electrodes through the gate on v7. It was a
#             whole-patient exclusion between 2026-09-06 and 2026-09-23; the depth
#             contacts are back in and the grid is still out.
#
#   PAT_6684  MicroEPI G-05, REMOVED FROM THE DATASET on 2026-09-15 (Lora). Its ERSP
#             cubes may still sit on disk under 04_ersp_LM_RAWONLY; no cache built from
#             here on takes them, and the last cohort that did is v8.
#
# Pass exclude_patients=() to keep the ECoG and mixed-implant patients as well.
#
# PAT_3415 IS BACK AT CONTACT LEVEL (2026-09-23, Lora): the whole-patient exclusion of
# 2026-09-06 is reverted, so its DEPTH contacts enter the cohort again while its 64 grid
# contacts (GA..GH, GRID_SHAFTS) and its three noisy shafts (IMG, TA, IPG, NOISY_SHAFTS)
# are dropped as before - the contact-level rule below is what does it. That leaves the
# same OI / OS / TM / TP coverage the cohort carried through v7. EL044 stays a whole-
# patient exclusion because it has no depth contacts at all.
#
# EL031 (2026-10-09, Lora): processed by 140 (three one-block recordings joined, CAR), but
# its audio block stopped after 23 trials with the patient asleep and only 8 survive the
# response-window filters (reading keeps 27 of 53, picture 47 of 51). Too little for a
# three-condition cohort; out as a whole patient, its cubes stay in 03_ERSP for a look.
DEFAULT_EXCLUDE_PATIENTS: Tuple[str, ...] = ("EL044", "PAT_6684", "EL031")
DEFAULT_FMAX = 398.4375   # 102 x 3.90625 Hz: the last bin of the 0-400 Hz cube (was 500 = bin 128 of the 0-500 one), 2026-09-18
DEFAULT_HG_BAND = (70.0, 150.0)
DEFAULT_DS_TIME_BINS = 30
# The two band lists of the 2026-10-13 four-set comparison (hfa / bands2 / bands5 /
# bands15 on one 30-bin grid). FREQ_BANDS_15_TO_400HZ and FREQ_BANDS_5_TO_400HZ are the
# other two and live in lf_features with the argument for their edges.
FREQ_BAND_HFA: List[Tuple[float, float]] = [DEFAULT_HG_BAND]          # 70-150 Hz
FREQ_BANDS_2: List[Tuple[float, float]] = [(30.0, 50.0), (70.0, 150.0)]
# Ungated source cache (separate from the gated canonical cache: different params).
#
# VERSIONED, because params.json does not record WHICH patients went into a cube:
# it captures the build parameters, so a cache stays "valid" even after the set of
# available patients changes. The 08-03 cache (concat_source) was built while the
# dash rule in lf_dataset was silently discarding EL034 entirely and 4 of EL046's
# contacts, so it holds 26 patients / 8361 rows and would have been re-used
# unchanged after that fix. Bump the suffix whenever the eligible cohort changes;
# old caches are kept so any published run can still be reproduced.
#   concat_source     2026-08-03  26 patients, 8361 rows  (pre dash-fix)
#   concat_source_v2  2026-08-17  + EL034, + EL046's Fp_L-5..8   (deleted 2026-08-28)
#   concat_source_v3  2026-08-25  the split-half bug - 19,380 phantom rows (deleted)
#   concat_source_v4  2026-08-26  27 patients, 1693 gated / 2959 ungated
#   concat_source_v5  2026-09-06  + EL048 (its ERSP cubes were written 09-05),
#                     - PAT_3415 (excluded above; still IN the cache, dropped by
#                     build_concat_dataset). Built by rebuild_concat_cache.py.
# v2 and v3 were removed on 2026-08-28: v3 was the cohort with split-half files
# counted as electrodes, and keeping a default pointed at a deleted directory would
# fail at the first caller that did not pass cache_dir explicitly.
#
# THE DEFAULT IS RESOLVED, NOT PINNED. It was the literal "concat_source_v4", so the
# moment rebuild_concat_cache.py wrote a new version every caller went on reading the
# old cohort - silently, because a cache that exists is always a valid cache. The
# newest concat_source_v<N> on disk is by construction the one that script last
# built; make_cluster_statistics.py already derives its provenance string the same
# way. Sorted NUMERICALLY, so v10 beats v9. Set LF_CONCAT_CACHE to an absolute path
# to pin an older cohort when reproducing a published run.
def _newest_concat_cache() -> Path:
    env = os.environ.get("LF_CONCAT_CACHE")
    if env:
        return Path(env)
    d = Path(__file__).resolve().parents[1] / "outputs" / "_dataset"
    found = []
    if d.is_dir():
        for c in d.glob("concat_source_v*"):
            if c.is_dir() and c.name[len("concat_source_v"):].isdigit():
                found.append((int(c.name[len("concat_source_v"):]), c))
    return max(found)[1] if found else d / "concat_source_v4"


DEFAULT_CONCAT_CACHE = _newest_concat_cache()


def cache_tag(cache_dir=None) -> dict:
    """The cohort tag of a cache directory: its name (concat_source_v<N>) and what its
    params.json says. `None` means the cache every default caller uses (the newest on
    disk, or LF_CONCAT_CACHE). Written into run manifests; compared by lf_runs."""
    d = Path(cache_dir) if cache_dir is not None else DEFAULT_CONCAT_CACHE
    tag = {"name": d.name, "path": str(d)}
    p = d / "params.json"
    if p.exists():
        try:
            import json
            tag["params"] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return tag


def current_cache_name() -> str:
    """The name of the cache a run must have been fitted on to count as current."""
    return _newest_concat_cache().name


def normalize_label(s) -> str:
    """'aH_R-1' -> 'AHR1'. Same rule the coords/recon side uses, so joins line up."""
    if s is None:
        return ""
    return str(s).replace("_", "").replace("-", "").upper()


def build_concat_dataset(
    input_dir,
    *,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
    require_high_activity: bool = True,
    exclude_patients: Sequence[str] = DEFAULT_EXCLUDE_PATIENTS,
    cache_dir: Optional[Path] = DEFAULT_CONCAT_CACHE,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """One concatenated ERSP per electrode.

    Returns
    -------
    df_contacts : one row per kept electrode. Carries patient_id / electrode /
        contact_norm, the per-condition file paths, n_high_activity, and
        condition='concat' (so MOBA's condition view renders one category
        instead of looking broken).
    X_concat : (n_contacts, n_freq, len(conditions) * n_time) float32,
        blocks in `conditions` order.
    """
    conditions = list(conditions)
    # Ungated on purpose: the gate is applied per-ELECTRODE below, so a contact that
    # responds in only one condition still contributes its full profile.
    df_meta, _ersp_list, X_3d = prepare_dataset(
        input_dir, apply_high_activity=False, cache_dir=cache_dir, verbose=verbose
    )
    df = df_meta.reset_index(drop=True).copy()
    df["_row"] = np.arange(len(df))
    df["contact_norm"] = df["electrode"].map(normalize_label)

    # Re-apply the non-neural filter here as well. prepare_dataset already does it, but a
    # dataset CACHE written before the filter was widened would still contain e.g. AINP
    # analog-input channels — this makes a stale cache harmless.
    bad = df["electrode"].map(is_non_neural_electrode)
    if bad.any():
        if verbose:
            print(f"[lf_concat] dropped {int(bad.sum())} non-neural rows "
                  f"({sorted(df.loc[bad, 'electrode'].astype(str).unique())[:6]})")
        df = df[~bad].reset_index(drop=True)

    grid = df.apply(lambda r: is_grid_electrode(r["electrode"], r["patient_id"]), axis=1)
    if grid.any():
        if verbose:
            by = df.loc[grid].groupby("patient_id")["electrode"].size().to_dict()
            print(f"[lf_concat] dropped {int(grid.sum())} subdural GRID contacts {by} "
                  f"— their depth contacts are kept")
        df = df[~grid].reset_index(drop=True)

    mic = df.apply(lambda r: is_micro_electrode(r["electrode"], r["patient_id"]), axis=1)
    if mic.any():
        if verbose:
            sh = sorted({str(e).replace("_", "").upper().rstrip("0123456789")
                         for e in df.loc[mic, "electrode"]})
            print(f"[lf_concat] dropped {int(mic.sum())} microelectrode rows ({', '.join(sh)})")
        df = df[~mic].reset_index(drop=True)

    excl = {str(p) for p in (exclude_patients or ())}
    if excl:
        drop = df["patient_id"].astype(str).isin(excl)
        if verbose:
            present = sorted(set(df.loc[drop, "patient_id"].astype(str)))
            print(f"[lf_concat] excluded patients {sorted(excl)}"
                  f" — {int(drop.sum())} rows removed"
                  f"{'' if present else ' (none present in this dataset)'}")
        df = df[~drop].reset_index(drop=True)

    n_freq, n_time = X_3d.shape[1], X_3d.shape[2]
    keep_rows: List[List[int]] = []
    records: List[dict] = []
    n_missing_cond = n_gated_out = 0

    for (pid, con), grp in df.groupby(["patient_id", "contact_norm"], sort=True):
        by_cond = {}
        for cond in conditions:
            sub = grp[grp["condition"] == cond]
            if len(sub):
                by_cond[cond] = sub.iloc[0]
        if len(by_cond) != len(conditions):        # needs ALL conditions
            n_missing_cond += 1
            continue
        n_high = int(sum(bool(by_cond[c].get("high_activity", False)) for c in conditions))
        if require_high_activity and n_high == 0:  # responsive in >= 1 condition
            n_gated_out += 1
            continue
        keep_rows.append([int(by_cond[c]["_row"]) for c in conditions])
        rec = {
            "patient_id": pid,
            "contact_norm": con,
            "electrode": str(by_cond[conditions[0]]["electrode"]),
            "task": by_cond[conditions[0]].get("task", ""),
            "condition": "concat",                 # keeps MOBA's condition view sane
            "n_high_activity": n_high,
            # first block's path doubles as the generic `file_path` some viewers expect
            "file_path": by_cond[conditions[0]].get("file_path", ""),
        }
        for c in conditions:
            rec[f"file_path_{c}"] = by_cond[c].get("file_path", "")
        records.append(rec)

    if not records:
        raise ValueError("no electrode passed the concat filter")

    df_contacts = pd.DataFrame.from_records(records).reset_index(drop=True)
    df_contacts.insert(0, "sample_idx", np.arange(len(df_contacts)))
    # THE COHORT TAG (2026-09-30). The cache this cohort came from travels with the frame
    # (pandas attrs survive copies and row selection), fit_and_save / publish_decomposition
    # write it into the run's manifest, and lf_runs refuses a run whose tag is not the
    # current cache's. This is what would have caught the v12 driver run on v11 fits
    # everywhere instead of in FIG 4 alone.
    df_contacts.attrs["cache"] = cache_tag(cache_dir)
    X_concat = np.empty((len(keep_rows), n_freq, n_time * len(conditions)), dtype=np.float32)
    for i, rows in enumerate(keep_rows):
        X_concat[i] = np.concatenate([X_3d[r] for r in rows], axis=1)

    if verbose:
        print(f"[lf_concat] {len(df_contacts)} electrodes "
              f"({'+'.join(conditions)}) · X_concat={X_concat.shape}")
        print(f"[lf_concat]   dropped {n_missing_cond} (missing a condition), "
              f"{n_gated_out} (no high-activity condition)")
        print(f"[lf_concat]   high-activity in 1/2/3 conditions: "
              + " / ".join(str(int((df_contacts['n_high_activity'] == k).sum())) for k in (1, 2, 3)))
    return df_contacts, X_concat


# ============================================================
# Feature matrices (flattened, ready for fit_and_save)
# ============================================================
def concat_hg_features(X_concat: np.ndarray, *, hg_band=DEFAULT_HG_BAND,
                       fmax: float = DEFAULT_FMAX) -> np.ndarray:
    """(n, 1 x 3*n_time): HG-band mean per time bin. Concatenation is along time, so
    the frequency axis is untouched and the standard HG extractor applies directly."""
    return build_hg_feature_matrix(list(X_concat), hg_band=hg_band, fmax=fmax)


def concat_rawds_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                          freq_band_edges: Iterable = FREQ_BANDS_15_TO_400HZ,
                          fmax_hz: float = DEFAULT_FMAX,
                          time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """(n, 15 * n_blocks*30): each condition block downsampled to 15 bands x 30 bins,
    then re-stitched. Downsamples PER BLOCK (not across the seam) using the same
    routine stage-04 pooling uses, so the grid is identical to the pooling DS grid."""
    n, _, n_time_total = X_concat.shape
    nb = n_time_total // n_blocks
    out = []
    for i in range(n):
        blocks = [
            downsample_ersp_to_bands(X_concat[i][:, b * nb:(b + 1) * nb], freq_band_edges,
                                     fmax_hz=fmax_hz, time_bins_out=time_bins_out)
            for b in range(n_blocks)
        ]
        out.append(np.concatenate(blocks, axis=1))
    return np.stack(out).reshape(n, -1).astype(np.float32)


def concat_bands5_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                           fmax_hz: float = DEFAULT_FMAX,
                           time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """(n, 5 * n_blocks*30): concat_rawds coarsened from 15 bands to 5.

    SAME BUILDER, DIFFERENT EDGES. This is concat_rawds_features with
    FREQ_BANDS_5_TO_400HZ, which matters for two reasons. It averages the ORIGINAL
    frequency bins rather than averaging the 15 pre-averaged bands, so a wide band is
    weighted by the number of bins it actually contains instead of giving a 3 Hz
    sub-band the same say as a 40 Hz one. And every 5-band edge lands on a 15-band
    edge, so the two feature sets are nested and any difference between them is the
    resolution and nothing else.

    Why five and why these edges is argued at FREQ_BANDS_5_TO_400HZ; the short version
    is that it is indistinguishable from all 15 bands on anatomical coherence at a
    third of the features, while four bands is measurably worse.
    """
    return concat_rawds_features(X_concat, n_blocks=n_blocks,
                                 freq_band_edges=FREQ_BANDS_5_TO_400HZ,
                                 fmax_hz=fmax_hz, time_bins_out=time_bins_out)


def concat_hfa_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                        fmax_hz: float = DEFAULT_FMAX,
                        time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """(n, 1 x n_blocks*30): 70-150 Hz mean on the SAME 30-bin grid as the band sets.

    NOT concat_hg. concat_hg is the same band at the cube's full 300 bins (1 x 900) and
    stays exactly as it is, with every run ever fitted on it. This one exists so that
    hfa / bands2 / bands5 / bands15 differ in FREQUENCY RESOLUTION ONLY - one shared time
    grid, 90 / 180 / 450 / 1350 features - which is the comparison those four are for
    (2026-10-13, Lora). The time axis is the anti-aliased resize in
    lf_features.downsample_ersp_to_bands, the same one stage-04 pooling uses, so any
    bin count is available: the time-bin sweep is this builder at time_bins_out =
    300 / 200 / 150 / 100 / 30 / 10.
    """
    return concat_rawds_features(X_concat, n_blocks=n_blocks,
                                 freq_band_edges=FREQ_BAND_HFA,
                                 fmax_hz=fmax_hz, time_bins_out=time_bins_out)


def concat_bands15_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                            fmax_hz: float = DEFAULT_FMAX,
                            time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """(n, 15 x n_blocks*30): the 15 canonical bands - concat_rawds under the name the
    four-set comparison uses. Identical features, byte for byte; the name is the only
    difference, and concat_rawds keeps resolving so existing runs are untouched."""
    return concat_rawds_features(X_concat, n_blocks=n_blocks,
                                 freq_band_edges=FREQ_BANDS_15_TO_400HZ,
                                 fmax_hz=fmax_hz, time_bins_out=time_bins_out)


def concat_bands2_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                           fmax_hz: float = DEFAULT_FMAX,
                           time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """(n, 2 x n_blocks*30): low gamma 30-50 Hz and HFA 70-150 Hz, nothing else.

    The gamma band stops at 50, not at the 5-band set's 70, because 50-70 Hz is the
    stretch that set already calls the least informative (eta2 0.11-0.14, bottom two of
    fifteen) and Lora wanted it out rather than averaged in (2026-10-13).

    30-50 is an exact 15-band bin. 70-150 is NOT: it splits the 130-170 bin, so this
    set is not nested inside bands15 the way bands5 is - it matches concat_hg's band
    instead, which is the point of comparison that was wanted. 70-170 would nest.
    """
    return concat_rawds_features(X_concat, n_blocks=n_blocks,
                                 freq_band_edges=FREQ_BANDS_2,
                                 fmax_hz=fmax_hz, time_bins_out=time_bins_out)


def concat_bands5z_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                            fmax_hz: float = DEFAULT_FMAX,
                            time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """concat_bands5 with each band z-scored to equal weight across the cohort.

    WHAT THIS FIXES. Euclidean distance has no idea that 1/f exists. In concat_rawds the
    four lowest of fifteen bands hold 55% of the total sum of squares, and in
    concat_bands5 the 1-20 Hz band alone holds 44%, so k-means spends most of its budget
    on low-frequency power whether or not that is where the structure is. Measured: the
    partition follows 8-13 / 13-20 / 4-8 Hz when the features are raw, and 270-320 /
    170-220 / 220-270 Hz once the bands are equalised.

    HOW BIG THE EFFECT IS. Raw against z-scored gives ARI 0.37 on the same electrodes at
    the same K - a LARGER change than swapping the algorithm (k-means against Ward and
    convex NMF agree at 0.25-0.36). Normalisation is not a detail here; it is the biggest
    single lever in the feature definition, which is why it gets its own feature set
    rather than a flag on another one.

    ONE MEAN AND ONE SD PER BAND, over every electrode, condition and time bin - a
    COHORT-LEVEL transform, so it is deterministic given the cohort and identical for
    every electrode. Per-electrode z-scoring would be a different thing entirely: it
    would erase how strongly a contact responds, which is a large part of what
    distinguishes the clusters.

    THE UNITS ARE NO LONGER dB. Values are standard deviations within a band, so a
    centroid heatmap of this feature set must not be read against a dB scale bar.
    """
    X = concat_bands5_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                               time_bins_out=time_bins_out).astype(np.float64)
    n_cols = n_blocks * time_bins_out
    n_bands = X.shape[1] // n_cols
    for b in range(n_bands):
        sl = slice(b * n_cols, (b + 1) * n_cols)
        blk = X[:, sl]
        X[:, sl] = (blk - blk.mean()) / max(blk.std(), 1e-12)
    return X.astype(np.float32)


def concat_bands15z_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                             fmax_hz: float = DEFAULT_FMAX,
                             time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """concat_bands15 with each band z-scored to equal weight across the cohort (2026-11-02).

    The concat_bands5z recipe on the fifteen bands, built because the paper's 15-band
    partition is owned by the low frequencies: 1-13 Hz carries 42 % of a typical
    electrode's squared norm and 70-170 Hz 12 %, so an auditory high-gamma response is a
    few per cent of the vector the fit sees. ONE mean and ONE sd per band, over every
    electrode, condition and time bin - a cohort-level transform, identical for every
    electrode, so how strongly a contact responds within a band is kept and only the
    bands' dB scales are equalised. Units are standard deviations within a band, not dB:
    read a centroid of this set through the dB means of its members, never a dB bar.
    """
    X = concat_bands15_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                time_bins_out=time_bins_out).astype(np.float64)
    n_cols = n_blocks * time_bins_out
    for b in range(X.shape[1] // n_cols):
        sl = slice(b * n_cols, (b + 1) * n_cols)
        blk = X[:, sl]
        X[:, sl] = (blk - blk.mean()) / max(blk.std(), 1e-12)
    return X.astype(np.float32)


def concat_bands15s_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                             fmax_hz: float = DEFAULT_FMAX,
                             time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """concat_bands15 as per-band SHAPE within each electrode (2026-11-02).

    For every electrode e and band b the 3 x 30 course v is divided by
    sqrt(rms(v)^2 + m_b^2), m_b being the cohort median of rms(v) over electrodes in that
    band. A band that responds (rms well above m_b) ends near unit size whatever its dB
    scale, so high gamma and low frequencies get the same vote; a flat band (rms well
    below m_b) stays small instead of being blown up to noise, which a plain division
    would do. The floor is the one choice in the recipe: m_b is the band's typical
    modulation in this cohort, so "responds" means "more than the typical electrode does
    in this band". Erased, by design: how strongly a contact responds in one band
    RELATIVE to its other bands. The fit's unit norm per electrode then follows.
    """
    X = concat_bands15_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                time_bins_out=time_bins_out).astype(np.float64)
    n_cols = n_blocks * time_bins_out
    for b in range(X.shape[1] // n_cols):
        sl = slice(b * n_cols, (b + 1) * n_cols)
        rms = np.sqrt((X[:, sl] ** 2).mean(1, keepdims=True))
        m_b = max(float(np.median(rms)), 1e-12)
        X[:, sl] = X[:, sl] / np.sqrt(rms ** 2 + m_b ** 2)
    return X.astype(np.float32)


def concat_bands15t_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                             fmax_hz: float = DEFAULT_FMAX,
                             time_bins_out: int = DEFAULT_DS_TIME_BINS,
                             thr: float = 1.0, min_neighbours: int = 2) -> np.ndarray:
    """concat_bands15 as a TERNARY map, +1 / 0 / -1 per cell, on the z-scored bands (2026-11-02).

    Each cell of the 15 x 30 x 3 grid is +1 (rise) or -1 (fall) when its concat_bands15z
    value lies at least `thr` cohort standard deviations of that band from the band's mean,
    else 0; a cell then keeps its sign only if at least `min_neighbours` of its eight
    neighbours in the band x time plane of the same condition carry the same sign, which
    removes isolated flicker. Thresholding the z-scored values rather than dB is what makes
    the map comparable across frequencies: at thr 1 the active cells spread over the band
    groups in proportion to their number of bands (1-13 Hz 24 %, 70-170 Hz 20 %,
    170-400 Hz 30 %), where a 1 dB cut is nearly all low frequency. Measured on v17 at
    thr 1, min_neighbours 2: median 247 active cells per electrode, 5th percentile 95, no
    empty row. Amplitude is gone entirely; AREA is not - a broad sustained block still
    outweighs a small blob by its cell count. A feature is -1, 0 or 1: read a centroid as
    an agreement map (share of members with +1 minus share with -1), never on a dB bar.
    """
    Z = concat_bands15z_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                 time_bins_out=time_bins_out).astype(np.float64)
    n = len(Z)
    nb = Z.shape[1] // (n_blocks * time_bins_out)
    Z4 = Z.reshape(n, nb, n_blocks, time_bins_out)          # band-major: band, cond, time
    T = np.sign(Z4) * (np.abs(Z4) >= thr)
    if min_neighbours > 0:
        cnt = np.zeros(T.shape, int)
        for db in (-1, 0, 1):
            for dt in (-1, 0, 1):
                if db == 0 and dt == 0:
                    continue
                sh = np.zeros_like(T)
                bs, be = max(db, 0), nb + min(db, 0)
                ts, te = max(dt, 0), time_bins_out + min(dt, 0)
                sh[:, bs:be, :, ts:te] = T[:, bs - db:be - db, :, ts - dt:te - dt]
                cnt += (sh == T) & (T != 0)
        T = T * (cnt >= min_neighbours)
    return T.reshape(n, -1).astype(np.float32)


def concat_bands15n_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                             fmax_hz: float = DEFAULT_FMAX,
                             time_bins_out: int = DEFAULT_DS_TIME_BINS,
                             noise_path=None) -> np.ndarray:
    """concat_bands15 with each band centred and divided by its split-half NOISE sd across the
    cohort (2026-11-20): noise normalisation, the reliability-weighted set.

    Where concat_bands15z divides a band by its TOTAL sd (signal + noise, so every band gets
    the same weight) this divides by the sd of the measurement noise alone, estimated from the
    two half-cubes of every cohort electrode (ERSP_halves: odd / even trials):
        var_noise(full mean) = var(half1 - half2) / 4   over all electrodes, conditions, bins,
    one number per band, written by band_reliability.py to <cache>/band_noise.json together
    with the split-half r and the signal / noise ratio it implies. A feature is then in
    units of its band's noise sd, so a band's share of a squared Euclidean distance is
    1 + SNR_b: a band without reproducible task structure contributes one unit of noise,
    a band whose values repeat across halves contributes in proportion to how much. The
    weight is measured, not chosen - the bands that carry the clustering are whichever
    ones the halves agree on (Walther et al. 2016, multivariate noise normalisation).
    Read a centroid of this set through the dB means of its members, never on a dB bar.
    """
    import json
    if noise_path is None:
        noise_path = Path(DEFAULT_CONCAT_CACHE) / "band_noise.json"
    meta = json.load(open(noise_path))
    sd = np.asarray(meta["noise_sd_db"], dtype=np.float64)
    X = concat_bands15_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                time_bins_out=time_bins_out).astype(np.float64)
    n_cols = n_blocks * time_bins_out
    nb = X.shape[1] // n_cols
    if sd.size != nb:
        raise ValueError(f"{noise_path}: {sd.size} bands, the features have {nb}")
    for b in range(nb):
        sl = slice(b * n_cols, (b + 1) * n_cols)
        blk = X[:, sl]
        X[:, sl] = (blk - blk.mean()) / max(float(sd[b]), 1e-12)
    return X.astype(np.float32)


# ---- the scaling grid (2026-11-20) -----------------------------------------------------------
# Three per-band transforms of a band set, each a cohort-level or per-electrode rule, so that
# 15 bands / 5 bands / HFA can be compared at the same scaling:
#   z      (band - mean) / sd over the cohort            equal weight per band
#   s      band / sqrt(rms^2 + m_b^2) per electrode      per-band shape, floor m_b (bands15s recipe)
#   n      (band - mean) / noise sd of the band          weight 1 + SNR per band (band_noise.json)
#   nu     n, then each electrode's vector to unit length  shape of the noise-weighted map
# On the halves of v17 (K = 7 k-means, ARI between the two halves of every electrode): raw 0.35,
# z 0.45, s 0.55, n 0.46, nu 0.53; gated to electrodes with split-half r >= 0.4: 0.55 / 0.62 /
# 0.65 / 0.62 / 0.68. For the one-band HFA set z and n are a scalar on raw and give the same
# partition, so only hfa and hfas exist.

def _bands_shape(X, n_cols):
    X = X.astype(np.float64).copy()
    for b in range(X.shape[1] // n_cols):
        sl = slice(b * n_cols, (b + 1) * n_cols)
        rms = np.sqrt((X[:, sl] ** 2).mean(1, keepdims=True))
        m_b = max(float(np.median(rms)), 1e-12)
        X[:, sl] = X[:, sl] / np.sqrt(rms ** 2 + m_b ** 2)
    return X.astype(np.float32)


def _bands_noise(X, n_cols, noise_path, key):
    import json
    if noise_path is None:
        noise_path = Path(DEFAULT_CONCAT_CACHE) / "band_noise.json"
    meta = json.load(open(noise_path))
    if key not in meta:
        raise KeyError(f"{noise_path} has no {key!r}: run band_reliability.py on this cache (it writes the "
                       f"15-band, 5-band and HFA noise sd since 2026-11-20)")
    sd = np.asarray(meta[key], dtype=np.float64)
    X = X.astype(np.float64).copy()
    nb = X.shape[1] // n_cols
    if sd.size != nb:
        raise ValueError(f"{noise_path}[{key}]: {sd.size} bands, the features have {nb}")
    for b in range(nb):
        sl = slice(b * n_cols, (b + 1) * n_cols)
        blk = X[:, sl]
        X[:, sl] = (blk - blk.mean()) / max(float(sd[b]), 1e-12)
    return X.astype(np.float32)


def _unit_rows(X):
    X = X.astype(np.float64)
    return (X / np.maximum(np.sqrt((X ** 2).sum(1, keepdims=True)), 1e-12)).astype(np.float32)


def concat_bands15nu_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                              fmax_hz: float = DEFAULT_FMAX,
                              time_bins_out: int = DEFAULT_DS_TIME_BINS,
                              noise_path=None) -> np.ndarray:
    """concat_bands15n, then every electrode's 1350-vector scaled to unit length (2026-11-20):
    the SHAPE of the noise-weighted map. Amplitude across the whole map is gone (a strong and a
    weak electrode with the same pattern coincide); the relative size of the bands, in noise
    units, is kept. Best scheme on the v17 halves (ARI 0.53, gated 0.68)."""
    return _unit_rows(concat_bands15n_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                               time_bins_out=time_bins_out, noise_path=noise_path))


def concat_bands5s_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                            fmax_hz: float = DEFAULT_FMAX,
                            time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """concat_bands5 as per-band shape within each electrode: the concat_bands15s recipe on the
    five bands (2026-11-20)."""
    return _bands_shape(concat_bands5_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                               time_bins_out=time_bins_out), n_blocks * time_bins_out)


def concat_bands5n_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                            fmax_hz: float = DEFAULT_FMAX,
                            time_bins_out: int = DEFAULT_DS_TIME_BINS,
                            noise_path=None) -> np.ndarray:
    """concat_bands5 with each band centred and divided by its split-half noise sd across the
    cohort (2026-11-20): the concat_bands15n recipe on the five bands. The noise sd is the
    5-band one (band_noise.json 'bands5_noise_sd_db'), measured on the 5-band features, not
    derived from the 15-band values."""
    return _bands_noise(concat_bands5_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                               time_bins_out=time_bins_out),
                        n_blocks * time_bins_out, noise_path, "bands5_noise_sd_db")


def concat_bands5nu_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                             fmax_hz: float = DEFAULT_FMAX,
                             time_bins_out: int = DEFAULT_DS_TIME_BINS,
                             noise_path=None) -> np.ndarray:
    """concat_bands5n, then unit length per electrode (2026-11-20)."""
    return _unit_rows(concat_bands5n_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                              time_bins_out=time_bins_out, noise_path=noise_path))


def concat_hfas_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                         fmax_hz: float = DEFAULT_FMAX,
                         time_bins_out: int = DEFAULT_DS_TIME_BINS) -> np.ndarray:
    """concat_hfa as shape: the one band divided by sqrt(rms^2 + m^2) per electrode, m the cohort
    median rms (2026-11-20). z-scoring or noise-dividing a single band is a scalar on concat_hfa
    and changes no partition, so this is the only second HFA set."""
    return _bands_shape(concat_hfa_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                            time_bins_out=time_bins_out), n_blocks * time_bins_out)


# ---- the 2D shape sets (2026-11-21, Lora: the shape of activity across bands AND time, without blob
# features). Both start from concat_bands15n and treat each condition's 15 x 30 block as an image.
# Their per-feature noise sd comes from band_noise.json (keys dct_noise_sd / grad_noise_sd, written by
# band_reliability.py from the same halves), so the weight of every coefficient or channel is
# measured (1 + SNR), as the bands of concat_bands15n are.
DCT_BLOCK = (6, 10)       # band-frequencies x time-frequencies kept per condition. Measured on v18's
                          # halves: split-half r 0.65-0.82 inside the block, ~0.03 outside it; the block
                          # holds 96 % of the r-weighted signal energy in 13 % of the coefficients.
GRAD_SIGMA = (0.7, 1.5)   # Gaussian smoothing in (bands, bins) before the derivatives. Without it the
                          # derivative channels' split-half r is 0.12 (d/dt) / 0.26 (d/df) on v18; with
                          # it 0.42 / 0.43, the smoothed map itself 0.62 (the raw map 0.47).


def _bands15n_cube(X_concat, *, n_blocks, fmax_hz, time_bins_out, noise_path):
    """concat_bands15n as (n, 15 bands, n_blocks conditions, time_bins_out): the image per condition."""
    F = concat_bands15n_features(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz,
                                 time_bins_out=time_bins_out, noise_path=noise_path).astype(np.float64)
    return F.reshape(len(F), -1, n_blocks, time_bins_out)


def _noise_entry(noise_path, key, shape, check=None):
    """A noise table of band_noise.json as an array of `shape`; `check` = settings it was measured for."""
    import json
    if noise_path is None:
        noise_path = Path(DEFAULT_CONCAT_CACHE) / "band_noise.json"
    meta = json.load(open(noise_path))
    if key not in meta:
        raise KeyError(f"{noise_path} has no {key!r}: run band_reliability.py on this cache (it writes the "
                       f"2D sets' noise tables since 2026-11-21)")
    for k, want in (check or {}).items():
        if [float(v) for v in meta.get(k, [])] != [float(v) for v in want]:
            raise ValueError(f"{noise_path}[{k}] = {meta.get(k)} was measured for another setting than "
                             f"{list(want)}: rerun band_reliability.py")
    sd = np.asarray(meta[key], dtype=np.float64).reshape(shape)
    return np.maximum(sd, 1e-12)


def concat_bands15dct_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                               fmax_hz: float = DEFAULT_FMAX,
                               time_bins_out: int = DEFAULT_DS_TIME_BINS,
                               noise_path=None) -> np.ndarray:
    """concat_bands15n with each condition's 15 x 30 image replaced by the DCT_BLOCK low-order
    coefficients of its orthonormal 2D cosine transform, each coefficient divided by its own
    split-half noise sd (2026-11-21).

    The low cosines are where a blob lives - its position, its extent along time and along
    frequency, its tilt - and the discarded coefficients are the pixel noise (v18: r 0.03).
    The transform is orthonormal, so the Euclidean distance between two electrodes is the
    distance between their low-passed images: a k-means here is a k-means on the smoothed map,
    in a basis that nearly decorrelates smooth noise, so dividing by the per-coefficient noise sd
    is the diagonal noise normalisation that the correlated-features critique asks for.
    Layout: band-frequency, condition, time-frequency (concat_feature_names)."""
    from scipy.fft import dctn
    kf, kt = DCT_BLOCK
    C = _bands15n_cube(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz, time_bins_out=time_bins_out,
                       noise_path=noise_path)
    D = dctn(C, axes=(1, 3), norm="ortho")[:, :kf, :, :kt]
    sd = _noise_entry(noise_path, "dct_noise_sd", (kf, kt), check={"dct_block": DCT_BLOCK})
    D = D / sd[None, :, None, :]
    return D.reshape(len(D), -1).astype(np.float32)


def concat_bands15grad_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                                fmax_hz: float = DEFAULT_FMAX,
                                time_bins_out: int = DEFAULT_DS_TIME_BINS,
                                noise_path=None) -> np.ndarray:
    """concat_bands15n smoothed with a Gaussian of GRAD_SIGMA per condition image, then three
    channels - the smoothed map, its derivative along time, its derivative along frequency - each
    channel's bands divided by their split-half noise sd (2026-11-21).

    The derivatives carry where a response rises and falls and whether it leans across bands,
    which the map's pixels only hold implicitly; smoothing first is what makes them repeat
    across halves. The per-channel noise sd keeps a channel that does not repeat from outvoting
    one that does. Layout: channel (map, dt, df), band, condition, time - three times the
    concat_bands15 columns (concat_feature_names)."""
    from scipy.ndimage import gaussian_filter
    C = _bands15n_cube(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz, time_bins_out=time_bins_out,
                       noise_path=noise_path)
    S = gaussian_filter(C, sigma=(0.0, GRAD_SIGMA[0], 0.0, GRAD_SIGMA[1]), mode="nearest")
    chans = [S, np.gradient(S, axis=3), np.gradient(S, axis=1)]
    sd = _noise_entry(noise_path, "grad_noise_sd", (3, C.shape[1]), check={"grad_sigma": GRAD_SIGMA})
    out = [ch / sd[i][None, :, None, None] for i, ch in enumerate(chans)]
    return np.concatenate([ch.reshape(len(ch), -1) for ch in out], axis=1).astype(np.float32)


# ---- the moments set (2026-11-21): "how big, how tall, how sloped", wherever it is -----------------
MOM_TAU = 1.0          # activity counts above this many noise sd (on the smoothed noise-normalised map)
MOM_PRIOR = 1.0        # one pixel's worth of activity spread evenly over the cell: an empty cell gives the
                       # cell's centre, its uniform spread (0.29) and zero tilt instead of noise
MOM_PHASE_SPLIT = 15   # of the 30 bins: 0-14 = stimulus phase, 15-29 = response phase (cfg.proportions 0/.5/.5)
MOM_STATS = ("mass", "t", "f", "sd_t", "sd_f", "tilt")


def moments_image(S):
    """S (N, n_bands, n_time) smoothed noise-normalised images -> (N, 2 phases, 2 signs, 6 stats).

    Per phase and sign the weights are max(+/-x - MOM_TAU, 0) plus the uniform prior; the stats are
    log1p(mass), the activity-weighted centre in time and frequency (0-1 within the phase / the
    band axis), the weighted sd along time and along frequency (0.29 = uniform), and the weighted
    correlation of time and frequency (the tilt, -1..1). No connected components anywhere."""
    N, nb, nt = S.shape
    f = ((np.arange(nb) + 0.5) / nb)[None, :, None]
    out = np.zeros((N, 2, 2, len(MOM_STATS)), dtype=np.float64)
    for ph in range(2):
        sl = slice(ph * MOM_PHASE_SPLIT, (ph + 1) * MOM_PHASE_SPLIT) if ph == 0 else slice(MOM_PHASE_SPLIT, nt)
        ntp = sl.stop - sl.start
        t = ((np.arange(ntp) + 0.5) / ntp)[None, None, :]
        for si, sign in enumerate((1.0, -1.0)):
            w = np.maximum(sign * S[:, :, sl] - MOM_TAU, 0.0) + MOM_PRIOR / (nb * ntp)
            m = w.sum(axis=(1, 2))
            tb = (w * t).sum(axis=(1, 2)) / m
            fb = (w * f).sum(axis=(1, 2)) / m
            dt = t - tb[:, None, None]
            df = f - fb[:, None, None]
            vt = (w * dt * dt).sum(axis=(1, 2)) / m
            vf = (w * df * df).sum(axis=(1, 2)) / m
            cv = (w * dt * df).sum(axis=(1, 2)) / m
            out[:, ph, si, 0] = np.log1p(m - MOM_PRIOR)
            out[:, ph, si, 1] = tb
            out[:, ph, si, 2] = fb
            out[:, ph, si, 3] = np.sqrt(vt)
            out[:, ph, si, 4] = np.sqrt(vf)
            out[:, ph, si, 5] = cv / np.sqrt(np.maximum(vt * vf, 1e-12))
    return out


def concat_bands15mom_features(X_concat: np.ndarray, *, n_blocks: int = 3,
                               fmax_hz: float = DEFAULT_FMAX,
                               time_bins_out: int = DEFAULT_DS_TIME_BINS,
                               noise_path=None) -> np.ndarray:
    """concat_bands15n smoothed (GRAD_SIGMA), then per condition, per phase (stimulus / response
    half) and per sign (increases / decreases) the six moments of moments_image, each divided by
    its split-half noise sd (2026-11-21): 3 x 2 x 2 x 6 = 72 features.

    This is the set that answers "how big, how tall, how sloped" as numbers that do not depend on
    where the activity sits inside the phase: a wide late rise and a wide early rise share their
    size and tilt and differ in their centre. What it gives up is the pixel layout - two maps with
    the same moments but different fine structure are the same electrode here - which is why it
    is judged beside the pixel, DCT and gradient sets and not instead of them."""
    from scipy.ndimage import gaussian_filter
    C = _bands15n_cube(X_concat, n_blocks=n_blocks, fmax_hz=fmax_hz, time_bins_out=time_bins_out,
                       noise_path=noise_path)
    S = gaussian_filter(C, sigma=(0.0, GRAD_SIGMA[0], 0.0, GRAD_SIGMA[1]), mode="nearest")
    M = np.stack([moments_image(S[:, :, c, :]) for c in range(S.shape[2])], axis=1)      # (n, cond, ph, sign, stat)
    sd = _noise_entry(noise_path, "mom_noise_sd", (2, 2, len(MOM_STATS)),
                      check={"mom_params": (MOM_TAU, MOM_PRIOR, MOM_PHASE_SPLIT), "grad_sigma": GRAD_SIGMA})
    M = M / sd[None, None, :, :, :]
    return M.reshape(len(M), -1).astype(np.float32)


def concat_raw_features(X_concat: np.ndarray) -> np.ndarray:
    """(n, n_freq * 3*n_time): full-resolution flatten. Very high-dimensional —
    the per-condition `raw` track already scores worst on silhouette; kept as the
    curse-of-dimensionality baseline."""
    return X_concat.reshape(X_concat.shape[0], -1).astype(np.float32)


def concat_feature_names(kind: str, *, n_blocks: int = 3,
                         conditions: Sequence[str] = DEFAULT_CONDITIONS,
                         n_time_block: int = 300,
                         n_time_ds: int = DEFAULT_DS_TIME_BINS) -> List[str]:
    """Human-readable column names, e.g. 'audio|70-150Hz|t012'."""
    conds = list(conditions)[:n_blocks]
    if kind in ("concat_hg", "concat_hg_all"):
        # concat_hg_all is the SAME representation on the ungated electrode set, so the
        # columns are identical and every downstream reshape keeps working.
        return [f"{c}|hg|t{t:03d}" for c in conds for t in range(n_time_block)]
    # the HFA time-bin sweep: concat_hfa<N> is concat_hfa at N bins, and the bin count has
    # to come out of the NAME. 240 and 241 call this as concat_feature_names(fs) with no
    # other argument, so without this the schema they save would claim 30 bins while
    # X_train has N of them, and run_decomposition's schema assert fires on the mismatch.
    _m = re.fullmatch(r"concat_hfa(\d+)", str(kind))
    if _m:
        kind, n_time_ds = "concat_hfa", int(_m.group(1))
    if kind in ("concat_rawds", "concat_bands5", "concat_bands5z", "concat_bands15",
                "concat_bands2", "concat_hfa", "concat_bands15z", "concat_bands15s",
                "concat_bands15t", "concat_bands15n", "concat_bands15nu",
                "concat_bands5s", "concat_bands5n", "concat_bands5nu", "concat_hfas"):
        # bands5z is bands5 rescaled, bands15 is rawds renamed and bands15z / bands15s are
        # bands15 rescaled, so in every case the columns are identical to what they stand
        # in for and every reshape, grid and centroid renderer downstream keeps working
        edges = {"concat_bands5": FREQ_BANDS_5_TO_400HZ,
                 "concat_bands5z": FREQ_BANDS_5_TO_400HZ,
                 "concat_bands5s": FREQ_BANDS_5_TO_400HZ,
                 "concat_bands5n": FREQ_BANDS_5_TO_400HZ,
                 "concat_bands5nu": FREQ_BANDS_5_TO_400HZ,
                 "concat_bands2": FREQ_BANDS_2,
                 "concat_hfa": FREQ_BAND_HFA,
                 "concat_hfas": FREQ_BAND_HFA}.get(kind, FREQ_BANDS_15_TO_400HZ)
        bands = [f"{int(lo)}-{int(hi)}" for lo, hi in edges]
        return [f"{c}|{b}Hz|t{t:02d}" for b in bands for c in conds
                for t in range(n_time_ds)]
    if kind == "concat_bands15dct":
        kf, kt = DCT_BLOCK
        return [f"{c}|dctF{i:02d}|dctT{j:02d}" for i in range(kf) for c in conds for j in range(kt)]
    if kind == "concat_bands15grad":
        bands = [f"{int(lo)}-{int(hi)}" for lo, hi in FREQ_BANDS_15_TO_400HZ]
        return [f"{c}|{b}Hz|{ch}|t{t:02d}" for ch in ("map", "dt", "df") for b in bands for c in conds
                for t in range(n_time_ds)]
    if kind == "concat_bands15mom":
        return [f"{c}|{ph}|{sg}|{st}" for c in conds for ph in ("stim", "resp") for sg in ("pos", "neg") for st in MOM_STATS]
    if kind == "concat_raw":
        return [f"{c}|f{f:03d}|t{t:03d}" for f in range(103) for c in conds
                for t in range(n_time_block)]
    raise ValueError(f"unknown kind {kind!r}")
