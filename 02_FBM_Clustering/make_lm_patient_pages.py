#!/usr/bin/env python3
"""
make_lm_patient_pages.py - one shareable page per patient: <site>/lm_visualizer/<patient>/

    python make_lm_patient_pages.py                   # plan: the joins, the counts, what would be written
    python make_lm_patient_pages.py --write           # write into ~/lorafanda.github.io/lm_visualizer/
    ... --patients PAT_3975 EL046                     # only these patients' files (the list page is always rewritten)
    ... --probability membership|heldout|consensus    # the number the page shows under the ERSP (default membership)
    ... --own-brain                                   # also each patient's own pial surface, decimated (OWN BRAIN below)
    ... --site DIR                                    # another site folder (default ~/lorafanda.github.io, or LF_SITE_DIR)
    ... --prune                                       # with --write: remove the pages of patients no longer built
    ... --space-only                                  # only the 3D loading space (THE 3D LOADING SPACE below), in seconds
    ... --keep-cohort                                 # the cohort and the K the pages on the site were built on (KEEP THE COHORT below)

WHAT THE PAGE IS (Lora, 2026-11-17). lorafanda.github.io/lm_visualizer/PAT_3975/ shows one patient and
nothing else: the glass brain (fsaverage, or the patient's own reconstruction as a switch) with that
patient's contacts coloured by the response type the clustering gave them. A click on a contact shows its
ERSP (audio | picture | reading, each block labelled, stimulus and response marked) and, under it, the
most likely type of that contact with the number chosen by --probability.

EVERY PATIENT OF THE ERSP TREE HAS A PAGE (Lora, 2026-11-17), in the clustering or not. A patient with
no 250 reconstruction gets the brain without electrodes and its contacts as a list, shaft by shaft. A
contact the clustering did not take still gets a type, by PROJECTION (below).

SEVERAL CLASSIFIERS, ONE SWITCH (Lora, 2026-11-18: "update the classifier as the z scored cnmf one and
also the shape one ... switch between all of them to see what looks best"). SOLUTIONS below lists the
clustering solutions a page carries, all convex NMF on the same cohort: the 15 bands (REF, the paper's
main solution), the 15 bands z-scored per band, the 15 bands as per-band shape and, since 2026-11-20
("all the algorithm options with cNMF ... also in the per patient view"), the 15 bands as a ternary map,
5 bands, 2 bands and HFA - every convex NMF solution of the cohort, each at its own K. The page opens on
DEFAULT and switches with one click (?c=15 / 15z / 15s in the address). Only REF has type names
(TYPE_NAMES) and the paper's colours; every type of another solution is paired with ONE type of REF,
the pairing that keeps the most electrodes together (Hungarian), and takes that type's colour and
"~ its name" with the share of its electrodes REF puts there. A type left without a partner (a solution
with more types than REF) or whose partner holds less than SPACE_LIKE of its electrodes has no like: a
dark colour of SPACE_SPARE and no name. data/types.json carries, for every type
of every solution, the mean response of its members in dB on the 15-band grid: the thumbnail of the
legend, which is what a type IS when it has no name.

WHAT IT READS. Nothing in this repository is written.
  outputs/250_recon/fsaverage/activity_viz/review/     the LM review bundle (make_lm_review_bundle.py):
                                                       every contact, its status, its label and the NAME of
                                                       its ERSP file. The page fetches those ERSP files from
                                                       the activity-visualizer branch, where the bundle is
                                                       pushed; they are not copied.
  outputs/250_recon/fsaverage/coords/<pid>_contacts_fsaverage.csv   the positions, read here and not from
                                                       the review bundle, which keeps the positions of the
                                                       day it was built.
  each solution through 00_Paper2_Figures.load_run (METHOD x feature set; K from bsf_comparison/
  peak_k.json, K_VARIANT for a set without a row there): the type = the largest of the row-normalised
  loadings, and the run's components (components_by_k/C_k<K>.npy) for the projection.
  outputs/_dataset/<cache>/df_meta.parquet, params.json, X_3d.npy   why a contact with an ERSP has no type
                                                       (the gate), the gate's parameters, and the cubes of
                                                       the cohort's electrodes the gate removed.
  outputs/clustering/ungated_projection/<cache>/projection.csv   project_ungated.py, as a CHECK only: the
                                                       projection made here for REF must give its numbers.
  ../01_FBM_Analysis/outputs/<the cache's tree>/<pid>/LM/ERSP_matrix, ERSP_halves   the cubes of the patients
                                                       outside the cohort (and of a few cohort electrodes, as
                                                       a check of the chain).
  outputs/clustering/mmd/<cache>/<fset>/<method>/confusion_{halves,lopo}_electrodes.csv   held-out placement
  outputs/clustering/consensus/<cache>/<fset>/<method>/M_k<K>.npy                          consensus
  ~/lorafanda.github.io/cluster_visualizer_order.json  the figure order of REF's types (legend order)

THE THREE NUMBERS a clustered contact carries, one of which the page shows (--probability):
  membership   the contact's share of loading on each type (convex NMF; the seven shares sum to 1 and the
               type is the largest). The solution's own graded assignment.
  heldout      the share of the models fitted WITHOUT this contact's patient half that placed it in its
               type (confusion_halves; n fits per contact), and the type most of the others chose.
  consensus    the mean, over the members of each type, of the share of patient-resampled fits in which
               the contact and that member fell in the same cluster (M_k).
A solution that lacks the chosen number (no consensus sweep, say) shows membership.

THE PROJECTION: a type for a contact that was never in the clustering. The rule is project_ungated.py's
(the pipeline's held-out rule, lf_decompose.cv_rank_curve): the contact's features, in the solution's
feature set and at unit length, are fitted with the run's K components by non-negative least squares,
no refit. The loadings are normalised to sum to 1 as the run's are: the shares are the same quantity as
`membership`, the type is the largest, and r2 is the part of the contact's ERSP shape the K types explain.
  the features      every contact's RAW 15-band features come from lf_concat.concat_bands15_features. The
                    z-scored and the shape set are COHORT-LEVEL transforms of those (one mean and sd per
                    band; one median rms per band), and lf_concat computes the statistics from the matrix
                    it is handed - so a contact outside the cohort cannot go through those functions. The
                    statistics are taken here from REF's X_train, the cohort's raw features, and applied to
                    any contact (cohort_transform). Checked at every run: the transform of REF's X_train
                    must BE the other run's X_train, and each run's own electrodes, projected, must get
                    the run's own types (PROJ_AGREE of them). The ternary set is made from the z-scored one (ternary_transform,
                    lf_concat's rule). The sets of OWN_CUBE (5 bands, 2 bands, HFA) average the cube's own
                    frequency bins and cannot be made from the 15 bands: wherever a contact's cube is read,
                    its features under those sets are computed beside the 15 bands (raw_features: one row =
                    [15 bands | 5 bands | 2 bands | HFA]) and each solution takes its own columns
                    (solution_transform). The checks of the chain below then cover all of them.
  the cohort's electrodes the gate removed    their cubes from the cohort cache (X_3d.npy, mapped; a few
                                              run electrodes through the same path must give X_train).
  the patients outside the cohort             read from the ERSP tree and taken through the cohort's own
                                              steps: lf_dataset's contact rules (non-neural, microwire,
                                              grid, noisy shaft) and its activity gate with the cache's
                                              parameters. Checked at every run: a few cohort electrodes
                                              rebuilt from the tree must give the run's features, and a
                                              patient that is in the cache (EL031) the cache's gate.
A projected contact is COLOURED by its type only if nothing but its patient kept it out (`ok`: all three
conditions, through the gate, no contact rule). Otherwise it stays grey and the card gives the closest
type as a secondary line, next to the reason it was left out.

THE SIMILARITY (Lora, 2026-11-23: "an electrode that is 0.2 0.2 0.2 0.2 0.2 for K5 ... doesnt mean that they
belong to all strongly or belong to all weakly. you cant seperate that can you?" - then, of the two ways out,
"start with 2 and show me"). The shares say how a contact's response is SPLIT between the types and always sum
to 1: a contact that looks like no type and one that is a true mix can carry the same shares. Beside the shares
every record (clustered or projected) carries `s`, the SIMILARITY of the contact to each type taken on its own:
the cosine of its features - the solution's feature set, as the projection takes them - with each of the run's
components (similarity()). It runs from -1 to 1 and adds up to nothing: low everywhere = the contact looks like
no type. Measured on cohort v17 that day (15 bands / z-scored / shape): the median contact has 0.52 / 0.50 /
0.51 with its own type; of the contacts whose largest share is under 30 %, none has 0.3 or more with more than
four types, most with one or two. The patient pages do not show it; the 3D page plots it (its "position" switch).

KEEP THE COHORT (--keep-cohort). A plain run takes the CURRENT cache (the newest concat_source_v<N>, or
LF_CONCAT_CACHE) and the K of peak_k.json: after a new cohort the pages move to it, with its runs and its K. With
--keep-cohort the cache named in the page data on the site (data/index.json) is made the current one for this
run (LF_CONCAT_CACHE, lf_concat's own pin) and every solution keeps the K recorded there; a track whose newest
run on that cache is not the run of the page data stops the run. On 2026-11-23 cohort v18 and its K (ten 15-band
types) were current while the pages, online and local, were v17's: the similarity was added with this option.

WHAT IT WRITES, all inside <site>/lm_visualizer/:
  data/<pid>.json       the patient's contacts (name, shaft, position, label, status, ERSP file, and per
                        solution the type with its numbers or the projection, and the similarity `s`) and
                        a `meta` block (the solutions with their types, ERSP format, build stamps)
  data/index.json       the patients and the same `meta`
  data/types.json       the mean response of every type of every solution (the legend's thumbnails)
  data/ersp/<pid>/*.bin the ERSP files of a patient the review bundle does not have yet (same format as
                        the bundle's, from the same cubes); every other patient's are read from the bundle
  data/mesh/<pid>_{lh,rh}.gii   with --own-brain
  <pid>/index.html      the stub that makes the address lm_visualizer/<pid>/
  index.html            the list of patients
  data/space.json       the 3D loading space, all its page reads: per convex NMF solution of the cohort the
                        types, the anchors of the two layouts and the variance each keeps, and every typed or
                        projected contact of the page data with its shares and its similarities
  3dclusters/index.html the stub of the 3D page
The page's own code (patient.js, patient.css; space.js, space.css for the 3D page) lives in the site
repository and is not written here.

THE 3D LOADING SPACE (Lora, 2026-11-20: "visualize in 3d space the loading for each cluster of these
patients ... take the 6 stronger clusters and position them on the left right top bottom front and back of
a cube ... plot the 3d position of those electrodes based on how close they are to each cluster").
lm_visualizer/3dclusters/ shows every contact the pages give a type or a projection as ONE POINT: the mean
of the types' anchor points weighted by the contact's shares (they sum to 1). A solution has K types and a
picture has 3 axes, so every such view loses something; the two layouts below are computed here from the
run's full loadings (space_layouts) and written with the share of the loading variance each keeps:
  fit    all K types. The anchors are the corners of the loading simplex seen along the three principal
         axes of the loadings (PCA): no linear 3D view keeps more (59 / 61 / 60 % on 2026-11-20, 15 bands /
         z-scored / shape). The view is turned as a whole to face the cube's anchors, nothing else, so the
         two layouts can be compared point by point. What it costs: three axes hold about four types apart.
         In all three solutions four anchors lie far out (0.73-0.91 from the centre) and three near the
         centre (0.04-0.37) - the smallest types, the audio-stimulus and the sentence-stimulus one among
         them: their contacts are drawn in the middle whatever their share.
  cube   her layout: the six largest types on the six faces; opposite faces = the pairing, of the 15, that
         keeps the most variance (54 / 54 / 55 %). The smallest type has no face: its share pulls a point to
         the centre, and so does a share on both faces of a pair.
The points are read back from the page data on the site (data/<pid>.json), not rebuilt: the 3D page shows
the types and shares the patient pages show, and a click on a point finds its contact there. The step runs
at the end of every run; --space-only does it alone (the solutions' loadings and the page data are all it
needs) and touches no patient file.
EVERY CONVEX NMF SOLUTION (Lora, 2026-11-20: "all the algorithm options with cNMF in there too"). After the
pages' three classifiers the 3D page carries the others of SPACE_MORE (15 bands ternary, 5 bands, 2 bands,
HFA; each at its K of peak_k.json, K_VARIANT without a row there), which share the cohort's electrodes.
The pages do not carry them, so under those a point is a contact the pages have in the clustering, with its
row of that run; there is no projected contact. k-means and Ward have no place here: a hard partition has no
shares, every contact would sit on its type's anchor.
SHARE OR SIMILARITY (2026-11-23, THE SIMILARITY above). A point of data/space.json carries, after its K shares,
its K similarities (x 1000, signed) wherever the page data has them. The page's "position" switch places a
contact by them instead of the shares: the same anchors, sum_k similarity_k * anchor_k, a negative similarity
counted as 0. A contact that looks like no type then sits at the centre and one that looks like its type sits
far out, which the shares cannot tell apart. What no layout with anchors around a centre can do: a contact
that looks like two types on opposite sides still comes back to the middle ("3 types" and "circle" do not
cancel). Per solution `sim` holds what the two fixed views keep of the similarities' variance, and each type's
own share of it.

STALENESS. Each file records the review bundle's build time. The page compares it with the bundle it
actually reads; if they differ it takes the ERSP file names from the live bundle's contacts.json, so a
rebuilt review bundle can never pair a contact with another contact's ERSP. Types, projections and
positions are as of this script's run: re-run it after a new cohort, a new clustering run, a 250 run or
a 140 run of a patient outside the cohort.

OWN BRAIN. --own-brain reads <subject>/surf/{lh,rh}.pial of each patient (the subject folder is the one
250 used: the `mgz_used` column of outputs/250_recon/<pid>/glassbrain/coords/<pid>_contacts_tkrRAS.csv),
decimates each hemisphere to --own-faces triangles (pyvista) and writes GIfTI (nibabel); the contacts get
their native tkrRAS position from the same table. A run without --own-brain keeps the surfaces already on
the site (the page offers the switch wherever data/mesh/<pid>_lh.gii and _rh.gii exist) and only refreshes
the native positions; --own-brain rebuilds them (after a new reconstruction). 30 patients = 31 MB
(2026-11-17).
NOT ON THE PUBLIC SITE (Lora, 2026-11-17: "i dont want any identifiable information there"). These are
INDIVIDUAL BRAIN SURFACES and the site is public, so they are not published: data/mesh/ is kept out of
the site checkout and the pages that are pushed carry neither the switch nor the native positions (a
page gets both only where the two surface files lie in data/mesh/ when this script runs). For a local
look, build with --own-brain into another folder (--site), never into the site checkout.
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHOD = "cnmf"
# the classifiers a page switches between: (feature set, its key in the address ?c=, its label on the switch)
SOLUTIONS = [("concat_bands15", "15", "15 bands"),
             ("concat_bands15z", "15z", "z-scored"),
             ("concat_bands15s", "15s", "shape"),
             ("concat_bands15t", "15t", "ternary"),          # every convex NMF solution of the cohort (Lora, 2026-11-20:
             ("concat_bands5", "5", "5 bands"),              # "all the algorithm options with cNMF", then "also in the per
             ("concat_bands2", "2", "2 bands"),              # patient view"), each at its K of peak_k.json (K_VARIANT without
             ("concat_hfa", "hfa", "HFA")]                   # a row there)
OWN_CUBE = ("concat_bands5", "concat_bands2", "concat_hfa")   # feature sets that read the cube's frequency bins themselves: not made from the 15 bands
REF = "concat_bands15"          # the paper's main solution: its types carry the names and the colours
DEFAULT = "concat_bands15z"     # the one a page opens on (Lora, 2026-11-18)
K_VARIANT = 7                   # a set without a row in peak_k.json (00_paper2_figure6_mmd.py takes the variants at 7 too)
PROJ_AGREE = 0.97               # the proof of a solution's projection: at least this share of the run's own electrodes, projected, must get the
                                # run's type back, or the solution gets no projected types. 0.99 until 2026-11-20 (Lora: "lower the threshold"):
                                # 5 bands 98.9 %, 2 bands 98.2 %, HFA 97.4 % that day. The ones that differ are near-ties: the run's own top two
                                # shares lie a median 0.3-0.7 points apart there (5.9 at most) and the projected type is the run's second type
CEN_DB = 2.0                    # the type thumbnails: mean dB of the members, clipped at +-this
CONDS = ["audio", "picture", "reading"]
BRANCH = "activity-visualizer"                   # where the review bundle (the ERSP files) is pushed
PROBS = ("membership", "heldout", "consensus")
STATUS_WHY = {
    "bad": "bad channel, removed before the analysis",
    "wm_ref": "used in the white-matter reference, not analysed as data",
    "unknown": "outside the parcellation (label Unknown), dropped before the analysis",
    "not_recorded": "in the implantation table, not in the recording",
    "not_run": "this patient's recording was not run",
}
NOT_COHORT = "this patient is not in the clustering cohort"
RERUN = "its data was rerun after the clustering"


def norm_el(s) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(s)).upper()


def shaft_of(name: str) -> str:                   # make_lm_review_bundle.shaft_of / num_of
    return re.sub(r"[\s_-]*\d+$", "", str(name))


def num_of(name: str) -> int:
    m = re.search(r"(\d+)$", str(name))
    return int(m.group(1)) if m else 0


def load_p2():
    spec = importlib.util.spec_from_file_location("p2fig1", ROOT / "00_Paper2_Figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def site_dir(arg) -> Path:
    return Path(arg or os.environ.get("LF_SITE_DIR") or Path.home() / "lorafanda.github.io")


def r3(v, nd=3):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


# ---- what is read -----------------------------------------------------------------------
def load_review():
    rev = ROOT / "outputs" / "250_recon" / "fsaverage" / "activity_viz" / "review"
    man = json.loads((rev / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((rev / "contacts.json").read_text(encoding="utf-8"))
    pats = {p["patient"]: p for p in json.loads((rev / "patients.json").read_text(encoding="utf-8"))}
    by = {}
    for r in rows:
        by.setdefault(r["patient"], []).append(r)
    return man, by, pats


def load_coords() -> dict:
    out = {}
    for f in sorted(glob.glob(str(ROOT / "outputs" / "250_recon" / "fsaverage" / "coords" / "*_contacts_fsaverage.csv"))):
        if "ALL_PATIENTS" in os.path.basename(f):
            continue
        t = pd.read_csv(f)
        for p, n, h, x, y, z in zip(t["patient"], t["name"], t["hemi"], t["x"], t["y"], t["z"]):
            if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
                out[(str(p), norm_el(n))] = (float(x), float(y), float(z), str(h) if isinstance(h, str) else "")
    return out


def load_gate(cache: str) -> dict:
    """(patient, key) -> (conditions with a cube in the cohort cache, conditions that pass the gate)."""
    f = ROOT / "outputs" / "_dataset" / cache / "df_meta.parquet"
    if not f.exists():
        print(f"[warn] {f} missing: the page will not say why a contact has no type")
        return {}
    m = pd.read_parquet(f, columns=["patient_id", "electrode", "condition", "high_activity"])
    out = {}
    for (p, e), g in m.groupby(["patient_id", "electrode"], sort=False):
        out[(str(p), norm_el(e))] = (int(g["condition"].nunique()), int(g["high_activity"].sum()))
    return out


def load_heldout(cache: str, fset: str, keys: list, lab: np.ndarray):
    """Per run row: halves [hit, goes_to, goes_to_share, n] and the same for leave-one-patient-out; None where
    the table is missing or is not this run's."""
    d = ROOT / "outputs" / "clustering" / "mmd" / cache / fset / METHOD
    out = {}
    for tag, name in (("ho", "confusion_halves_electrodes.csv"), ("lo", "confusion_lopo_electrodes.csv")):
        f, out[tag] = d / name, None
        if not f.exists():
            print(f"   [warn] {fset}: {name} missing: no '{tag}' numbers")
            continue
        t = pd.read_csv(f)
        t["key"] = [(str(p), norm_el(e)) for p, e in zip(t["patient"], t["electrode"])]
        t = t.drop_duplicates("key").set_index("key").reindex(keys)
        if t["type"].isna().any() or not (t["type"].to_numpy(int) == lab).all():
            print(f"   [warn] {fset}: {name} holds other electrodes or types than the run (another fit): no '{tag}' numbers")
            continue
        out[tag] = [[r3(h), int(g), r3(s), int(n)] for h, g, s, n in
                    zip(t["hit_rate"], t["goes_to"], t["goes_to_share"], t["n_heldout"])]
    return out["ho"], out["lo"]


def load_consensus(cache: str, fset: str, K: int, meta: pd.DataFrame, lab: np.ndarray):
    """(n, K): mean consensus of each electrode with the members of each type (itself left out); None without
    the matrix AND the table that proves its rows are the run's."""
    d = ROOT / "outputs" / "clustering" / "consensus" / cache / fset / METHOD
    fm, fl = d / f"M_k{K:02d}.npy", d / f"consensus_labels_k{K:02d}.csv"
    if not fm.exists() or not fl.exists():
        print(f"   [warn] {fset}: {fm.name} or {fl.name} missing: no consensus numbers")
        return None
    cl = pd.read_csv(fl)
    if len(cl) != len(meta) or not ((cl["patient_id"].to_numpy() == meta["patient_id"].to_numpy()).all()
                                    and (cl["electrode"].to_numpy() == meta["electrode"].to_numpy()).all()):
        print(f"   [warn] {fset}: {fl.name} holds other rows than the run (another cohort): no consensus numbers")
        return None
    M = np.load(fm).astype(np.float32)
    np.fill_diagonal(M, np.nan)
    out = np.full((len(lab), K), np.nan, np.float32)
    for t in range(K):
        idx = np.flatnonzero(lab == t)
        if len(idx):
            out[:, t] = np.nanmean(M[:, idx], axis=1)
    return out


def figure_order(site: Path, fset: str, run_name: str, K: int) -> list:
    f = site / "cluster_visualizer_order.json"
    try:
        o = json.loads(f.read_text(encoding="utf-8"))["runs"][f"{METHOD}__{fset}__{run_name}"][str(K)]
        if sorted(o) == list(range(K)):
            return [int(v) for v in o]
    except Exception as e:                                   # the legend falls back on numeric order
        print(f"[warn] no figure order for this run in {f} ({type(e).__name__}): the legend is in numeric order")
    return list(range(K))


# ---- several solutions on one cohort -----------------------------------------------------------
def match_types(lab: np.ndarray, lab_ref: np.ndarray, K: int, K_ref: int) -> dict:
    """Each type of a solution paired with ONE type of the reference solution: the pairing that keeps the most
    electrodes together (Hungarian). {type: (reference type, share of the type's electrodes it holds)}."""
    from scipy.optimize import linear_sum_assignment
    tab = np.zeros((K, K_ref), int)
    np.add.at(tab, (lab, lab_ref), 1)
    r, c = linear_sum_assignment(-tab)
    return {int(i): (int(j), float(tab[i, j] / max(tab[i].sum(), 1))) for i, j in zip(r, c)}


def cohort_transform(fset: str, X15: np.ndarray, n_bands: int):
    """Raw 15-band features -> the feature set's, with the COHORT's statistics. lf_concat.<fset>_features takes
    those statistics from the matrix it is handed, so a contact outside the cohort cannot go through it: they are
    taken once from X15, the main run's X_train, and applied to any contact. None for a set not handled here."""
    nc = X15.shape[1] // n_bands
    sl = [slice(b * nc, (b + 1) * nc) for b in range(n_bands)]
    if fset == "concat_bands15":
        return lambda F: np.array(F, float)
    if fset == "concat_bands15z":                             # one mean and one sd per band, over the cohort
        mu = [float(X15[:, s].mean()) for s in sl]
        sd = [max(float(X15[:, s].std()), 1e-12) for s in sl]

        def tf(F):
            F = np.array(F, float)
            for s, m, d_ in zip(sl, mu, sd):
                F[:, s] = (F[:, s] - m) / d_
            return F
        return tf
    if fset == "concat_bands15s":                             # a band's course over sqrt(its rms^2 + the cohort's median rms^2)
        mb = [max(float(np.median(np.sqrt((X15[:, s] ** 2).mean(1)))), 1e-12) for s in sl]

        def tf(F):
            F = np.array(F, float)
            for s, m in zip(sl, mb):
                rms = np.sqrt((F[:, s] ** 2).mean(1, keepdims=True))
                F[:, s] = F[:, s] / np.sqrt(rms ** 2 + m ** 2)
            return F
        return tf
    return None


def pack_centroids(X15: np.ndarray, lab: np.ndarray, K: int) -> dict:
    """{type: base64 int8}: the mean of the members' raw 15-band features (dB), clipped at +-CEN_DB -> +-127."""
    out = {}
    for t in range(K):
        m = X15[lab == t].mean(0) if (lab == t).any() else np.zeros(X15.shape[1])
        q = np.clip(np.rint(m / CEN_DB * 127.0), -127, 127).astype(np.int8)
        out[str(t)] = base64.b64encode(q.tobytes()).decode("ascii")
    return out


# ---- the feature sets of the solutions, for a contact outside the clustering ---------------------
def ternary_transform(X15: np.ndarray, n_bands: int, thr: float = 1.0, min_neighbours: int = 2):
    """Raw 15-band features -> lf_concat.concat_bands15t_features, with the COHORT's z-score: a cell is +1 / -1
    where its z (cohort_transform's concat_bands15z, rounded to float32 as lf_concat hands it on) lies at least
    `thr` from the band's mean, and keeps its sign only with `min_neighbours` of its eight neighbours of the same
    sign in the band x time plane of its condition. thr and min_neighbours are lf_concat's defaults; the run's
    X_train says at every run whether they are the run's (the [projection] line)."""
    z, nc = cohort_transform("concat_bands15z", X15, n_bands), len(CONDS)

    def tf(F):
        Z = z(F).astype(np.float32).astype(np.float64)
        n, nt = len(Z), Z.shape[1] // (n_bands * nc)
        Z4 = Z.reshape(n, n_bands, nc, nt)                        # band-major: band, condition, time
        T = np.sign(Z4) * (np.abs(Z4) >= thr)
        if min_neighbours > 0:
            cnt = np.zeros(T.shape, int)
            for db in (-1, 0, 1):
                for dt in (-1, 0, 1):
                    if db == 0 and dt == 0:
                        continue
                    sh = np.zeros_like(T)
                    bs, be = max(db, 0), n_bands + min(db, 0)
                    ts, te = max(dt, 0), nt + min(dt, 0)
                    sh[:, bs:be, :, ts:te] = T[:, bs - db:be - db, :, ts - dt:te - dt]
                    cnt += (sh == T) & (T != 0)
            T = T * (cnt >= min_neighbours)
        return T.reshape(n, -1)
    return tf


def raw_features(CC, own: list, n15: int):
    """The function that turns concatenated cubes into one row of raw features per contact:
    [REF's 15 bands | the sets of `own` (name, number of features), each by its own lf_concat function], and the
    columns of each of those sets in that row. With `own` empty it is lf_concat.<REF>_features itself."""
    f15 = getattr(CC, f"{REF}_features")
    cols, a = {}, n15
    for name, width in own:
        cols[name] = slice(a, a + width)
        a += width
    if not own:
        return f15, cols
    fs = [getattr(CC, f"{name}_features") for name, _ in own]

    def feat(Xc, n_blocks=len(CONDS)):
        return np.hstack([np.asarray(f(Xc, n_blocks=n_blocks), float) for f in [f15] + fs])
    return feat, cols


def solution_transform(fset: str, X15: np.ndarray, n_bands: int, cols: dict):
    """A row of raw features ([15 bands | the sets of OWN_CUBE], raw_features) -> the solution's features: its own
    columns for a set of OWN_CUBE, otherwise the 15 bands through cohort_transform or ternary_transform. None for a
    set not handled."""
    if fset in cols:
        sl = cols[fset]
        return lambda F: np.array(np.asarray(F, float)[:, sl])
    base = ternary_transform(X15, n_bands) if fset == "concat_bands15t" else cohort_transform(fset, X15, n_bands)
    n15 = X15.shape[1]
    return None if base is None else (lambda F: base(np.asarray(F, float)[:, :n15]))


# ---- the projection: a type for a contact the clustering did not take ---------------------------
def project(F: np.ndarray, C: np.ndarray, unit_norm):
    """Rows of F (a solution's features) -> (shares n x K, r2 n). project_ungated.py's rule: unit length,
    non-negative least squares onto the run's components, loadings normalised to sum to 1; r2 is the part
    of the unit-length shape the K components explain. A row with a missing value gets NaN."""
    from scipy.optimize import nnls
    Xs = unit_norm(np.asarray(F, float))
    W, r2 = np.full((len(Xs), C.shape[0]), np.nan), np.full(len(Xs), np.nan)
    A = C.T
    for i, x in enumerate(Xs):
        if not np.isfinite(x).all():
            continue
        g = nnls(A, x)[0]
        r2[i] = 1.0 - float(((x - g @ C) ** 2).sum())
        if g.sum() > 0:
            W[i] = g / g.sum()
    return W, r2


def similarity(F: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Rows of F (a solution's features) -> n x K: the cosine of each contact's features with each of the run's
    components - how much its response looks like each type, taken on its own (-1 to 1; the K values add up to
    nothing). The shares of `project` say how a response is SPLIT between the types and always sum to 1, so a
    contact that looks like no type and one that is a true mix can carry the same shares; here the first is low
    everywhere. A row with a missing value, or with no response at all (zero length), gets NaN."""
    F = np.asarray(F, float)
    n = np.linalg.norm(F, axis=1, keepdims=True)
    Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-300)
    with np.errstate(invalid="ignore", divide="ignore"):
        S = (F / n) @ Cn.T
    S[~(np.isfinite(F).all(1) & (n[:, 0] > 0))] = np.nan
    return S


def load_ungated(cache: str, keys: list, lab: np.ndarray, Gn: np.ndarray) -> dict:
    """project_ungated.py's table, as a check: (patient, key) -> (shares, r2) for the cohort's electrodes the gate
    removed. Empty unless its gated rows carry REF's own types and loadings."""
    f = ROOT / "outputs" / "clustering" / "ungated_projection" / cache / "projection.csv"
    if not f.exists():
        return {}
    t = pd.read_csv(f)
    gated = t["gated"].astype(str).str.lower().eq("true").to_numpy()
    t["k2"] = [(str(p), norm_el(str(k).split("|", 1)[1])) for p, k in zip(t["patient"], t["key"])]
    g = t[gated].drop_duplicates("k2").set_index("k2").reindex(keys)
    same = (int(gated.sum()) == len(keys) and not g["type_run"].isna().any()
            and (g["type_run"].to_numpy(int) == lab).all()
            and np.allclose(g["loading_run"].to_numpy(float), Gn.max(1), atol=2e-3))
    if not same:
        return {}
    u = t[~gated]
    W = u[[f"g{j}" for j in range(Gn.shape[1])]].to_numpy(float)
    return {k: (W[i], float(r)) for i, (k, r) in enumerate(zip(u["k2"], u["r2_proj"]))}


def cache_features(cache: str, want: set, feat15, keys: list, X15: np.ndarray) -> dict:
    """Raw 15-band features of electrodes of the cohort cache, their cubes read from X_3d.npy (mapped: only the
    rows needed): (patient, key) -> features, for the electrodes of `want` with a cube in every condition. A few
    electrodes of the run go through the same path; if they do not give the run's X_train, nothing is returned."""
    d = ROOT / "outputs" / "_dataset" / cache
    fm, fx = d / "df_meta.parquet", d / "X_3d.npy"
    if not (fm.exists() and fx.exists()) or not want:
        if want:
            print(f"[warn] {fx} or its df_meta missing: the cohort's gated-out contacts get no projected type")
        return {}
    m = pd.read_parquet(fm, columns=["patient_id", "electrode", "condition", "sample_idx"])
    m["key"] = [(str(p), norm_el(e)) for p, e in zip(m["patient_id"], m["electrode"])]
    probe = {keys[i]: i for i in sorted({0, len(keys) // 2, len(keys) - 1})}
    rows = {}
    for k, g in m[m["key"].isin(set(want) | set(probe))].groupby("key", sort=False):
        by = dict(zip(g["condition"], g["sample_idx"]))
        if all(c in by for c in CONDS):
            rows[k] = [int(by[c]) for c in CONDS]
    X3 = np.load(fx, mmap_mode="r")
    names = sorted(rows, key=lambda k: rows[k][0])
    out, t0 = {}, time.time()
    for a in range(0, len(names), 120):                       # 120 electrodes = 360 cubes = 44 MB at a time
        part = names[a:a + 120]
        idx = np.array(sorted({r for k in part for r in rows[k]}))
        pos = {int(r): i for i, r in enumerate(idx)}
        buf = np.asarray(X3[idx], np.float32)
        Xc = np.stack([np.concatenate([buf[pos[r]] for r in rows[k]], axis=1) for k in part])
        F = np.asarray(feat15(Xc, n_blocks=len(CONDS)), float)
        out.update(zip(part, F))
    dmax = max((float(np.abs(out[k] - X15[i]).max()) for k, i in probe.items() if k in out), default=float("nan"))
    print(f"[cache] {len(out) - sum(k in out for k in probe)} gated-out electrodes of the cohort read from {fx.name} in {time.time() - t0:.0f} s; "
          f"{sum(k in out for k in probe)} run electrodes through the same path differ from X_train by at most {dmax:.2g}")
    if not dmax <= 1e-3:
        print("[warn] the cache does not give the run's features: the cohort's gated-out contacts get no projected type")
        return {}
    return {k: v for k, v in out.items() if k in want}


def contact_rule(DS, name: str, pid: str) -> str:
    """The contact rule of lf_dataset / lf_concat that keeps this name out of every cohort, or ''."""
    if DS.is_non_neural_electrode(name):
        return "not a neural channel"
    if DS.is_micro_electrode(name, pid):
        return "microwire, outside the macro-contact analysis"
    if DS.is_grid_electrode(name, pid):
        return "subdural grid contact, outside the depth-contact analysis"
    if DS.is_noisy_electrode(name, pid):
        return "on a shaft excluded as noisy"
    return ""


def tree_electrodes(tree: Path, task: str, pid: str, DS) -> dict:
    """{electrode name: {condition: cube path}}, as lf_dataset.prepare_dataset lists a patient."""
    out = {}
    for c in CONDS:
        d = tree / pid / task / "ERSP_matrix" / c
        if d.is_dir():
            for f in sorted(d.glob("*.npy")):
                out.setdefault(DS.parse_electrode_from_filename(f.name), {})[c] = f
    return out


def from_tree(elec: dict, pid: str, gp: dict, feat15, DS) -> dict:
    """The electrodes of `elec` (tree_electrodes) taken through the cohort's own steps. Per key: the name, the
    cubes, how many conditions pass the gate (lf_dataset.prepare_dataset's rule with the cache's parameters:
    thresholds raised by the split-half noise), the contact rule that excludes it, and - with a cube in every
    condition - the raw 15-band features."""
    jobs = [(n, c, elec[n][c]) for n in sorted(elec) for c in CONDS if c in elec[n]]
    if not jobs:
        return {}
    with ThreadPoolExecutor(8) as ex:
        arrs = list(ex.map(lambda j: np.load(j[2]), jobs))
    k_noise = float(gp.get("noise_k") or 0)
    noise = DS._halves_noise([str(j[2]) for j in jobs]) if k_noise else [float("nan")] * len(jobs)
    shape = (int(gp["n_freq"]), int(gp["n_time"]))
    out = {}
    for (n, c, _), A, nz in zip(jobs, arrs, noise):
        if A.shape != shape:
            print(f"   [skip] {pid} {c} {n}: cube shape {A.shape}, expected {shape}")
            continue
        tu = max(gp["thr_pos"], k_noise * nz) if np.isfinite(nz) else gp["thr_pos"]
        td = min(gp["thr_neg"], -k_noise * nz) if np.isfinite(nz) else gp["thr_neg"]
        with np.errstate(invalid="ignore"):
            high = float((A > tu).mean()) >= gp["min_prop_pos"] or float((A < td).mean()) >= gp["min_prop_neg"]
        e = out.setdefault(norm_el(n), {"name": n, "cubes": {}, "n_high": 0, "rule": contact_rule(DS, n, pid), "feat": None})
        e["cubes"][c] = A.astype(np.float32)
        e["n_high"] += int(high)
    full = [k for k, e in out.items() if len(e["cubes"]) == len(CONDS)]
    if full and feat15 is not None:
        X = np.stack([np.concatenate([out[k]["cubes"][c] for c in CONDS], axis=1) for k in full])
        for k, f_ in zip(full, np.asarray(feat15(X, n_blocks=len(CONDS)), float)):
            out[k]["feat"] = f_
    return out


def check_chain(tree, task, X15, keys, gate, gp, feat15, DS) -> bool:
    """A few cohort electrodes rebuilt from the tree must give the run's features and the cache's gate: the proof
    that from_tree is the cohort's chain. False (and nothing is projected from the tree) when the features differ."""
    pats = sorted({k[0] for k in keys})
    pick = [pats[0], pats[len(pats) // 2], pats[-1]]
    dmax, n, n_gate = 0.0, 0, 0
    for pid in pick:
        want = {keys[i][1]: i for i in [i for i, k in enumerate(keys) if k[0] == pid][:2]}
        elec = {nm: v for nm, v in tree_electrodes(tree, task, pid, DS).items() if norm_el(nm) in want}
        for k, e in from_tree(elec, pid, gp, feat15, DS).items():
            if e["feat"] is None:
                continue
            dmax = max(dmax, float(np.abs(e["feat"] - X15[want[k]]).max()))
            n += 1
            n_gate += int(gate.get((pid, k), (0, -1))[1] == e["n_high"])
    if not n:
        print(f"[check] no cohort electrode of {', '.join(pick)} found in {tree}: the chain from the tree is unchecked")
        return False
    ok = dmax <= 1e-3
    print(f"[check] {n} cohort electrodes ({', '.join(pick)}) rebuilt from the tree: features differ from the run's by at most "
          f"{dmax:.2g}, gate equal to the cache's for {n_gate} of {n}"
          + ("" if ok else "  -> THE TREE'S CUBES ARE NOT THE COHORT'S: nothing is projected from the tree"))
    return ok


def quantise(A: np.ndarray, t_ds: int, vlim: float) -> np.ndarray:
    """make_lm_review_bundle.quantise: time averaged in groups of t_ds, byte 0 = no data, 1..255 = -vlim..+vlim dB."""
    m = A.reshape(A.shape[0], A.shape[1] // t_ds, t_ds)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(m, axis=2)
    q = np.clip((m + vlim) * (254.0 / (2 * vlim)), 0, 254) + 1.0
    q[~np.isfinite(m)] = 0
    return q.astype(np.uint8)


# ---- the patient's own surface (--own-brain) -----------------------------------------------
def native_table(pid: str):
    f = ROOT / "outputs" / "250_recon" / pid / "glassbrain" / "coords" / f"{pid}_contacts_tkrRAS.csv"
    if not f.exists():
        return None, None
    t = pd.read_csv(f)
    subj = None
    for v in t.get("mgz_used", pd.Series(dtype=str)).dropna().unique():
        cand = Path(str(v)).parent.parent                 # <subject>/mri/<file>.mgz -> <subject>
        if (cand / "surf" / "lh.pial").exists() and (cand / "surf" / "rh.pial").exists():
            subj = cand
            break
    pos = {norm_el(n): (float(x), float(y), float(z)) for n, x, y, z in zip(t["name"], t["x"], t["y"], t["z"])
           if np.isfinite(x) and np.isfinite(y) and np.isfinite(z)}
    return subj, pos


def write_own_mesh(subj: Path, out_dir: Path, pid: str, n_faces: int, write: bool) -> dict:
    """lh/rh.pial -> decimated GIfTI (tkrRAS, the space of the native contact positions)."""
    import nibabel as nib
    import pyvista as pv
    info = {}
    for h in ("lh", "rh"):
        v, f = nib.freesurfer.read_geometry(str(subj / "surf" / f"{h}.pial"))
        mesh = pv.PolyData(v.astype(np.float64), np.hstack([np.full((len(f), 1), 3), f]).astype(np.int64).ravel())
        if n_faces and mesh.n_cells > n_faces:
            mesh = mesh.decimate_pro(1.0 - n_faces / mesh.n_cells, preserve_topology=True)
        vv = np.asarray(mesh.points, np.float32)
        ff = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:].astype(np.int32)
        name = f"mesh/{pid}_{h}.gii"
        info[h] = {"file": name, "n_vert": int(len(vv)), "n_face": int(len(ff)), "n_vert_source": int(len(v))}
        if write:
            g = nib.gifti.GiftiImage(darrays=[
                nib.gifti.GiftiDataArray(vv, intent="NIFTI_INTENT_POINTSET", datatype="NIFTI_TYPE_FLOAT32"),
                nib.gifti.GiftiDataArray(ff, intent="NIFTI_INTENT_TRIANGLE", datatype="NIFTI_TYPE_INT32")])
            (out_dir / "mesh").mkdir(parents=True, exist_ok=True)
            nib.save(g, str(out_dir / name))
    return info


# ---- the site files this script owns ---------------------------------------------------------
STUB = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>{pid} electrodes</title>
<!-- generated by 02_FBM_Clustering/make_lm_patient_pages.py - the page's code is ../patient.js -->
<link rel="stylesheet" href="../patient.css">
</head>
<body data-patient="{pid}">
<div id="app"></div>
<script type="module" src="../patient.js"></script>
</body>
</html>
"""

LIST = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Patients</title>
<!-- generated by 02_FBM_Clustering/make_lm_patient_pages.py. No text on the pages (Lora, 2026-11-18): the ids only -->
<link rel="stylesheet" href="patient.css">
</head>
<body class="list">
<main class="listwrap">
<ul class="plist">
{items}
</ul>
</main>
</body>
</html>
"""


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


# ---- the 3D loading space: lm_visualizer/3dclusters/ ------------------------------------------
SPACE_DIR = "3dclusters"        # the page's folder under lm_visualizer/ (not a patient: kept out of the stale pages)
SPACE_MID = 0.2                 # the cube: a contact with at least this share on BOTH faces of a pair lands between them
SPACE_KINDS = ("clustered", "projected", "closest type only")   # a point's kind in data/space.json: 0, 1, 2
# the other convex NMF solutions of the cohort, shown after the pages' own (Lora, 2026-11-20: "all the algorithm
# options with cNMF in there too"): feature set, its key in the address ?c=, its label on the switch
SPACE_MORE = [("concat_bands15t", "15t", "ternary"),         # all four are in SOLUTIONS since the same evening; a set listed here and not there is on the 3D page only
              ("concat_bands5", "5", "5 bands"),
              ("concat_bands2", "2", "2 bands"),
              ("concat_hfa", "hfa", "HFA")]
SPACE_SPARE = [[133, 87, 35], [28, 52, 110], [22, 99, 60], [110, 22, 48]]   # a type with no like among REF's: dark, unlike REF's seven
SPACE_LIKE = 0.25               # a pairing that holds less than this share of the type's electrodes is no likeness (seven types at random: ~0.14-0.2)
SPACE_STUB = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Loading space</title>
<!-- generated by 02_FBM_Clustering/make_lm_patient_pages.py - the page's code is ../space.js, its data ../data/space.json -->
<link rel="stylesheet" href="../space.css">
</head>
<body>
<div id="app"></div>
<script type="module" src="../space.js"></script>
</body>
</html>
"""


def _pairings(items: list):
    """Every way to split an even number of items into unordered pairs (six items: 15 ways)."""
    if not items:
        yield []
        return
    for i in range(1, len(items)):
        for rest in _pairings(items[1:i] + items[i + 1:]):
            yield [(items[0], items[i])] + rest


def space_layouts(Gn: np.ndarray) -> dict:
    """The anchor points (K x 3) of the two 3D views of one solution's row-normalised loadings (n x K) and the
    share of the loading variance each view keeps. In both, a contact's point is sum_k share_k * anchor_k, so
    each view is a LINEAR picture of the loadings, centred on equal shares (the anchors' mean is the origin):
      fit    the loadings seen along their three principal axes (PCA); the anchors are the corners of the
             simplex in that view. It is then turned as a whole (orthogonal Procrustes: no distance changes)
             to face the cube's anchors, so that a switch of layout moves the points as little as it can.
      cube   the six largest types (by number of electrodes) on the faces, at distance 1; opposite faces =
             the pairing, of the 15, whose three differences (a - b) / sqrt(2) keep the most variance. The
             pair that keeps the most lies on the first axis, the larger type of a pair on the positive side.
             A type without a face has its anchor at the centre. None when K < 6.
    `check` is the same share measured on the points as they are plotted (it must equal `kept`); `axes` the
    share kept by the first 1, 2, ... principal axes; `var` the share one type's own axis keeps (they sum to 1):
    a view of three chosen types on three perpendicular axes, where nothing cancels, keeps the sum of its three."""
    W = np.asarray(Gn, float)
    K = W.shape[1]
    Wc = W - W.mean(0)
    tot = float((Wc ** 2).sum())
    sizes = np.bincount(W.argmax(1), minlength=K)
    spread = lambda P: float(((P - P.mean(0)) ** 2).sum())    # the variance of a set of plotted points

    cube = None
    if K >= 6:
        six = sorted(np.argsort(-sizes, kind="stable")[:6].tolist())
        kept = lambda a, b: float(((Wc[:, a] - Wc[:, b]) ** 2).sum()) / 2.0 / tot
        pairs = max(_pairings(six), key=lambda pr: sum(kept(a, b) for a, b in pr))
        pairs = sorted(([a, b] if sizes[a] >= sizes[b] else [b, a] for a, b in pairs), key=lambda p: -kept(*p))
        A = np.zeros((K, 3))
        both = np.zeros(len(W), bool)
        for ax, (a, b) in enumerate(pairs):
            A[a, ax], A[b, ax] = 1.0, -1.0
            both |= (W[:, a] >= SPACE_MID) & (W[:, b] >= SPACE_MID)
        cube = {"kept": sum(kept(a, b) for a, b in pairs), "check": spread(W @ A) / 2.0 / tot, "anchors": A,
                "pairs": pairs, "dropped": [k for k in range(K) if k not in six], "both": float(both.mean())}

    sv, Vt = np.linalg.svd(Wc, full_matrices=False)[1:]
    A = np.zeros((K, 3))
    A[:, :min(3, len(Vt))] = Vt[:3].T
    A -= A.mean(0)                                            # rows of the loadings sum to 1: already 0, to rounding
    if cube is not None:
        U_, _, Vt_ = np.linalg.svd(A.T @ cube["anchors"])
        A = A @ (U_ @ Vt_)
    else:                                                     # no cube to face: each axis points at its farthest type
        A *= np.sign(A[np.abs(A).argmax(0), np.arange(3)] + 1e-300)
    fit = {"kept": float((sv[:3] ** 2).sum()) / tot, "check": spread(W @ A) / tot, "anchors": A}
    return {"fit": fit, "cube": cube, "sizes": sizes, "axes": np.cumsum(sv ** 2) / tot, "var": (Wc ** 2).sum(0) / tot}


def space_solutions(sols: list, cache: str, P2, pk: dict, pages: dict) -> list:
    """The classifiers of the 3D page. First the pages' own (SOLUTIONS), their types as the pages' meta has them
    (names, colours, legend order). Then SPACE_MORE: every other convex NMF solution with a run on the same
    cohort and the same electrodes, at the K of peak_k.json (K_VARIANT without a row there). Their types are
    paired with REF's as the pages pair theirs (match_types: the pairing that keeps the most electrodes together)
    and take the REF type's colour, "~ its name" and its place in the legend. A type left without a partner (more
    types than REF) or whose partner holds less than SPACE_LIKE of its electrodes (4 % for a type of the ternary
    solution, 18-21 % for three of HFA's, 2026-11-20) has no like: a colour of SPACE_SPARE, no name, last in the
    legend. The pages do not carry these solutions: their points are the contacts the pages have in the
    clustering, no projected one."""
    ms = pages.get("sols", [])
    if [(m.get("key"), m.get("run_id"), m.get("k")) for m in ms] != [(s["fset"], s["run"].name, s["K"]) for s in sols]:
        raise SystemExit("[space] the page data on the site was made from other solutions than the ones loaded here: "
                         "rebuild the pages first (a run without --space-only)")
    out = [{"fset": s["fset"], "short": s["short"], "label": s["label"], "K": int(s["K"]), "run": s["run"], "lab": s["lab"], "Gn": s["Gn"],
            "S": s.get("S"), "pages": True, "ref": s["fset"] == REF, "types": m["types"],
            "method_label": m.get("method_label", METHOD), "feature_label": m.get("feature_label", s["fset"])} for s, m in zip(sols, ms)]
    ref = next(x for x in out if x["ref"])
    rmeta = next(s for s in sols if s["fset"] == REF)["d"]["meta"]
    keys = [(str(p), norm_el(e)) for p, e in zip(rmeta["patient_id"], rmeta["electrode"])]
    order_ref = [t["id"] for t in ref["types"]]
    col_ref = {t["id"]: t["rgb"] for t in ref["types"]}
    name_ref = {t["id"]: t["name"] for t in ref["types"]}
    for fset, short, label in SPACE_MORE:
        if any(x["fset"] == fset or x["short"] == short for x in out):
            continue
        K = int(pk.get(fset, K_VARIANT))
        try:
            d = P2.load_run(fset, K, METHOD)
        except (SystemExit, Exception) as e:                     # no run, or no loadings at this K
            print(f"[space] {fset}: left out ({type(e).__name__}: {e})")
            continue
        run = Path(d["run"])
        ks = [(str(p), norm_el(e)) for p, e in zip(d["meta"]["patient_id"], d["meta"]["electrode"])]
        if (P2.LR.run_cache(run) or "?") != cache or ks != keys:
            print(f"[space] {fset} ({run.name}): not on the electrodes of {REF} ({cache}): left out")
            continue
        lab = d["lab"]
        mt = {t: v for t, v in match_types(lab, ref["lab"], K, ref["K"]).items() if v[1] >= SPACE_LIKE}
        rank = {t: (order_ref.index(mt[t][0]) if t in mt else len(order_ref) + t) for t in range(K)}
        spare, types = iter(SPACE_SPARE), []
        for t in sorted(range(K), key=lambda t: rank[t]):
            ty = {"id": int(t), "name": P2.type_name(fset, K, t) or "", "n": int((lab == t).sum())}
            if t in mt:
                ty.update(rgb=col_ref[mt[t][0]], like={"id": mt[t][0], "name": name_ref[mt[t][0]], "share": r3(mt[t][1], 2)})
            else:
                ty["rgb"] = next(spare, [70, 70, 70])
            types.append(ty)
        print(f"[space] {fset} (run {run.name}, K {K}) paired with {REF}: "
              + "  ".join(f"c{t['id']}~c{t['like']['id']} {100 * t['like']['share']:.0f}%" if "like" in t else f"c{t['id']} alone" for t in types))
        fc = run / "components_by_k" / f"C_k{K:02d}.npy"
        out.append({"fset": fset, "short": short, "label": label, "K": K, "run": run, "lab": lab, "Gn": d["Gn"], "pages": False, "ref": False,
                    "S": similarity(d["X"], np.load(fc).astype(float)) if fc.exists() else None,
                    "types": types, "method_label": P2.METHOD_LABEL.get(METHOD, METHOD), "feature_label": P2.FS_LABEL.get(fset, fset)})
    return out


def space_file(out: Path, sols: list, cache: str, write: bool, P2, pk: dict) -> None:
    """data/space.json and 3dclusters/index.html: the 3D loading space of the contacts the pages show, under
    every convex NMF solution of the cohort (space_solutions).
    The anchors and the variance kept: space_layouts on each solution's full loadings. The points: every
    contact of the page data NOW on the site (data/<pid>.json of the patients of data/index.json) with a record
    under some solution of the pages, read back and not rebuilt - the 3D page cannot disagree with the patient
    pages, and a click on a point finds its contact there. Per point: [patient index, contact name, kind
    (SPACE_KINDS), and per classifier [type, the K shares x 1000, then the K similarities x 1000 where the
    record has them] or null]. Under a solution the pages do not
    carry, a contact the pages have in the clustering takes its row of that run (the runs share the electrodes);
    every other contact has no record there. A patient file made from other runs than the ones loaded here is
    left out. The file is all the 3D page reads: it also holds each classifier's types (names, colours, legend
    order) and their mean responses (pack_centroids, as data/types.json has them for the pages)."""
    fi = out / "data" / "index.json"
    if not fi.exists():
        print(f"[space] no page data in {out / 'data'}: the 3D page is made from the patient pages' data - run without --space-only first")
        return
    index = json.loads(fi.read_text(encoding="utf-8"))
    cls = space_solutions(sols, cache, P2, pk, index["meta"])
    rd = next(s for s in sols if s["fset"] == REF)["d"]
    row_of = {(str(p), norm_el(e)): i for i, (p, e) in enumerate(zip(rd["meta"]["patient_id"], rd["meta"]["electrode"]))}
    c_ = lambda k: f"c{k}"
    lay = []
    for s in cls:
        L = space_layouts(s["Gn"])
        ax = L["axes"]
        msg = (f"[space] {s['fset']}: best fit (PCA) keeps {100 * L['fit']['kept']:.1f} % of the loading variance of its "
               f"{len(s['Gn'])} electrodes (2 axes {100 * ax[1]:.0f} %, 4 axes {100 * ax[min(3, len(ax) - 1)]:.0f} %)")
        block = {"fit": {"kept": r3(L["fit"]["kept"], 4), "anchors": [[r3(v, 4) for v in a] for a in L["fit"]["anchors"]]}}
        bad = abs(L["fit"]["check"] - L["fit"]["kept"]) > 1e-9
        cu = L["cube"]
        if cu is not None:
            bad = bad or abs(cu["check"] - cu["kept"]) > 1e-9
            block["cube"] = {"kept": r3(cu["kept"], 4), "anchors": [[r3(v, 4) for v in a] for a in cu["anchors"]],
                             "pairs": [[int(a), int(b)] for a, b in cu["pairs"]], "dropped": [int(k) for k in cu["dropped"]],
                             "both": r3(cu["both"], 3), "mid": SPACE_MID}
            msg += (f"; cube {100 * cu['kept']:.1f} % with " + " | ".join(f"{c_(a)}-{c_(b)}" for a, b in cu["pairs"])
                    + " on opposite faces" + (", " + ", ".join(f"{c_(k)} ({int(L['sizes'][k])} electrodes)" for k in cu["dropped"])
                                              + " without a face" if cu["dropped"] else "")
                    + f"; {100 * cu['both']:.0f} % of the electrodes hold >= {100 * SPACE_MID:.0f} % on both faces of a pair")
        print(msg + ("   [!] THE PLOTTED POINTS DO NOT KEEP THAT SHARE: check space_layouts" if bad else ""))
        # The same views of the SIMILARITY (the page's "position" switch): the anchors do not move, a contact's point
        # is sum_k similarity_k * anchor_k with a negative similarity counted as 0, and each view keeps this share
        # of the variance of the similarities as plotted (the same measure as `check` above, on S instead of W).
        sim = None
        if s.get("S") is not None:
            Sp = np.clip(np.nan_to_num(np.asarray(s["S"], float)), 0.0, None)
            Sc = Sp - Sp.mean(0)
            tS = float((Sc ** 2).sum())
            sp_ = lambda P: float(((P - P.mean(0)) ** 2).sum())
            own = np.asarray(s["S"], float)[np.arange(len(Sp)), s["lab"]]
            sim = {"fit": r3(sp_(Sp @ L["fit"]["anchors"]) / tS, 4), "axis": [r3(v, 4) for v in (Sc ** 2).sum(0) / tS],
                   "own_med": r3(float(np.nanmedian(own)), 3)}
            if cu is not None:
                sim["cube"] = r3(sp_(Sp @ cu["anchors"]) / 2.0 / tS, 4)
            print(f"[space] {s['fset']}: similarity (cosine with each type's component): median with its own type {sim['own_med']:.2f}; "
                  f"these views keep {100 * sim['fit']:.1f} % (best fit)" + (f" / {100 * sim['cube']:.1f} % (cube)" if cu is not None else "")
                  + " of its variance")
        lay.append({"key": s["fset"], "short": s["short"], "label": s["label"], "ref": s["ref"], "pages": s["pages"],
                    "method_label": s["method_label"], "feature_label": s["feature_label"], "run_id": s["run"].name, "k": int(s["K"]),
                    "types": s["types"], "sizes": [int(v) for v in L["sizes"]], "axis": [r3(v, 4) for v in L["var"]], "layouts": block,
                    **({"sim": sim} if sim is not None else {}),
                    "cen": pack_centroids(rd["X"], s["lab"], s["K"])})

    # A patient file names the solutions it was made from. One made before a classifier came to the pages (a page
    # that waits for the review bundle keeps its old file) lacks it: its contacts in the clustering then take their
    # row of that run, like under a classifier the pages do not carry; a file that shares no solution is left out.
    want = [(x["key"], x["run_id"], x["k"]) for x in lay]
    i_ref = next(i for i, s in enumerate(cls) if s["ref"])
    pats, points, n_kind, left, older, n_same, n_sim = [], [], [0, 0, 0], [], [], 0, [0, 0]
    ints = lambda a: [int(round(1000 * float(x))) for x in a]
    for pid in [p["id"] for p in index["patients"]]:
        f = out / "data" / f"{pid}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        has = {(x.get("key"), x.get("run_id"), x.get("k")): j for j, x in enumerate(d["meta"]["sols"])}
        at = [has.get(w) for w in want]                          # where each classifier's record sits in this file's `v`
        if at[i_ref] is None:
            left.append(pid)
            continue
        if any(j is None for j, x in zip(at, lay) if x["pages"]):
            older.append(pid)
        rows = []
        for c in d["contacts"]:
            v = c.get("v") or []
            if len(v) != len(has) or all(r is None for r in v):
                continue
            kind = 0 if any(r is not None and not r.get("p") for r in v) else 1 if c.get("ok") else 2
            i = row_of.get((pid, norm_el(c["n"]))) if kind == 0 else None      # its row in the runs: clustered contacts only
            recs = []
            for j, s in zip(at, cls):
                r = v[j] if j is not None else None
                if j is not None:                               # the record the patient page has
                    if r is None or any(x is None for x in r["w"]):
                        recs.append(None)
                        continue
                    rec, sim = [int(r["t"])] + ints(r["w"]), r.get("s")
                    if sim is None and i is not None and s["S"] is not None:    # a file older than the similarity: a clustered
                        sim = s["S"][i]                                         # contact's is its row of the run, like its shares
                else:                                           # a file older than this classifier: a clustered contact's row of the run
                    if i is None:
                        recs.append(None)
                        continue
                    rec, sim = [int(s["lab"][i])] + ints(s["Gn"][i]), (s["S"][i] if s["S"] is not None else None)
                n_sim[1] += 1
                if sim is not None and all(x is not None and np.isfinite(x) for x in sim):
                    rec += ints(sim)                            # after the K shares: the K similarities x 1000 (signed)
                    n_sim[0] += 1
                recs.append(rec)
            n_kind[kind] += 1
            n_same += int(i is not None and recs[i_ref] is not None and recs[i_ref][0] == int(cls[i_ref]["lab"][i]))
            rows.append([len(pats), c["n"], kind] + recs)
        if rows:
            pats.append(pid)
            points += rows
    if left:
        print(f"[space] [!] page data made from other runs, left out: {' '.join(left)} (rebuild those pages)")
    if older:
        print(f"[space] page data older than the classifiers of the pages: {' '.join(older)} - clustered contacts from the runs there, no projected one")
    print(f"[space] {n_same} of the {n_kind[0]} clustered contacts of the pages found in the runs by name with the run's type"
          + ("" if n_same == n_kind[0] else "   [!] THE OTHERS: CHECK THE JOIN"))
    print(f"[space] {n_sim[0]} of the {n_sim[1]} records (contact x classifier) carry a similarity"
          + ("" if n_sim[0] == n_sim[1] else f"; the other {n_sim[1] - n_sim[0]} are not drawn under position = similarity "
             "(a projected contact of a patient file older than the similarity, or a contact with no response under that feature set)"))
    obj = {"built": time.strftime("%Y-%m-%d %H:%M"), "cache": cache, "n_fit": int(len(rd["lab"])), "kinds": list(SPACE_KINDS),
           "sol0": int(index["meta"].get("sol0", 0)),
           "cen": {"db": CEN_DB, "n_bands": len(rd["bands"]), "n_cond": len(rd["conds"]), "n_time": int(rd["nt"]), "conditions": list(rd["conds"])},
           "sols": lay, "patients": pats, "points": points}
    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    print(f"[space] {len(lay)} classifiers ({', '.join(x['label'] for x in lay)}); {len(points)} points of {len(pats)} patients ("
          + ", ".join(f"{n} {k}" for n, k in zip(n_kind, SPACE_KINDS)) + f"), {len(text) / 1e6:.2f} MB -> "
          + (f"{out / 'data' / 'space.json'}, {out / SPACE_DIR / 'index.html'}" if write else "nothing written; --write to write"))
    code_missing = [f for f in ("space.js", "space.css") if not (out / f).exists()]
    if code_missing:
        print(f"[warn] {', '.join(code_missing)} not in {out}: the 3D page needs them (they live in the site repository)")
    if write:
        write_text(out / "data" / "space.json", text)
        write_text(out / SPACE_DIR / "index.html", SPACE_STUB)


def space_step(out: Path, sols: list, cache: str, write: bool, P2, pk: dict) -> None:
    """space_file at the end of a run of the pages. The 3D page is a side page: whatever fails there is
    reported and must not fail the patient pages, which are written by then."""
    try:
        space_file(out, sols, cache, write, P2, pk)
    except (SystemExit, Exception) as e:
        print(f"[space] [!] the 3D loading space was not built ({type(e).__name__}: {e})")


# ---- main -----------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="write the site files (default: plan only)")
    ap.add_argument("--patients", nargs="*", help="only these patients' files")
    ap.add_argument("--probability", choices=PROBS, default="membership")
    ap.add_argument("--own-brain", action="store_true",
                    help="also write each patient's own pial surface (decimated). Individual brain surfaces: not for the public site, use with --site")
    ap.add_argument("--own-faces", type=int, default=40000, help="triangles per hemisphere of the own surface (40000 = ~0.5 MB a hemisphere)")
    ap.add_argument("--site", help="the site folder (default ~/lorafanda.github.io or LF_SITE_DIR)")
    ap.add_argument("--prune", action="store_true", help="with --write: remove pages of patients no longer built")
    ap.add_argument("--ersp-from-tree", action="store_true",
                    help="a patient the review bundle does not have: write its ERSP files into the site folder instead of skipping it. "
                         "These are COPIES of data in a folder of this script's making: only on Lora's word (2026-11-19)")
    ap.add_argument("--space-only", action="store_true",
                    help="only the 3D loading space (data/space.json, 3dclusters/index.html) from the page data already on the site: "
                         "seconds, no patient file is touched")
    ap.add_argument("--keep-cohort", action="store_true",
                    help="keep the cohort and the K the page data on the site was built on (data/index.json), instead of the "
                         "current cache and peak_k.json")
    args = ap.parse_args()

    site = site_dir(args.site)
    out = site / "lm_visualizer"
    if not site.is_dir():
        raise SystemExit(f"no site folder at {site} (this step runs on the laptop; --site or LF_SITE_DIR to relocate)")

    kept = {}                                                # --keep-cohort: feature set -> (run id, K) of the page data on the site
    if args.keep_cohort:
        fi = out / "data" / "index.json"
        if not fi.exists():
            raise SystemExit(f"--keep-cohort: no page data at {fi}")
        m0 = json.loads(fi.read_text(encoding="utf-8"))["meta"]
        cdir = ROOT / "outputs" / "_dataset" / str(m0.get("cache") or "?")
        if not cdir.is_dir():
            raise SystemExit(f"--keep-cohort: the page data names the cache {m0.get('cache')!r}, which is not at {cdir}")
        os.environ["LF_CONCAT_CACHE"] = str(cdir)            # lf_concat's and lf_runs' own pin: that cache is the current one for this run
        kept = {x["key"]: (x["run_id"], int(x["k"])) for x in m0.get("sols", [])}
        print(f"[keep-cohort] {m0['cache']} and the K of the page data of {m0.get('built', '?')}: "
              + ", ".join(f"{k} K {v[1]}" for k, v in kept.items()))

    P2 = load_p2()
    for p in (str(ROOT / "functions"), str(ROOT)):          # `functions` must be this folder's package
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    import lf_runs as LR                                   # noqa: E402
    import lf_concat as CC                                 # noqa: E402
    import lf_decompose as LD                              # noqa: E402
    from functions import lf_dataset as DS                 # noqa: E402
    from functions.lf_features import FREQ_BANDS_15_TO_400HZ   # noqa: E402

    # ---- the solutions: one cohort, the same electrodes in the same order ------------------------
    pk = json.loads((ROOT / "outputs" / "clustering" / "bsf_comparison" / "peak_k.json").read_text())
    pk.update({k: v[1] for k, v in kept.items()})            # --keep-cohort: the K of the page data, not peak_k.json's
    sols = []
    for fset, short, label in SOLUTIONS:
        K = int(pk.get(fset, K_VARIANT))
        d = P2.load_run(fset, K, METHOD)
        run = Path(d["run"])
        if fset in kept and run.name != kept[fset][0]:
            raise SystemExit(f"--keep-cohort: the newest {METHOD} run of {fset} on that cache is {run.name}, "
                             f"the page data on the site was made from {kept[fset][0]}")
        sols.append({"fset": fset, "short": short, "label": label, "K": K, "d": d, "run": run, "lab": d["lab"], "Gn": d["Gn"],
                     "cache": LR.run_cache(run) or "?", "C": None, "tf": None, "r2_med": None, "P": {}, "S": None})
    ref = next((s for s in sols if s["fset"] == REF), None)
    if ref is None:
        raise SystemExit(f"SOLUTIONS must hold {REF}: its types give the names and the colours")
    meta, cache, lab = ref["d"]["meta"], ref["cache"], ref["lab"]
    keys = [(str(p), norm_el(e)) for p, e in zip(meta["patient_id"], meta["electrode"])]
    if len(set(keys)) != len(keys):
        raise SystemExit("two electrodes of the run share a patient and a normalised name")
    for s in sols:
        ks = [(str(p), norm_el(e)) for p, e in zip(s["d"]["meta"]["patient_id"], s["d"]["meta"]["electrode"])]
        if s["cache"] != cache or ks != keys:
            raise SystemExit(f"{s['fset']} ({s['run'].name}, {s['cache']}) is not on the electrodes of {REF} ({cache}): "
                             "the solutions of one page must share the cohort")
    row_of = {k: i for i, k in enumerate(keys)}
    cohort_patients = sorted(set(meta["patient_id"].astype(str)))
    print(f"[cohort] {cache}: {len(keys)} electrodes, {len(cohort_patients)} patients; {METHOD} on "
          + ", ".join(f"{s['fset']} (run {s['run'].name}, K {s['K']})" for s in sols))
    for s in sols:                                           # the similarity of the run's own electrodes to each of its types
        fc = s["run"] / "components_by_k" / f"C_k{s['K']:02d}.npy"
        if fc.exists():
            s["S"] = similarity(s["d"]["X"], np.load(fc).astype(float))
    if args.space_only:                                      # the 3D page alone: the loadings and the page data on the site are all it needs
        space_file(out, sols, cache, args.write, P2, pk)
        return

    gate = load_gate(cache)
    coords = load_coords()
    man, rev_by, pats = load_review()

    # the types: REF's names and colours; another solution's types borrow both from the REF type they are paired with
    order_ref = figure_order(site, REF, ref["run"].name, ref["K"])
    col_ref = {t: [int(round(255 * c)) for c in P2.cluster_col(t, ref["K"])] for t in range(ref["K"])}
    name_ref = {t: P2.type_name(REF, ref["K"], t) or f"type c{t}" for t in range(ref["K"])}
    for s in sols:
        K, sl = s["K"], s["lab"]
        if s is ref:
            s["types"] = [{"id": int(t), "name": name_ref[t], "rgb": col_ref[t], "n": int((sl == t).sum())} for t in order_ref]
        else:
            mt = {t: v for t, v in match_types(sl, lab, K, ref["K"]).items() if v[1] >= SPACE_LIKE}   # under SPACE_LIKE: no likeness
            rank = {t: (order_ref.index(mt[t][0]) if t in mt else len(order_ref) + t) for t in range(K)}
            spare = iter(SPACE_SPARE)                            # a type with no like: a dark colour, no name, last in the legend
            s["types"] = [{"id": int(t), "name": P2.type_name(s["fset"], K, t) or "",
                           "rgb": col_ref[mt[t][0]] if t in mt else next(spare, [70, 70, 70]),
                           "n": int((sl == t).sum()),
                           **({"like": {"id": mt[t][0], "name": name_ref[mt[t][0]], "share": r3(mt[t][1], 2)}} if t in mt else {})}
                          for t in sorted(range(K), key=lambda t: rank[t])]
            print(f"   [types] {s['fset']} paired with {REF}: "
                  + "  ".join(f"c{t['id']}~c{t['like']['id']} {100 * t['like']['share']:.0f}%" if "like" in t else f"c{t['id']} alone" for t in s["types"]))
        s["ho"], s["lo"] = load_heldout(cache, s["fset"], keys, sl)
        s["cons"] = load_consensus(cache, s["fset"], K, s["d"]["meta"], sl)
    sol0 = next((i for i, s in enumerate(sols) if s["fset"] == DEFAULT), 0)
    need = {"heldout": "ho", "consensus": "cons"}.get(args.probability)
    if need and sols[sol0][need] is None:
        raise SystemExit(f"--probability {args.probability}: {sols[sol0]['fset']} (the solution a page opens on) has no such numbers")

    # ---- the projection: each run's components, proven on the run's own electrodes -----------------
    n_bands = len(FREQ_BANDS_15_TO_400HZ)
    X15 = ref["d"]["X"]                                    # the cohort's raw 15-band features
    # the solutions of OWN_CUBE read the cube themselves: wherever a contact's cube is read (cache_features, from_tree,
    # check_chain) its row carries their features beside the 15 bands, and Xraw is the cohort's rows in that layout -
    # X_train of REF and of those runs side by side, which is what the checks of the chain compare with
    own = [(s["fset"], s["d"]["X"]) for s in sols if s["fset"] in OWN_CUBE]
    feat15, cols = raw_features(CC, [(name, Xo.shape[1]) for name, Xo in own], X15.shape[1])
    Xraw = np.hstack([X15] + [Xo for _, Xo in own]) if own else X15
    for s in sols:
        fc = s["run"] / "components_by_k" / f"C_k{s['K']:02d}.npy"
        tf = solution_transform(s["fset"], X15, n_bands, cols)
        if not fc.exists() or tf is None:
            print(f"[warn] {s['fset']}: {fc.name} missing or no transform for this set: no projected types")
            continue
        Fs, C = tf(Xraw), np.load(fc).astype(float)
        dmax = float(np.abs(Fs - s["d"]["X"]).max())
        Wr, r2r = project(Fs, C, LD.unit_norm)
        agree = float((np.nanargmax(np.nan_to_num(Wr, nan=-1.0), axis=1) == s["lab"]).mean())
        print(f"[projection] {s['fset']}: features rebuilt from {REF}'s X_train differ from the run's by at most {dmax:.2g}; "
              f"its {len(s['lab'])} electrodes projected get the run's type for {100 * agree:.1f} %; median r2 {float(np.nanmedian(r2r)):.2f}")
        if dmax > 1e-3 or agree < PROJ_AGREE:
            print(f"[warn] {s['fset']}: the projection does not reproduce the run: no projected types")
            continue
        s["tf"], s["C"], s["r2_med"] = tf, C, r3(float(np.nanmedian(r2r)), 2)
    can_project = any(s["C"] is not None for s in sols)

    tree, gp, tree_ok = None, None, False
    fp = ROOT / "outputs" / "_dataset" / cache / "params.json"
    if fp.exists():
        gp = json.loads(fp.read_text(encoding="utf-8"))
        tree = ROOT.parent / "01_FBM_Analysis" / "outputs" / PureWindowsPath(gp["input_dir"]).name
        if tree.is_dir():
            tree_ok = check_chain(tree, gp.get("task", "LM"), Xraw, keys, gate, gp, feat15, DS)
        else:
            print(f"[warn] no ERSP tree at {tree}: the patients outside the cohort get no page data")
    else:
        print(f"[warn] {fp} missing: nothing is read from the ERSP tree")
    task = (gp or {}).get("task", "LM")
    tree_pids = sorted(x.name for x in tree.iterdir() if (x / task / "ERSP_matrix").is_dir()) if tree is not None and tree.is_dir() else []
    excluded = {str(p) for p in getattr(CC, "DEFAULT_EXCLUDE_PATIENTS", ())}
    cache_patients = {k[0] for k in gate}

    # WHEN each patient's cubes were written, against the two things a page is built from (Lora, 2026-11-20: "add
    # the updated PATs"). A cohort patient rerun after the cohort cache: the run's types describe its OLD data, so
    # its contacts are typed like a patient outside the cohort - gate and projection from the NEW cubes (`rerun`).
    # Cubes newer than the review bundle: the bundle still holds the old ERSPs and contact list, the page waits (`behind`).
    newest = {}
    for pid in tree_pids:
        ts = [e.stat().st_mtime for c in CONDS if (tree / pid / task / "ERSP_matrix" / c).is_dir()
              for e in os.scandir(tree / pid / task / "ERSP_matrix" / c) if e.name.endswith(".npy")]
        if ts:
            newest[pid] = max(ts)
    day = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
    fx = ROOT / "outputs" / "_dataset" / cache / "X_3d.npy"
    t_cache = fx.stat().st_mtime if fx.exists() else None
    try:
        t_bundle = time.mktime(time.strptime(man.get("built", ""), "%Y-%m-%d %H:%M")) + 60
    except ValueError:
        t_bundle = None
    rerun = {p: day(t) for p, t in newest.items() if p in cohort_patients and t_cache and t > t_cache + 3600} if tree_ok else {}
    behind = {p: day(t) for p, t in newest.items() if t_bundle and t > t_bundle}
    if rerun:
        print(f"[rerun] cubes newer than the cohort cache ({day(t_cache)}): " + ", ".join(f"{p} {d}" for p, d in rerun.items())
              + " - typed from the new cubes by projection, not from the run")

    # raw features of every contact to project: the cohort's gated-out electrodes (cache), the patients outside it (tree)
    trees = {}
    for pid in tree_pids:
        if (pid not in cohort_patients or pid in rerun) and tree_ok:
            trees[pid] = from_tree(tree_electrodes(tree, task, pid, DS), pid, gp, feat15, DS)
            if pid in cache_patients and pid not in rerun:   # in the cache with the same cubes (excluded later): the gate must be the cache's
                both = [k for k in trees[pid] if (pid, k) in gate]
                same = sum(1 for k in both if gate[(pid, k)] == (len(trees[pid][k]["cubes"]), trees[pid][k]["n_high"]))
                print(f"[check] {pid}: the gate from the tree is the cache's for {same} of {len(both)} electrodes")
    raw = {}
    if can_project:
        raw.update(cache_features(cache, {k for k in gate if k[0] in set(cohort_patients) and k[0] not in rerun and k not in row_of},
                                  feat15, keys, Xraw))
        for pid, tr in trees.items():
            raw.update({(pid, k): e["feat"] for k, e in tr.items() if e["feat"] is not None})
    pkeys = [k for k, f in raw.items() if np.isfinite(f).all()]
    for s in sols:
        if s["C"] is not None and pkeys:
            Fp = s["tf"](np.stack([raw[k] for k in pkeys]))
            W, r2 = project(Fp, s["C"], LD.unit_norm)
            Sp = similarity(Fp, s["C"])                      # beside the shares: how much the contact looks like each type on its own
            s["P"] = {k: (W[i], float(r2[i]), Sp[i]) for i, k in enumerate(pkeys) if np.isfinite(W[i]).all() and W[i].sum() > 0}
    theirs = load_ungated(cache, keys, lab, ref["Gn"])       # project_ungated.py's numbers for REF, as a check
    both = [k for k in theirs if k in ref["P"] and k[0] not in rerun]      # a rerun patient's cubes are no longer the ones that table saw
    if both:
        dW = max(float(np.abs(ref["P"][k][0] - theirs[k][0]).max()) for k in both)
        print(f"[check] {REF}: {len(both)} gated-out electrodes projected here and by project_ungated.py: shares differ by at most {dW:.2g}")

    built = time.strftime("%Y-%m-%d %H:%M")
    t_ds, vlim = int(man.get("time_downsample", 2)), float(man["vmax"])
    meta_block = {
        "built": built, "review_built": man.get("built", ""), "branch": BRANCH,
        "prob": args.probability, "cache": cache, "n_electrodes": len(keys), "n_patients": len(cohort_patients),
        "sol0": sol0,
        "sols": [{"key": s["fset"], "short": s["short"], "label": s["label"], "ref": s is ref,
                  "method": METHOD, "method_label": P2.METHOD_LABEL.get(METHOD, METHOD),
                  "feature_label": P2.FS_LABEL.get(s["fset"], s["fset"]), "run_id": s["run"].name, "k": s["K"],
                  "types": s["types"], "r2_med": s["r2_med"],
                  "has": {"heldout": s["ho"] is not None, "lopo": s["lo"] is not None, "consensus": s["cons"] is not None,
                          "proj": s["C"] is not None}} for s in sols],
        "ersp": {"conditions": man["conditions"], "n_freq": man["n_freq"], "n_time": man["n_time"],
                 "f_hz": man["f_hz"], "vmin": man["vmin"], "vmax": man["vmax"], "nan_byte": man.get("nan_byte", 0),
                 "boundary": 0.5},
    }
    types_file = {"db": CEN_DB, "n_bands": n_bands, "n_cond": len(CONDS), "n_time": X15.shape[1] // n_bands // len(CONDS),
                  "conditions": CONDS, "sols": {s["short"]: pack_centroids(X15, s["lab"], s["K"]) for s in sols}}

    want = set(args.patients) if args.patients else None
    all_pids = sorted(set(rev_by) | set(cohort_patients) | set(tree_pids))
    listing, files, bins, used_rows, problems = [], {}, {}, set(), []
    held = []                                                # patients whose page waits for the review bundle
    for pid in all_pids:
        prow = pats.get(pid, {})
        in_cohort = pid in cohort_patients and pid not in rerun   # typed by the run (a rerun patient is typed by projection)
        outside = RERUN if pid in rerun else NOT_COHORT
        tr = trees.get(pid)                                  # a patient outside the cohort or rerun: its electrodes from the tree
        local = pid not in rev_by                            # not in the review bundle: rows and ERSP files from the tree
        if pid in newest and ((local and not args.ersp_from_tree) or (not local and pid in behind)):
            # the review bundle does not have this patient's current cubes: no page is written from a stale bundle, and
            # no ERSP copies are made here. An existing page stays as it is and keeps its line on the list.
            print(f"[wait] {pid}: " + ("not in the review bundle" if local else f"cubes of {behind[pid]} are newer than the review bundle ({man.get('built', '?')})")
                  + f" - run 141_audit_140.py, then scripts/make_lm_review_bundle.py --patients {pid}")
            held.append(pid)
            old = out / "data" / f"{pid}.json"
            if old.exists():
                try:
                    h_ = json.loads(old.read_text(encoding="utf-8"))["header"]
                    listing.append({"id": pid, **{k: h_.get(k) for k in ("n", "n_data", "n_typed", "n_proj", "n_pos", "in_cohort")}})
                except Exception:
                    pass
            continue
        rows = rev_by.get(pid, [])
        if local and tr:
            rows = sorted(({"name": e["name"], "shaft": shaft_of(e["name"]), "num": num_of(e["name"]), "name_tsv": None,
                            "hemi": "", "label": "", "status": "data", "file": None} for e in tr.values()),
                          key=lambda r: (norm_el(r["shaft"]), r["num"], r["name"]))
        # the own surface: built with --own-brain, otherwise the one already on the site is kept
        subj, native = native_table(pid)
        build_own = args.own_brain and subj is not None and (want is None or pid in want)
        mesh_there = all((out / "data" / "mesh" / f"{pid}_{h}.gii").exists() for h in ("lh", "rh"))
        if not (build_own or mesh_there):
            native = None
        contacts, seen = [], set()
        fit = [[] for _ in sols]                             # per solution: r2 of the contacts coloured by a projected type
        n_typed = n_data = n_nopos = n_proj = n_close = 0
        for r in rows:
            key = (pid, norm_el(r["name"]))
            seen.add(key)
            co = coords.get(key) or (coords.get((pid, norm_el(r["name_tsv"]))) if r.get("name_tsv") else None)
            i = row_of.get(key) if in_cohort else None       # a rerun patient's row in the run describes its old cubes
            if i is not None:
                used_rows.add(i)
            if co is None and i is not None and np.isfinite(ref["d"]["xyz"][i]).all():
                co = (*[float(v) for v in ref["d"]["xyz"][i]], str(ref["d"]["hemi"][i] or ""))
            e = tr.get(key[1]) if tr else None
            fl = f"ersp/{pid}/{key[1]}.bin" if local and e is not None and e["cubes"] else None
            has_ersp = bool(r.get("file")) or fl is not None
            if r["status"] == "data":
                n_data += 1
            if co is None and not has_ersp:                  # nothing to show: no position and no ERSP
                continue
            c = {"n": r["name"], "s": r["shaft"], "k": r["num"], "h": ((co[3] if co else "") or r.get("hemi") or "")[:1].upper(),
                 "lab": r.get("label") or "", "st": r["status"], "f": r.get("file")}
            if co is not None:
                c.update(x=round(co[0], 2), y=round(co[1], 2), z=round(co[2], 2))
            else:
                n_nopos += 1                                 # listed on the page, not on the brain
            if fl:
                c["fl"] = fl
                arr = np.zeros((len(CONDS), int(man["n_freq"]), int(man["n_time"])), np.uint8)
                for ci, cond in enumerate(CONDS):
                    if cond in e["cubes"]:
                        arr[ci] = quantise(e["cubes"][cond], t_ds, vlim)
                bins[(pid, key[1])] = arr
            if native and norm_el(r["name"]) in native:
                c["nat"] = [round(v, 2) for v in native[norm_el(r["name"])]]
            if i is not None:                                # in the clustering: per solution its type and numbers
                n_typed += 1
                c["v"] = []
                for s in sols:
                    rec = {"t": int(s["lab"][i]), "w": [r3(x) for x in s["Gn"][i]]}
                    if s["S"] is not None and np.isfinite(s["S"][i]).all():
                        rec["s"] = [r3(x) for x in s["S"][i]]
                    if s["ho"] is not None:
                        rec["ho"] = s["ho"][i]
                    if s["lo"] is not None:
                        rec["lo"] = s["lo"][i]
                    if s["cons"] is not None:
                        rec["cs"] = [r3(x) for x in s["cons"][i]]
                    c["v"].append(rec)
                if not has_ersp:
                    problems.append(f"{pid} {r['name']}: has a type but no ERSP file in the review bundle (status {r['status']})")
                if co is None:
                    problems.append(f"{pid} {r['name']}: has a type but no position - listed, not on the brain")
            elif r["status"] != "data":
                c["why"] = STATUS_WHY.get(r["status"], r["status"])
            else:                                            # recorded, not in the clustering: why, and per solution the projection
                if in_cohort:
                    g = gate.get(key)
                    c["why"] = ("not in the cohort cache the clustering used" if g is None
                                else "not recorded in all three conditions" if g[0] < len(CONDS)
                                else "did not pass the activity gate" if g[1] == 0
                                else "passes the gate but is not in the clustering - check the cohort")
                    ok = g is not None and g[0] == len(CONDS) and g[1] > 0
                elif e is None:
                    c["why"], ok = outside, False
                else:
                    c["why"] = (e["rule"] or ("not recorded in all three conditions" if len(e["cubes"]) < len(CONDS)
                                              else "did not pass the activity gate" if e["n_high"] == 0 else outside))
                    ok = c["why"] == outside
                v = []
                for si, s in enumerate(sols):
                    pr = s["P"].get(key)
                    v.append(None if pr is None else {"p": 1, "t": int(np.argmax(pr[0])), "w": [r3(x) for x in pr[0]], "r2": r3(pr[1]),
                                                      **({"s": [r3(x) for x in pr[2]]} if np.isfinite(pr[2]).all() else {})})
                    if pr is not None and ok and np.isfinite(pr[1]):
                        fit[si].append(float(pr[1]))
                if any(x is not None for x in v):
                    c["v"], c["ok"] = v, bool(ok)
                    n_proj += int(ok)
                    n_close += int(not ok)
            contacts.append(c)
        for key, i in row_of.items():                       # an electrode of the run the review bundle does not list
            if in_cohort and key[0] == pid and key not in seen:
                problems.append(f"{pid} {meta['electrode'].iloc[i]}: in the clustering, not in the review bundle - not on the page")
        if not n_data and not n_typed:
            print(f"[skip] {pid}: no contact with an ERSP ({prow.get('cohort_note') or prow.get('status') or 'not in the review bundle'})")
            continue
        own = None
        if build_own:
            own = write_own_mesh(subj, out / "data", pid, args.own_faces, args.write)
            print(f"[own brain] {pid}: {subj}  lh {own['lh']['n_vert_source']} -> {own['lh']['n_vert']} vertices, "
                  f"rh {own['rh']['n_vert_source']} -> {own['rh']['n_vert']}")
        elif mesh_there:
            own = {h: {"file": f"mesh/{pid}_{h}.gii"} for h in ("lh", "rh")}
        elif args.own_brain and subj is None:
            print(f"[own brain] {pid}: no subject folder with surf/lh.pial and rh.pial - fsaverage only")
        if own:
            own["n_native"] = sum(1 for c in contacts if "nat" in c)
            if own["n_native"] < len(contacts):
                print(f"   [own brain] {pid}: {len(contacts) - own['n_native']} contacts have no native position - not drawn on the own surface")
        note, vers = "", cache.rsplit("_", 1)[-1]
        if pid in rerun:
            note = f"its data was rerun on {rerun[pid][:10]}, after cohort {vers}; the types are projected from the new data"
        elif not in_cohort:
            rules = sorted({e["rule"] for e in (tr or {}).values()})
            note = (prow.get("cohort_note") or ("excluded as a whole patient" if pid in excluded      # the page's tooltip: "Not in the clustering: <note>."
                    else f"every recorded contact is left out by a contact rule ({'; '.join(rules)})" if tr and all(rules)
                    else f"not in cohort {vers}, which it was fitted on"))
        trials = {c: (prow.get("trials", {}).get(c, {}) or {}).get("used", "") for c in CONDS}
        header = {"n": len(contacts), "n_data": n_data, "n_typed": n_typed, "n_proj": n_proj, "n_pos": len(contacts) - n_nopos,
                  "proj_r2": [r3(float(np.median(f)), 2) if f else None for f in fit],   # per solution: how well its types fit the projected contacts
                  "in_cohort": in_cohort, "state": "rerun" if pid in rerun else "" if in_cohort else "outside",
                  "note": note, "trials": trials, "reference": prow.get("reference", "")}
        listing.append({"id": pid, **{k: header[k] for k in ("n", "n_data", "n_typed", "n_proj", "n_pos", "in_cohort")}})
        if want is None or pid in want:
            files[pid] = {"patient": pid, "meta": meta_block, "header": header, "own": own, "contacts": contacts}
        else:
            bins = {k: v for k, v in bins.items() if k[0] != pid}
        print(f"[{pid}] {len(contacts):>3} contacts on the page · {n_data:>3} with an ERSP · {n_typed:>3} with a type"
              + (f" · {n_proj} with a projected type (median r2 " + " / ".join(f"{s['short']} {np.median(f):.2f}" for s, f in zip(sols, fit) if f) + ")"
                 if n_proj else "")
              + (f" · {n_close} with a closest type only" if n_close else "")
              + (f" · {n_nopos} without a position" if n_nopos else "") + ("" if in_cohort else f" · not in the cohort: {note}")
              + (" · ERSP files written here (not in the review bundle)" if local else ""))

    aside = set(rerun) | set(held)                            # their rows of the run are not used: rerun, or waiting for the bundle
    expect = [i for i in range(len(keys)) if keys[i][0] not in aside]
    missing = [keys[i] for i in expect if i not in used_rows]
    print(f"[join] {len(used_rows)} of {len(expect)} electrodes of the run found in the review bundle"
          + (f" ({len(keys) - len(expect)} more belong to {', '.join(sorted(aside & set(cohort_patients)))}: rerun or waiting)" if len(expect) < len(keys) else "")
          + (f"; missing: {missing[:12]}" if missing else ""))
    for p in problems[:40]:
        print("   [!]", p)
    if len(problems) > 40:
        print(f"   [!] ... and {len(problems) - 40} more")

    code_missing = [f for f in ("patient.js", "patient.css") if not (out / f).exists()]
    if code_missing:
        print(f"[warn] {', '.join(code_missing)} not in {out}: the pages need them (they live in the site repository)")

    stale, stale_ersp = [], []
    if out.is_dir():
        keep = {p["id"] for p in listing}
        stale = sorted(x.name for x in out.iterdir() if x.is_dir() and x.name not in keep and x.name not in ("data", SPACE_DIR)
                       and (x / "index.html").exists())
        local_now = keep - set(rev_by)                      # the patients whose ERSP files are written here
        if (out / "data" / "ersp").is_dir():                # e.g. a patient the review bundle has taken in since
            stale_ersp = sorted(x.name for x in (out / "data" / "ersp").iterdir() if x.is_dir() and x.name not in local_now)
    if stale:
        print(f"[stale] pages of patients no longer built: {' '.join(stale)}" + ("" if args.prune else "  (--prune removes them)"))
    if stale_ersp:
        print(f"[stale] data/ersp/ folders no page reads any more: {' '.join(stale_ersp)}" + ("" if args.prune else "  (--prune removes them)"))

    index = {"meta": meta_block, "patients": listing}
    if not args.write:
        size = sum(len(json.dumps(v, separators=(",", ":"))) for v in files.values())
        print(f"[plan] {len(files)} patient files ({size / 1e6:.1f} MB), {len(bins)} ERSP files written here "
              f"({sum(a.nbytes for a in bins.values()) / 1e6:.1f} MB), {len(listing)} patients on the list page -> {out}")
        print("       nothing written; --write to write")
        space_step(out, sols, cache, False, P2, pk)                  # the 3D loading space: its numbers, from the page data on the site now
        return

    for pid, obj in files.items():
        write_text(out / "data" / f"{pid}.json", json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
        write_text(out / pid / "index.html", STUB.format(pid=pid))
    for pid in sorted({k[0] for k in bins}):                 # this patient's ERSP files: the current set, nothing else
        dd = out / "data" / "ersp" / pid
        dd.mkdir(parents=True, exist_ok=True)
        now = {f"{k[1]}.bin" for k in bins if k[0] == pid}
        for f in dd.iterdir():
            if f.name not in now:
                f.unlink()
        for k, arr in bins.items():
            if k[0] == pid:
                tmp = dd / f"{k[1]}.bin.tmp"
                arr.tofile(tmp)
                os.replace(tmp, dd / f"{k[1]}.bin")
    write_text(out / "data" / "index.json", json.dumps(index, separators=(",", ":"), ensure_ascii=False))
    write_text(out / "data" / "types.json", json.dumps(types_file, separators=(",", ":")))
    items = "\n".join(f'<li><a href="{p["id"]}/">{p["id"]}</a></li>' for p in listing)
    write_text(out / "index.html", LIST.format(items=items))
    if args.prune:
        for name in stale:
            for f in (out / name / "index.html", out / "data" / f"{name}.json",
                      out / "data" / "mesh" / f"{name}_lh.gii", out / "data" / "mesh" / f"{name}_rh.gii"):
                if f.exists():
                    f.unlink()
            try:
                (out / name).rmdir()
            except OSError:
                pass
        for name in stale_ersp:
            shutil.rmtree(out / "data" / "ersp" / name, ignore_errors=True)
    digest = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()[:12]
    print(f"[written] {len(files)} patient files + stubs, {len(bins)} ERSP files, types.json, the list page and data/index.json ({digest}) -> {out}")
    space_step(out, sols, cache, True, P2, pk)                       # the 3D loading space, last: it reads the page data just written


if __name__ == "__main__":
    main()
