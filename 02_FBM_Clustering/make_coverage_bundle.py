#!/usr/bin/env python3
"""
make_coverage_bundle.py — per-vertex sampling counts for clustering_visualizer.html.

The question the page answers: at this point on the cortex, HOW WELL DID WE SAMPLE, and
of the electrodes that are here, what fraction belong to a given cluster? Every brain
figure in this project carries the caveat "dot density reflects where electrodes were
implanted, not where language is" — this makes that checkable instead of a footnote.

Why not reuse the activity-visualizer projection: that one keeps the k=4 NEAREST
contacts per vertex, so a patient count taken from it can never exceed 4 of 35 and is
useless as a probability. Here every contact within the radius of a vertex is counted,
which is what makes "fraction of patients sampled here" meaningful.

LAYOUT — the counts split into two kinds, because they have different lifetimes:

    coverage_r{R}_{lh,rh}_u8.bin          n_contacts, n_patients    SHARED by every run
    runs/<id>/clusters_r{R}_{h}_u8.bin    n_cluster_0 .. n_cluster_{K-1}    per run

Sampling depends only on where the electrodes are, so it is identical across runs and
is stored once. Only the cluster breakdown is per-run. That is what makes shipping many
runs affordable (~1.6 MB per run per radius instead of ~4.6 MB).

Everything is emitted at several radii (RADII_MM). The radius is a boxcar smoothing
kernel, not a neutral display setting: it decides how much cortex has an estimate at
all and how much evidence each estimate rests on. Shipping one radius would bake that
choice in and hide it, so the page exposes it and the reader can watch a map hold or
dissolve as it changes.

uint8 is checked, not assumed: if any count exceeds 255 the file is written as uint16
and the manifest says so, so a larger radius cannot silently wrap around.

Per vertex this gives the page everything it needs to compute both maps as plain ratios:

    coverage   P(sampled)          = n_patients / n_patients_total
    cluster k  P(cluster k | here) = n_cluster_k / (labelled contacts here)

Counts, not probabilities, are shipped on purpose: the ratio you want depends on the
question, and a stored ratio hides its own denominator.

    python make_coverage_bundle.py                    # every run, every radius
    python make_coverage_bundle.py --radii 8 12
    python make_coverage_bundle.py --run <run dir>    # just one
    python make_coverage_bundle.py --out coverage_viz_v19 --patient-share-only
    python make_coverage_bundle.py --out coverage_viz_v19 --dk-only   # the DK region fields of contacts.json only
    python make_coverage_bundle.py --out coverage_viz_v19 --typicality-only   # typicality_by_k.bin per run only
        # only patient_share_by_k.json (the run matrix's grey K) for a bundle already built
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FS = ROOT / "outputs" / "250_recon" / "fsaverage"
MESHES = FS / "meshes"
COORDS = FS / "coords" / "ALL_PATIENTS_contacts_fsaverage.csv"
OUT = FS / "coverage_viz"
CLUSTERING = ROOT / "outputs" / "clustering"
sys.path.insert(0, str(ROOT))
from functions import lf_runs   # noqa: E402  (the cohort tag: only current-cache runs are bundled)
from functions.lf_anatomy import DK_ORDER, dk_region_of   # noqa: E402  (the region rule shared with region_figures.py)
# The cuts the K control offers. Narrower than what a run's sweep holds (4..23) on
# purpose: 5..12 spans every K anyone has argued for here, and each extra cut is a
# labels vector per run to ship and a stability fit to compute.
SWEEP_KS = tuple(range(5, 13))
PART_BYTES = 4 * 1024 * 1024   # keep every emitted .bin under the 5 MB commit guard
RADII_MM = (6.0, 10.0, 15.0)   # the radius is a smoothing kernel; the page lets you vary it
DEFAULT_RADIUS = 10.0

# Tracks offered in the page's dropdown, in display order. Only the NEWEST run per track
# is bundled by default (--per-track raises it): within a track the older runs are
# superseded predecessors on smaller cohorts, and mixing cohorts silently is the exact
# problem the 1027-electrode cleanup fixed.
#
# Deliberately absent: every *_raw track (~6 GB, no consensus/ranking/stability, three of
# them pinned at K=20 = the sweep ceiling) and hierarchical/concat_rawds (K=20 for the
# same reason, and the largest payload of the set).
# The third field is the cohort IDENTITY, not its display label. It is the grouping
# key, so it has to be stable - and it must not carry an electrode count, because the
# count is a property of whatever cohort was last built. Every gated concat run said
# "1266-electrode concat cohort" while holding 1693. The count is composed back in
# after grouping, from the runs.
# THE FOUR FEATURE SETS THE PAGE SHOWS, crossed with the three methods. Keep this in step
# with FSETS in make_cluster_visualizer.py: a track missing here is invisible to the page
# however complete its runs are, which is what happened to concat_bands5 and concat_bands5z
# in September and to the whole 10-13 family until 10-16. Written as a cross product rather
# than twenty hand-maintained lines so that a missing one is visible at a glance.
#
# Retired 2026-10-16: concat_hg, concat_rawds (the pre-10-13 HFA and 15-band sets) and
# concat_bands5z (z-scored, unit "z" where the rest are dB). They duplicated the current
# four under near-identical names and their files are off main. The ungated concat_hg_all
# tracks went with them: a different cohort, no runs since archetypal analysis was dropped.
_FSET_LABEL = [
    ("concat_bands2",  "2 bands (v16)"),
    ("concat_bands5",  "5 bands (v16)"),
    ("concat_bands15", "15 bands (v16)"),
    ("concat_hfa",     "HFA only (v16)"),
    # the band-equalised variants of the 15-band set (2026-11-02): fitted with convex NMF and
    # k-means only, so their Ward cells read "not published" on the page
    ("concat_bands15z", "15 bands, each z-scored (v17)"),
    ("concat_bands15s", "15 bands, per-band shape (v17)"),
    # the scaling grid of 2026-11-20 (DATASETS_v17_v18.md 3.4), fitted by all three methods
    ("concat_bands15t",  "15 bands, ternary map"),
    ("concat_bands15n",  "15 bands, noise-normalised"),
    ("concat_bands15nu", "15 bands, noise-normalised, unit length"),
    ("concat_bands5s",   "5 bands, per-band shape"),
    ("concat_bands5n",   "5 bands, noise-normalised"),
    ("concat_bands5nu",  "5 bands, noise-normalised, unit length"),
    ("concat_hfas",      "HFA only, shape"),
    # the 2D shape sets (2026-11-21): dct = the low cosine block of the n image, grad = smoothed map +
    # d/dt + d/df, mom = moments per phase and sign; grad and mom have no band x time matrix, so the
    # page draws their centroids on another representation
    ("concat_bands15dct",  "15 bands, 2D DCT block"),
    ("concat_bands15grad", "15 bands, smoothed map + gradients"),
    ("concat_bands15mom",  "15 bands, moments per phase and sign"),
]
_METHOD_LABEL = [
    ("cnmf", "Convex NMF"), ("kmeans", "K-means"), ("hierarchical", "Ward"),
]
TRACKS = [(f"{m}/{f}", f"{ml} · {fl}", "gated concat cohort")
          for f, fl in _FSET_LABEL for m, ml in _METHOD_LABEL]

# runs known to be unusable; see the scout notes in the commit message
SKIP_RUNS = {
    "20260731_174851",   # no recon/ at all
    "20260802_220854",   # empty dir
    "20260525_171725",   # only Thumbs.db
    "20260728_110801",   # 10 orphan recon dirs from a stale K=10 render, but K=5
}


# Patient colours copied from the MOBA palette (lorafanda.github.io/colors_config.json)
# so one patient is the same colour in both tools. MOBA indexes by the patient's
# alphabetical position WITHIN its id-prefix group, which is reproduced here.
PALETTE = {
    "EL": [
        "#0000ff",
        "#00bfff",
        "#00ffff",
        "#008080",
        "#008000",
        "#00ff00",
        "#b0e0e6",
        "#228b22",
        "#e0ffff",
        "#556b2f"
    ],
    "PAT": [
        "#8a2be2",
        "#ff00ff",
        "#ff1493",
        "#dc143c",
        "#ffc0cb",
        "#ff0000",
        "#d2691e",
        "#ffd700",
        "#800080",
        "#8b4513",
        "#fffacd",
        "#fff0f5",
        "#00ff00",
        "#b0e0e6",
        "#228b22",
        "#e0ffff"
    ],
    "MICRO": [
        "#000080",
        "#2f4f4f",
        "#000000",
        "#8b0000",
        "#556b2f"
    ]
}


# ── the largest single-patient share per cut and loading gate (2026-11-30) ────────────
# patient_share_by_k.json, ONE file per bundle: for every run, every K of its sweep and every
# stop of the page's minimum-loading slider (0, 0.05 .. 0.90), the cluster whose members are
# most one patient's - [share, cluster id, patient, gated size]. The page's run matrix reads
# it for the grey K in each cell: the highest K at which no cluster is over half one patient
# (the chips' red-star rule), following the slider. Counted over the run's ROWS, so a patient
# without fsaverage coordinates (EL056, PAT_6717 on v18 / v19) counts here although the page
# cannot draw him and the chips' star never sees him; the gate test is the page's own (a
# contact whose top loading, 3 decimals, is below the stop is not counted).
SHARE_GATES = tuple(range(0, 95, 5))     # the slider's stops, in percent (step 5, max 90)


def _share_rows(lab: np.ndarray, top, gates, patient: np.ndarray) -> list:
    """One [share, cluster, patient, n] per gate: the cluster whose gated members are most one
    patient's. top = the top loading per row (3 decimals) or None (no gate); an empty cluster is
    skipped; None where no cluster has a gated member."""
    rows = []
    for g in gates:
        keep = np.ones(len(lab), bool) if top is None else (top >= g / 100 - 1e-9)
        best = None
        for j in np.unique(lab[keep]):
            m = keep & (lab == j)
            n = int(m.sum())
            if not n:
                continue
            vc = pd.Series(patient[m]).value_counts()
            share = float(vc.iloc[0]) / n
            if best is None or share > best[0]:
                best = [round(share, 3), int(j), str(vc.index[0]), n]
        rows.append(best)
    return rows


def published_cut(lab: pd.DataFrame, ccol: str, k: int) -> tuple:
    """(labels, top loading or None, K) of the published cut, from labels.csv: the cluster column and,
    for convex NMF, the w0..wK-1 columns (a hard partition has none and gets no gate). Rows without
    a label are dropped together with their patient (the caller passes the mask through)."""
    wcols = sorted((c for c in lab.columns if c.startswith("w") and c[1:].isdigit()),
                   key=lambda c: int(c[1:]))
    top = lab[wcols].max(axis=1).to_numpy(float) if wcols else None
    return (pd.to_numeric(lab[ccol], errors="coerce").to_numpy(float), top, int(k))


def patient_share_by_k(patient: np.ndarray, sw: pd.DataFrame, gdir: Path | None, ks,
                       pub: tuple | None = None) -> dict:
    """{"gates": [percent, ..], "ks": [..], "by_k": {K: one [share, cluster, patient, n] per gate},
        "published": {"k", "gates", "rows"}}.

    patient: one id per row of the run; sw: cluster_labels_by_k.csv (k_N columns, the same row
    order); gdir: loadings_by_k/ with G_kNN.npy (row-normalised), or None for a hard partition,
    which gets one entry per K (every contact counts at every stop). pub = published_cut(): the
    cut the page shows at the run's published K - for convex NMF the sweep's cut at that K is
    another fit (sweep_decomposition at 1000 iterations vs run_decomposition at 300), so the
    page reads the published rows there and the sweep's rows at every other K.
    """
    has_g = gdir is not None and any((gdir / f"G_k{int(k):02d}.npy").exists() for k in ks)
    gates = list(SHARE_GATES) if has_g else [0]
    by_k, ks_have = {}, []
    for kk in ks:
        col = f"k_{int(kk)}"
        if col not in sw.columns:
            continue
        lab = sw[col].to_numpy()
        top = None
        if has_g:
            gp = gdir / f"G_k{int(kk):02d}.npy"
            if gp.exists():
                G = np.load(gp)
                if len(G) == len(lab):
                    top = np.round(G.max(axis=1), 3)
        by_k[str(int(kk))] = _share_rows(lab, top, gates, patient)
        ks_have.append(int(kk))
    out = {"gates": gates, "ks": ks_have, "by_k": by_k,
           "n_rows": int(len(patient)), "n_patients": int(len(set(patient.tolist())))}
    if pub is not None:
        plab, ptop, pk = pub
        ok = ~np.isnan(plab)
        pgates = list(SHARE_GATES) if ptop is not None else [0]
        out["published"] = {
            "k": int(pk), "gates": pgates,
            "rows": _share_rows(plab[ok].astype(int), None if ptop is None else np.round(ptop[ok], 3),
                                pgates, patient[ok])}
    return out


def write_patient_share(out: Path, runs: dict) -> None:
    doc = {"generated": pd.Timestamp.today().strftime("%Y-%m-%d"),
           "rule": "per run, per K of the sweep and per stop of the minimum-loading slider (gates, "
                   "percent of the top loading): the cluster whose members are most one patient's, "
                   "[share, cluster id, patient, gated size]; over ALL rows of the run, contacts "
                   "without coordinates included; one entry per K where the run has no loadings; "
                   "'published' = the same for the published cut (labels.csv), which the page shows "
                   "at the run's published K",
           "runs": runs}
    (out / "patient_share_by_k.json").write_text(json.dumps(doc), encoding="utf-8")
    kb = (out / "patient_share_by_k.json").stat().st_size / 1024
    print(f"  patient_share_by_k.json: {len(runs)} runs, {kb:.0f} kB")


def patient_share_only(out: Path) -> int:
    """patient_share_by_k.json for a bundle already built: its manifest's runs, nothing else touched."""
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    runs, skipped = {}, []
    for r in man["runs"]:
        d = CLUSTERING / r["path"]
        try:
            lab = pd.read_csv(d / "labels.csv")
            sw = pd.read_csv(d / "cluster_labels_by_k.csv")
        except Exception as e:                                   # noqa: BLE001
            skipped.append(f"{r['id']}: {e}")
            continue
        if len(sw) != len(lab) or ("sample_idx" in sw and "sample_idx" in lab and not np.array_equal(
                sw["sample_idx"].to_numpy(), lab["sample_idx"].to_numpy())):
            skipped.append(f"{r['id']}: cluster_labels_by_k.csv rows do not match labels.csv")
            continue
        gdir = d / "loadings_by_k"
        ks = (r.get("sweep") or {}).get("ks") or list(SWEEP_KS)
        ccol = next(c for c in lab.columns if c.startswith("cluster_") and not c.endswith("_ranked"))
        e = patient_share_by_k(lab["patient_id"].astype(str).to_numpy(), sw,
                               gdir if gdir.is_dir() else None, ks,
                               pub=published_cut(lab, ccol, r["k"]))
        runs[r["id"]] = e
        clean = [k for k in e["ks"] if e["by_k"][str(k)][0] and e["by_k"][str(k)][0][0] <= 0.5]
        print(f"    {r['id']}: {len(e['gates'])} gate(s), K {e['ks'][0]}-{e['ks'][-1]}; "
              f"no gate: no cluster over half one patient at K {clean or '-'}")
    write_patient_share(out, runs)
    for s in skipped:
        print(f"  !! skipped {s}")
    print(f"  -> {out / 'patient_share_by_k.json'}")
    return 0


# ── typicality: how far a row is from its cluster's centroid (2026-12-03) ─────────────────────
# The page sizes a contact by it ("size = how typical of its cluster"): the diagonal Mahalanobis distance -
# each feature divided by the cluster's own SD, averaged over the features - ranked within the cluster, so it
# is comparable across K and across feature sets. One row per sweep K plus the published cut (labels.csv's
# column: for convex NMF the page shows the published fit at its K), per contact of contacts.json.
def typicality(X: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Per row: the rank (0 = closest, 1 = farthest) of its distance to its cluster's centroid; nan unlabelled."""
    out = np.full(len(X), np.nan)
    ok = np.isfinite(lab)
    for j in np.unique(lab[ok]):
        m = np.where(ok & (lab == j))[0]
        if len(m) < 3:
            out[m] = 0.5
            continue
        Z = X[m]
        sd = np.maximum(Z.std(0, ddof=1), 1e-9)
        d = np.sqrt((((Z - Z.mean(0)) / sd) ** 2).mean(1))
        out[m] = np.argsort(np.argsort(d)) / (len(m) - 1)
    return out


def write_typicality(rdir: Path, sweep_entry: dict, run: Path, sw: "pd.DataFrame", lab: "pd.DataFrame",
                     ccol: str, keys, co_keys, ks) -> None:
    X = np.load(run / "X_train.npy")
    if len(X) != len(keys):
        print(f"      !! {run.name}: X_train has {len(X)} rows vs {len(keys)} labels - typicality skipped")
        return
    cuts = [(str(k), sw[f"k_{k}"].to_numpy(float)) for k in ks if f"k_{k}" in sw.columns]
    cuts.append(("published", pd.to_numeric(lab[ccol], errors="coerce").to_numpy(float)))
    rows, names = [], []
    for name, labv in cuts:
        t = typicality(X, labv)
        per = {}
        for key, v in zip(keys, t):
            if v == v and key not in per:
                per[key] = v
        vals = pd.Series(co_keys).map(per)
        rows.append(np.where(vals.notna(), np.round(vals.fillna(0) * 200), 255).astype(np.uint8))
        names.append(name)
    verified = np.stack(rows)
    (rdir / "typicality_by_k.bin").write_bytes(verified.tobytes())
    sweep_entry["typicality"] = "typicality_by_k.bin"
    sweep_entry["typicality_rows"] = names
    sweep_entry["typicality_scale"] = 200


def write_rows(rdir: Path, sweep_entry: dict, keys, co_keys) -> None:
    """rows.bin: each contact's row in the run (uint16, 65535 = not in the run), the link from contacts.json to
    the centroid bundle's rows (x_<set>.bin, <run>.w.bin), so the page can read a contact's full loadings on
    every component - its membership in several clusters (2026-12-03)."""
    row_of = {}
    for i, k in enumerate(keys):
        row_of.setdefault(k, i)
    rows = np.array([row_of.get(k, 65535) for k in co_keys], dtype="<u2")
    (rdir / "rows.bin").write_bytes(rows.tobytes())
    sweep_entry["rows"] = "rows.bin"


def typicality_only(out: Path) -> int:
    """typicality_by_k.bin for a bundle already built: every manifest run with a sweep; the manifest is rewritten."""
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    co_all = pd.read_csv(COORDS).dropna(subset=["x", "y", "z"]).reset_index(drop=True)
    co_keys = [f"{p}|{norm(n)}" for p, n in zip(co_all["patient"], co_all["name"])]
    n = 0
    for r in man["runs"]:
        if not r.get("sweep"):
            continue
        run = CLUSTERING / r["path"]
        lab = pd.read_csv(run / "labels.csv")
        sw = pd.read_csv(run / "cluster_labels_by_k.csv")
        if len(sw) != len(lab):
            print(f"  !! {r['id']}: sweep rows do not match labels.csv - skipped")
            continue
        ccol = next(c for c in lab.columns if c.startswith("cluster_") and not c.endswith("_ranked"))
        keys = [f"{p}|{norm(e)}" for p, e in zip(lab["patient_id"], lab["electrode"])]
        write_typicality(out / r["dir"], r["sweep"], run, sw, lab, ccol, keys, co_keys, r["sweep"]["ks"])
        write_rows(out / r["dir"], r["sweep"], keys, co_keys)
        n += 1
        print(f"    {r['id']}: {len(r['sweep']['typicality_rows'])} cuts")
    (out / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"  -> {n} runs, manifest rewritten: {out / 'manifest.json'}")
    return 0


def norm(s) -> str:
    return "" if s is None else str(s).replace("_", "").replace("-", "").upper()


REVIEW_CONTACTS = FS / "activity_viz" / "review" / "contacts.json"
PATIENT_META = Path(__file__).resolve().parent / "patient_meta.csv"


def _strict(s) -> str:
    """The LM review bundle's norm_el: strip everything that is not alphanumeric.

    coverage's own norm() keeps more characters, so the two tables only line up under
    the stricter of the two - which is why the join is done with this one on both sides.
    """
    return re.sub(r"[^A-Za-z0-9]", "", str(s)).upper()


def add_dk_fields(cj: dict, co_all: "pd.DataFrame") -> None:
    """The Desikan-Killiany region per contact, for the page's "by DK region" colouring (2026-12-02).

    dk[i] = index into dk_regions (DK_ORDER) or -1, by the rule member_measures/region_figures.py draws with
    (lf_anatomy.dk_region_of: the largest-weight cortical label of the contact's BIDS electrodes.tsv row, or the
    parcel whose white matter it sits in where there is none, read from the LM review bundle's contacts.json);
    dk_colours = FreeSurfer's colour table from the fsaverage annot.
    """
    if not REVIEW_CONTACTS.exists():
        print(f"  DK regions: SKIPPED, no {REVIEW_CONTACTS.name}")
        return
    rows = json.loads(REVIEW_CONTACTS.read_text(encoding="utf-8"))
    rows = rows if isinstance(rows, list) else list(rows.values())[0]
    raw = {f"{r['patient']}|{_strict(r['name'])}": (r.get("native") or {}).get("raw") for r in rows}
    idx = {name: i for i, name in enumerate(DK_ORDER)}
    keys = [f"{p}|{_strict(n)}" for p, n in zip(co_all["patient"], co_all["name"])]
    cj["dk_regions"] = list(DK_ORDER)
    cj["dk"] = [idx.get(dk_region_of(raw.get(k)), -1) for k in keys]
    try:
        import nibabel.freesurfer.io as fsio
        from functions import lf_recon_shared_config as RC
        _, ctab, names = fsio.read_annot(str(Path(RC.FSAVERAGE_DIR) / "label" / "lh.aparc.annot"))
        names = [n.decode() for n in names]
        cj["dk_colours"] = {n: [int(v) for v in ctab[i, :3]] for i, n in enumerate(names) if n in idx}
    except Exception as e:                                       # noqa: BLE001
        print(f"  DK colours: SKIPPED ({e})")
    print(f"  DK regions: {sum(1 for v in cj['dk'] if v >= 0)}/{len(keys)} contacts")


def dk_only(out: Path) -> int:
    """Add the DK fields to a bundle's contacts.json already built; its contacts are the coordinate table's rows."""
    cj = json.loads((out / "contacts.json").read_text(encoding="utf-8"))
    co_all = pd.read_csv(COORDS).dropna(subset=["x", "y", "z"]).reset_index(drop=True)
    if list(co_all["patient"].astype(str)) != list(cj["patient"]):
        raise SystemExit(f"{out.name}/contacts.json ({len(cj['patient'])} contacts) is not the coordinate table "
                         f"({len(co_all)}) - rebuild the bundle")
    add_dk_fields(cj, co_all)
    (out / "contacts.json").write_text(json.dumps(cj), encoding="utf-8")
    print(f"  -> {out / 'contacts.json'}")
    return 0


def add_report_fields(cj: dict, co_all: "pd.DataFrame") -> None:
    """Native anatomy per contact, and centre / task language per patient.

    The report draws three bars from these: patients by centre, patients by task
    language, and each cluster's native regions. Both sources are optional - a missing
    one leaves the field out and the report simply does not draw that bar.

    The native label is NOT recomputed here: parsing the BIDS tissueLabel column is a
    hundred lines in make_lm_review_bundle.py and duplicating it would let the two
    disagree. This reads that bundle's contacts.json instead, which means the LM bundle
    has to be built first - make_paper2_outputs orders them that way.

    The regions go out as a vocabulary plus one index per contact: 45 distinct strings
    over 6191 contacts is 25 kB that way against 79 kB as repeated strings, and
    contacts.json is fetched on every page load.
    """
    # ---- per-contact native region
    if REVIEW_CONTACTS.exists():
        rows = json.loads(REVIEW_CONTACTS.read_text(encoding="utf-8"))
        rows = rows if isinstance(rows, list) else list(rows.values())[0]
        reg = {f"{r['patient']}|{_strict(r['name'])}": ((r.get("native") or {}).get("region") or "")
               for r in rows}
        keys = [f"{p}|{_strict(n)}" for p, n in zip(co_all["patient"], co_all["name"])]
        vals = [reg.get(k, "") for k in keys]
        vocab = sorted({v for v in vals if v})
        idx = {v: i for i, v in enumerate(vocab)}
        cj["regions"] = vocab
        cj["region"] = [idx.get(v, -1) for v in vals]          # -1 = no native label
        n = sum(1 for v in vals if v)
        print(f"  native regions: {n}/{len(vals)} contacts, {len(vocab)} distinct")
    else:
        print(f"  native regions: SKIPPED, no {REVIEW_CONTACTS.name} "
              f"(run scripts/make_lm_review_bundle.py first)")
    add_dk_fields(cj, co_all)

    # ---- per-patient centre and task language
    if PATIENT_META.exists():
        meta = pd.read_csv(PATIENT_META)
        out = {}
        for r in meta.itertuples():
            lang = "" if (not isinstance(r.language, str) or not r.language.strip()) else r.language
            out[str(r.patient)] = {"centre": str(r.centre), "lang": lang}
        cj["patient_meta"] = out
        pats = {str(p) for p in co_all["patient"]}
        known = sum(1 for p in pats if out.get(p, {}).get("lang"))
        print(f"  patient meta: {len(pats & set(out))}/{len(pats)} patients, "
              f"language known for {known}")
    else:
        print(f"  patient meta: SKIPPED, no {PATIENT_META.name} "
              f"(run make_patient_meta.py --write)")


def write_counts(arr: np.ndarray, path_stem: Path) -> tuple[str, str]:
    """Write as uint8 when it fits, uint16 otherwise. Returns (filename, dtype)."""
    if int(arr.max()) < 256:
        f = path_stem.with_name(path_stem.name + "_u8.bin")
        arr.astype(np.uint8).tofile(f)
        return f.name, "uint8"
    f = path_stem.with_name(path_stem.name + "_u16.bin")
    arr.astype(np.uint16).tofile(f)
    return f.name, "uint16"


def write_neighbour_index(verts_by_hemi, xyz, hemi, radii, out: Path) -> dict:
    """Which contacts lie within R mm of each vertex, as CSR - and nothing about K.

    The per-run clusters_*.bin files are K-shaped: K bytes per vertex, so K=6 costs
    5.9 MB and K=23 costs 22.6 MB, per run. That is affordable while a run publishes one
    K and impossible the moment a K control exists - K=5..12 across six runs would be
    roughly 380 MB.

    This is the same neighbourhood, stored once. It is pure geometry: it does not depend
    on K, on the clustering, or on which run is being viewed, so ONE copy serves every
    cut of every run, now and later. Measured on this cohort it is 44 MB for all three
    radii against 116 MB of per-run counts it can replace.

    Layout, per radius per hemisphere:
        nbr_r{R}_{h}_off.bin   uint32, nverts+1   CSR row offsets
        nbr_r{R}_{h}_idx.bin   uint16, nnz        GLOBAL contact indices

    Global rather than per-hemisphere indices so a reader never needs a second mapping
    table; there are 5247 contacts, comfortably inside uint16.
    """
    from scipy.spatial import cKDTree
    out.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=float)
    hemi = np.asarray(hemi)
    if len(xyz) > 65535:
        raise SystemExit(f"  !! {len(xyz)} contacts exceeds uint16 - widen nbr idx dtype")

    index = {}
    for h in ("lh", "rh"):
        gidx = np.where(hemi == h)[0].astype(np.uint16)
        tree = cKDTree(xyz[gidx])
        V = verts_by_hemi[h]
        for r in radii:
            nb = tree.query_ball_point(V, r=r)
            lens = np.fromiter((len(x) for x in nb), dtype=np.int64, count=len(nb))
            off = np.zeros(len(nb) + 1, dtype=np.uint32)
            off[1:] = np.cumsum(lens).astype(np.uint32)
            flat = (np.concatenate([np.asarray(x, dtype=np.int64) for x in nb])
                    if off[-1] else np.zeros(0, dtype=np.int64))
            idx = gidx[flat] if len(flat) else np.zeros(0, dtype=np.uint16)
            fo = out / f"nbr_r{r:g}_{h}_off.bin"
            off.tofile(fo)
            # SPLIT. r=15 lh is 7.6M pairs = 15 MB in one file, and .githooks/pre-commit
            # refuses anything over 5 MB - a guard worth keeping rather than bypassing,
            # since it is the only thing standing between this repo and render bloat.
            # Parts concatenate back to one Uint16Array in the reader.
            iu = idx.astype(np.uint16)
            per = PART_BYTES // 2
            parts = []
            n_parts = max(1, -(-len(iu) // per))
            for j in range(n_parts):
                fp = out / f"nbr_r{r:g}_{h}_idx.p{j:02d}.bin"
                iu[j * per:(j + 1) * per].tofile(fp)
                parts.append(fp.name)
            index.setdefault(f"{r:g}", {})[h] = {
                "off": fo.name, "idx_parts": parts,
                "n_vertices": int(len(nb)), "nnz": int(off[-1]),
            }
            mb = (fo.stat().st_size + sum((out / q).stat().st_size for q in parts)) / 1048576
            print(f"    index r{r:g} {h}: {int(off[-1]):,} pairs, {mb:.1f} MB "
                  f"in {len(parts)} part(s)")
    return index


def discover_runs(explicit: str | None, per_track: int) -> list[tuple[str, str, str, Path]]:
    """-> [(track_key, track_label, cohort, run_dir), ...] newest first within each track."""
    meta = {k: (lbl, coh) for k, lbl, coh in TRACKS}
    if explicit:
        d = Path(explicit).resolve()
        try:
            key = "/".join(d.relative_to(CLUSTERING).parts[:2])
        except ValueError:
            key = "custom"
        lbl, coh = meta.get(key, (key, ""))
        return [(key, lbl, coh, d)]

    found = []
    for key, label, cohort in TRACKS:
        rd = CLUSTERING / key / "runs"
        if not rd.is_dir():
            continue
        kept, skipped = 0, []
        for d in sorted((p for p in rd.iterdir() if p.is_dir()),
                        key=lambda p: p.name, reverse=True):
            if d.name in SKIP_RUNS or not (d / "labels.csv").exists():
                continue
            # the cohort tag (2026-09-30): only runs of the current cache reach the bundle,
            # so the visualizer never shows a previous cohort as if it were this one
            if lf_runs.run_cache(d) != lf_runs.current_cache():
                skipped.append(f"{d.name} ({lf_runs.run_cache(d) or 'no tag'})")
                continue
            found.append((key, label, cohort, d))
            kept += 1
            if kept >= per_track:
                break
        if skipped and not kept:
            print(f"  [runs] {key}: no run of {lf_runs.current_cache()} - skipped {', '.join(skipped[:3])}"
                  f"{' ...' if len(skipped) > 3 else ''}")
    if not found and not explicit:
        raise SystemExit(f"no run of the current cache {lf_runs.current_cache()} in any track - fit first "
                         "(240 / 241 / 242, publish_decomposition.py)")
    return found


def git_tracked() -> set[str]:
    """Paths git actually has, as repo-relative posix strings.

    The page fetches figures over raw.githubusercontent, so a file that exists on this
    share but was never committed is a 404 waiting to happen. Advertising only tracked
    files turns that into a figure that is absent from the PDF rather than a broken one.
    An empty set (git unavailable) disables the filter rather than dropping everything.
    """
    import subprocess
    try:
        out = subprocess.run(
            ["git", "ls-files", "--", "02_FBM_Clustering/outputs/clustering"],
            cwd=ROOT.parent, capture_output=True, text=True, timeout=120, check=True).stdout
        return set(out.splitlines())
    except Exception as e:                                   # noqa: BLE001
        print(f"  (git ls-files unavailable: {e}; shipping all figures found on disk)")
        return set()


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--radii", type=float, nargs="+", default=list(RADII_MM))
    ap.add_argument("--run", default=None, help="one clustering run dir (default: newest per track)")
    ap.add_argument("--per-track", type=int, default=1, help="how many runs per track to bundle")
    ap.add_argument("--out", default=None,
                    help="bundle folder under fsaverage/ (default coverage_viz; the v18 / v19 recipes set OUT)")
    ap.add_argument("--patient-share-only", action="store_true",
                    help="write only patient_share_by_k.json for the bundle's manifest runs (the run matrix's grey K)")
    ap.add_argument("--dk-only", action="store_true",
                    help="add the Desikan-Killiany fields (dk, dk_regions, dk_colours) to the bundle's contacts.json")
    ap.add_argument("--typicality-only", action="store_true",
                    help="write typicality_by_k.bin and rows.bin for every run of the bundle's manifest (the page's "
                         "contact size, and its link to the centroid bundle's full loadings)")
    a = ap.parse_args()
    if a.out:
        OUT = FS / a.out
    if a.patient_share_only:
        return patient_share_only(OUT)
    if a.dk_only:
        return dk_only(OUT)
    if a.typicality_only:
        return typicality_only(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    import nibabel as nib
    from scipy.spatial import cKDTree

    runs = discover_runs(a.run, a.per_track)
    tracked = git_tracked()
    if not runs:
        print("  no runs found", file=sys.stderr)
        return 1

    co_all = pd.read_csv(COORDS).dropna(subset=["x", "y", "z"])
    co_all["key"] = [f"{p}|{norm(n)}" for p, n in zip(co_all["patient"], co_all["name"])]
    co_all["hemi1"] = co_all["hemi"].astype(str).str.upper().str[0]

    # ── read every run's labels first, because the PATIENT SET is what defines a cohort
    #
    # The coordinate file carries 35 patients, but only the ones that actually entered a
    # run are part of FBM. Counting the other 9 inflated both the numerator and the
    # denominator of every coverage map. Coverage is therefore computed per cohort, over
    # that cohort's contacts only, against that cohort's patient count.
    loaded = []
    for key, label, cohort_name, run in runs:
        try:
            lab = pd.read_csv(run / "labels.csv")
            ccol = next(c for c in lab.columns
                        if c.startswith("cluster_") and not c.endswith("_ranked"))
        except Exception as e:                                   # noqa: BLE001
            print(f"  !! skip {key}/{run.name}: {e}")
            continue
        clusters = sorted(int(c) for c in lab[ccol].dropna().unique())
        if not clusters:
            print(f"  !! skip {key}/{run.name}: no cluster labels")
            continue
        lab["key"] = [f"{p}|{norm(e)}" for p, e in zip(lab["patient_id"], lab["electrode"])]
        pats = frozenset(str(p) for p in lab["patient_id"].dropna().unique())
        loaded.append(dict(key=key, label=label, cohort_name=cohort_name, run=run,
                           lab=lab, ccol=ccol, clusters=clusters, pats=pats))

    if not loaded:
        print("  no usable runs", file=sys.stderr)
        return 1

    # Group runs that share a patient set AND a declared cohort name. The patient set
    # alone was enough while every cohort differed by which patients were in it, and it is
    # not enough any more: concat_hg_all has the SAME 27 patients as the gated concat
    # cohort but 2946 electrodes instead of 1266, so grouping on patients alone merged
    # them and every ungated run was labelled "1266-electrode concat cohort".
    #
    # The coverage NUMBERS were not affected, and it is worth being precise about why:
    # coverage is computed from the cohort patients' contacts in the coordinate file, not
    # from the electrode subset a run happens to cluster, so both cohorts legitimately
    # give 1748 lh / 1863 rh. What was wrong was the identity and the label the report
    # prints - a 2946-electrode run describing itself as the 1266-electrode cohort.
    cohorts, order = {}, []
    for L in loaded:
        cid = next((c for c in order if cohorts[c]["pats"] == L["pats"]
                    and cohorts[c]["identity"] == L["cohort_name"]), None)
        if cid is None:
            cid = f"cohort{len(order) + 1}_n{len(L['pats'])}"
            cohorts[cid] = {"pats": L["pats"], "identity": L["cohort_name"],
                            "label": L["cohort_name"], "runs": []}
            order.append(cid)
        cohorts[cid]["runs"].append(L)
        L["cohort_id"] = cid

    # THE DISPLAYED LABEL IS COMPOSED HERE, from the runs that ended up in the cohort,
    # so it cannot describe a cohort size that no longer exists. Runs in one cohort share
    # an electrode set; if they somehow do not, say so rather than picking one count and
    # presenting it as the cohort's.
    for cid in order:
        c = cohorts[cid]
        # len(lab), not L["n_electrodes"]: that key is only added later, when the
        # manifest entry is built, and this runs before it
        ns = sorted({int(len(L["lab"])) for L in c["runs"] if L.get("lab") is not None})
        if len(ns) == 1:
            c["label"] = f"{ns[0]}-electrode {c['identity']}"
        elif ns:
            c["label"] = (f"{c['identity']} ({min(ns)}-{max(ns)} electrodes, "
                          f"NOT one electrode set)")
            print(f"  !! {cid}: runs disagree on electrode count {ns} - they should not "
                  f"share a cohort", file=sys.stderr)
        else:
            c["label"] = c["identity"]

    print(f"  {len(loaded)} run(s), {len(order)} cohort(s), radii {[f'{r:g}' for r in a.radii]}")
    for cid in order:
        c = cohorts[cid]
        print(f"    {cid}: {len(c['pats'])} patients, {len(c['runs'])} run(s) — {c['label']}")

    nverts = {}
    verts_by_hemi = {}
    for h in ("lh", "rh"):
        v = nib.load(str(MESHES / f"fsaverage_{h}.gii")).darrays[0].data.astype(float)
        verts_by_hemi[h] = v
        nverts[h] = int(len(v))

    manifest_cohorts = {}
    contacts_json = {"xyz": [], "hemi": [], "patient": [], "cohorts": {}, "runs": {}}
    # one global contact table; each cohort names the indices it owns
    co_all = co_all.reset_index(drop=True)
    contacts_json["xyz"] = [[round(float(r.x), 1), round(float(r.y), 1), round(float(r.z), 1)]
                            for r in co_all.itertuples()]
    contacts_json["hemi"] = ["lh" if r == "L" else "rh" for r in co_all["hemi1"]]
    contacts_json["patient"] = [str(p) for p in co_all["patient"]]
    add_report_fields(contacts_json, co_all)

    # ── K-independent neighbourhood index, written once for every run and every K
    print("  neighbourhood index (shared by every run and every K):")
    # FULL-PRECISION coordinates, not contacts_json["xyz"]. That one is rounded to
    # 0.1 mm for transport, and rounding moves contacts across the radius boundary: built
    # from it, the index disagreed with the counts by up to 27 at r=15.
    nbr_index = write_neighbour_index(
        verts_by_hemi, co_all[["x", "y", "z"]].to_numpy(float),
        np.asarray(["lh" if t == "L" else "rh" for t in co_all["hemi1"]]),
        a.radii, OUT)

    total_mb = 0.0
    for cid in order:
        C = cohorts[cid]
        sel = co_all[co_all["patient"].astype(str).isin(C["pats"])].reset_index()
        contacts_json["cohorts"][cid] = [int(i) for i in sel["index"]]
        pat_codes = {p: i for i, p in enumerate(sorted(sel["patient"].astype(str).unique()))}
        n_pat = len(C["pats"])

        near, subs, cov_entry = {}, {}, {}
        for h, tag in (("lh", "L"), ("rh", "R")):
            sub = sel[sel["hemi1"] == tag].reset_index(drop=True)
            subs[h] = sub
            tree = cKDTree(sub[["x", "y", "z"]].to_numpy())
            pc = sub["patient"].astype(str).map(pat_codes).to_numpy()
            near[h] = {}
            for r in a.radii:
                nb = tree.query_ball_point(verts_by_hemi[h], r=r)
                near[h][r] = nb
                cov = np.zeros((nverts[h], 2), dtype=np.int32)
                for v, hits in enumerate(nb):
                    if hits:
                        cov[v, 0] = len(hits)
                        cov[v, 1] = len(set(pc[hits]))
                fn, dt = write_counts(cov, OUT / f"coverage_{cid}_r{r:g}_{h}")
                pct = 100 * float((cov[:, 1] > 0).mean())
                cov_entry.setdefault(f"{r:g}", {})[h] = {
                    "file": fn, "dtype": dt,
                    "pct_vertices_sampled": round(pct, 1),
                    "max_patients_at_a_vertex": int(cov[:, 1].max()),
                    "max_contacts_at_a_vertex": int(cov[:, 0].max())}
                total_mb += (OUT / fn).stat().st_size / 1e6
            print(f"    {cid} {h}: {len(sub)} contacts | " +
                  " ".join(f"r{r:g}={cov_entry[f'{r:g}'][h]['pct_vertices_sampled']:.0f}%"
                           for r in a.radii))

        manifest_cohorts[cid] = {
            "label": C["label"],
            "patients": sorted(C["pats"]),
            "n_patients": n_pat,
            "n_contacts": int(len(sel)),
            "coverage": cov_entry,
        }

        # ── per-run cluster counts, on this cohort's neighbourhoods
        for L in C["runs"]:
            lab, ccol, clusters = L["lab"], L["ccol"], L["clusters"]
            cidx = {k: i for i, k in enumerate(clusters)}
            # one electrode can carry several labels (per-condition runs); every row counts
            clu_of = lab.dropna(subset=[ccol]).groupby("key")[ccol].apply(
                lambda s: [int(v) for v in s]).to_dict()
            multi = int((lab.groupby("key")[ccol].nunique() > 1).sum())
            unit = "electrode" if int(lab.groupby("key")[ccol].size().max()) == 1 \
                else "electrode x condition"

            rdir = OUT / "runs" / f"{L['key'].replace('/', '__')}__{L['run'].name}"
            rdir.mkdir(parents=True, exist_ok=True)
            files, mb = {}, 0.0
            matched = n_samples = 0
            for h, tag in (("lh", "L"), ("rh", "R")):
                lists = subs[h]["key"].map(clu_of).to_numpy()
                matched += int(sum(1 for x in lists if isinstance(x, list)))
                n_samples += int(sum(len(x) for x in lists if isinstance(x, list)))
                for r in a.radii:
                    arr = np.zeros((nverts[h], len(clusters)), dtype=np.int32)
                    for v, hits in enumerate(near[h][r]):
                        for i in hits:
                            lb = lists[i]
                            if isinstance(lb, list):
                                for c in lb:
                                    arr[v, cidx[c]] += 1
                    fn, dt = write_counts(arr, rdir / f"clusters_r{r:g}_{h}")
                    files.setdefault(f"{r:g}", {})[h] = {"file": fn, "dtype": dt}
                    mb += (rdir / fn).stat().st_size / 1e6
            total_mb += mb

            # patient composition, for the pie charts: how many samples each patient
            # contributed to each cluster, and to the run overall
            comp = {}
            for k in clusters:
                vc = lab.loc[lab[ccol] == k, "patient_id"].astype(str).value_counts()
                comp[str(k)] = {p: int(n) for p, n in vc.items()}
            run_pat_totals = {p: int(n) for p, n in
                              lab["patient_id"].astype(str).value_counts().items()}

            L["entry"] = {
                "id": f"{L['key'].replace('/', '__')}__{L['run'].name}",
                "track": L["key"], "track_label": L["label"],
                "cohort": C["label"], "cohort_id": cid,
                "run": L["run"].name,
                "path": f"{L['key']}/runs/{L['run'].name}",
                "dir": f"runs/{L['key'].replace('/', '__')}__{L['run'].name}",
                "k": len(clusters), "clusters": clusters,
                "n_electrodes": int(len(lab)),
                "n_contacts_with_cluster": matched,
                "n_samples_with_cluster": n_samples,
                "unit": unit,
                "n_electrodes_multilabel": multi,
                "n_patients_run": int(lab["patient_id"].nunique()),
                "cluster_sizes": {str(k): int((lab[ccol] == k).sum()) for k in clusters},
                "cluster_patients": {str(k): int(lab.loc[lab[ccol] == k, "patient_id"].nunique())
                                     for k in clusters},
                "cluster_patient_counts": comp,
                "patient_totals": run_pat_totals,
                "counts": files,
                "figures": run_figures(L["run"], clusters, tracked, len(clusters)),
            }
            e = L["entry"]
            print(f"      {L['key']}/{L['run'].name}: K={e['k']}, {e['n_electrodes']} rows "
                  f"[{unit}], {matched} contacts / {n_samples} samples"
                  f"{f', {multi} multi-label' if multi else ''} | {mb:.1f} MB")

    # per-run label vector over the GLOBAL contact table, for the electrode overlay
    contacts_json["loadings"] = {}
    for L in loaded:
        m = co_all["key"].map(L["lab"].dropna(subset=[L["ccol"]]).groupby("key")[L["ccol"]]
                              .apply(lambda s: sorted({int(v) for v in s})).to_dict())
        contacts_json["runs"][L["entry"]["id"]] = [
            None if not isinstance(v, list) else v for v in m]

    # RELIABILITY, where the run has it. plot_hg_timebins_test.py writes reliability.csv beside
    # a run's labels.csv (2026-10-13): 1 = the contact gets the same component from the full fit
    # and from each trial half, the halves assigned with the full fit's components held fixed;
    # 0 = it does not; absent where a half is missing. Per contact over the global table (a
    # contact with several rows is reliable only if every row is), and per cluster in the entry,
    # so a chip can show the reliable share of the dots it counts.
    contacts_json["reliability"] = {}
    share_all = {}      # run id -> patient_share_by_k(), one file for the bundle (below)
    for L in loaded:
        f = L["run"] / "reliability.csv"
        # an `if`, not a `continue`: the per-K labels and the graded membership below are
        # in this same loop and must run for every run (2026-10-13: a `continue` here
        # left 11 of 12 runs without a sweep entry, and the report without its table)
        if f.exists():
            rel = pd.read_csv(f)
            if "halves_ok" in rel:
                rel = rel[rel["halves_ok"] == 1]
            rel = rel.assign(key=[f"{p}|{norm(e)}" for p, e in zip(rel["patient_id"], rel["electrode"])])
            d = rel.groupby("key")["reliable"].min().to_dict()
            vals = co_all["key"].map(d)
            contacts_json["reliability"][L["entry"]["id"]] = [None if v != v else int(v) for v in vals]
            lr = L["lab"].merge(rel[["key", "reliable"]].drop_duplicates("key"), on="key", how="left")
            per = {str(k): round(float(lr.loc[lr[L["ccol"]] == k, "reliable"].mean()), 3) for k in L["clusters"]}
            L["entry"]["reliability"] = {
                "set": str(rel["set"].iloc[0]) if "set" in rel and len(rel) else "",
                "test_run": str(rel["test_run"].iloc[0]) if "test_run" in rel and len(rel) else "",
                "n": int(len(d)), "share": round(float(rel["reliable"].mean()), 3), "per_cluster": per,
                "definition": "same component from the full fit and from each trial half, components held fixed"}
            print(f"      {L['key']}/{L['run'].name}: reliability for {len(d)} contacts, "
                  f"{100 * rel['reliable'].mean():.0f} % reliable")

        # PER-K LABELS. Same vector as above, once per cut in the run's own sweep, so
        # the K control has something to switch to without refitting anything. Written
        # beside the run's counts rather than into contacts.json: it is only needed once
        # a run is selected, and contacts.json is fetched on every page load.
        lbk = L["run"] / "cluster_labels_by_k.csv"
        if lbk.exists():
            sw = pd.read_csv(lbk)
            if len(sw) == len(L["lab"]):
                keys = L["lab"]["key"].to_numpy()
                payload, ks_have = {}, []
                for c in sw.columns:
                    if not c.startswith("k_") or not c[2:].isdigit():
                        continue
                    kk = int(c[2:])
                    if kk not in SWEEP_KS:
                        continue
                    # a LIST, duplicates kept. On an electrode x condition run the same
                    # electrode can land in one cluster under two conditions, and the
                    # counts those files carry are per sample, not per electrode.
                    # contacts.json["runs"] dedupes to a set, which is why rebuilding a
                    # multi-label run from it undercounts; per-K labels must not repeat
                    # that.
                    per = {}
                    for key, v in zip(keys, sw[c].to_numpy()):
                        per.setdefault(key, []).append(int(v))
                    mk = co_all["key"].map({q: sorted(w) for q, w in per.items()})
                    payload[str(kk)] = [None if not isinstance(v, list) else v for v in mk]
                    ks_have.append(kk)
                # Cluster sizes and patient composition PER K, computed the same way the
                # published entry computes its own - over the run's rows, not over the
                # localised contacts. Recomputing these in the browser from
                # labels_by_k.json would silently switch denominator: this run has 1266
                # rows but only 1035 contacts with coordinates, so the sizes would not
                # sum to the run and would disagree with every published figure.
                stats = {}
                pid = L["lab"]["patient_id"].astype(str)
                for c in sw.columns:
                    if not c.startswith("k_") or not c[2:].isdigit():
                        continue
                    kk = int(c[2:])
                    if kk not in SWEEP_KS:
                        continue
                    col = sw[c].to_numpy()
                    ids = sorted({int(v) for v in col})
                    comp_k = {}
                    for j in ids:
                        vc = pid[col == j].value_counts()
                        comp_k[str(j)] = {q: int(n) for q, n in vc.items()}
                    stats[str(kk)] = {
                        "clusters": ids,
                        "cluster_sizes": {str(j): int((col == j).sum()) for j in ids},
                        "cluster_patients": {str(j): int(pid[col == j].nunique())
                                             for j in ids},
                        "cluster_patient_counts": comp_k,
                    }

                # PER-K GRADED WEIGHTS, for the runs that have them. The published
                # w0..wK-1 columns describe one cut; driving the loading gate and the
                # size/grey ramp with them at another K would size electrodes by a
                # partition that is not on screen. sweep_decomposition writes
                # loadings_by_k/G_kNN.npy, already row-normalised.
                loads = {}
                gdir = L["run"] / "loadings_by_k"
                if gdir.is_dir():
                    for kk in sorted(payload):
                        gp = gdir / f"G_k{int(kk):02d}.npy"
                        if not gp.exists():
                            continue
                        G = np.load(gp)
                        if len(G) != len(L["lab"]):
                            print(f"      !! {L['run'].name}: G_k{int(kk):02d} has {len(G)} "
                                  f"rows vs {len(L['lab'])} labels - skipped")
                            continue
                        topk = pd.Series(G.max(axis=1), index=L["lab"].index)
                        dk = (L["lab"].assign(_t=topk).dropna(subset=["_t"])
                              .groupby("key")["_t"].max().to_dict())
                        vk = co_all["key"].map(dk)
                        loads[kk] = [None if v != v else round(float(v), 3) for v in vk]

                # the largest single-patient share per cut and gate, for the run matrix
                share_all[L["entry"]["id"]] = patient_share_by_k(
                    L["lab"]["patient_id"].astype(str).to_numpy(), sw,
                    gdir if gdir.is_dir() else None, SWEEP_KS,
                    pub=published_cut(L["lab"], L["ccol"], len(L["clusters"])))

                if payload:
                    rdir = OUT / "runs" / f"{L['key'].replace('/', '__')}__{L['run'].name}"
                    rdir.mkdir(parents=True, exist_ok=True)
                    (rdir / "labels_by_k.json").write_text(json.dumps(payload),
                                                           encoding="utf-8")
                    (rdir / "sweep_stats.json").write_text(json.dumps(stats),
                                                           encoding="utf-8")
                    L["entry"]["sweep"] = {"ks": sorted(ks_have),
                                           "labels": "labels_by_k.json",
                                           "stats": "sweep_stats.json"}
                    if loads:
                        (rdir / "loadings_by_k.json").write_text(json.dumps(loads),
                                                                 encoding="utf-8")
                        L["entry"]["sweep"]["loadings"] = "loadings_by_k.json"
                    write_typicality(rdir, L["entry"]["sweep"], L["run"], sw, L["lab"], L["ccol"], keys,
                                     co_all["key"].tolist(), sorted(ks_have))
                    write_rows(rdir, L["entry"]["sweep"], keys, co_all["key"].tolist())
            else:
                print(f"      !! {L['run'].name}: sweep has {len(sw)} rows vs "
                      f"{len(L['lab'])} labels - per-K labels skipped")

        # GRADED MEMBERSHIP, where the run has it. Only the convex-NMF runs carry
        # w0..wK-1; k-means and Ward are hard partitions where every contact's
        # membership is 1.0 by construction, so exporting a loading for them would
        # invite a control that looks live and cannot mean anything.
        wcols = sorted((c for c in L["lab"].columns
                        if c.startswith("w") and c[1:].isdigit()),
                       key=lambda c: int(c[1:]))
        if not wcols:
            continue
        top = L["lab"][wcols].max(axis=1)
        d = (L["lab"].assign(_top=top).dropna(subset=["_top"])
             .groupby("key")["_top"].max().to_dict())
        vals = co_all["key"].map(d)
        contacts_json["loadings"][L["entry"]["id"]] = [
            None if v != v else round(float(v), 3) for v in vals]
        L["entry"]["has_loadings"] = True

    write_patient_share(OUT, share_all)

    manifest = {
        "radii_mm": [f"{r:g}" for r in a.radii],
        "default_radius": f"{DEFAULT_RADIUS:g}",
        "coords": COORDS.name,
        "n_contacts_in_coords": int(len(co_all)),
        "n_patients_in_coords": int(co_all["patient"].nunique()),
        "coverage_fields": ["n_contacts", "n_patients"],
        "hemis": {h: {"nvert": nverts[h]} for h in ("lh", "rh")},
        "cohorts": manifest_cohorts,
        "contacts_file": "contacts.json",
        # geometry only: which contacts are within R mm of each vertex, CSR, global
        # contact indices. Lets a reader build the counts for ANY labelling, which is
        # what makes a K control possible without shipping counts per K.
        "neighbours": nbr_index,
        "sweep_ks": list(SWEEP_KS),
        "runs": [L["entry"] for L in loaded],
        "patient_palette": PALETTE,
        "note": ("counts within radius_mm of each vertex, restricted to the patients of "
                 "the run's own cohort; ratios are computed client-side so the "
                 "denominator stays visible"),
    }
    (OUT / "contacts.json").write_text(json.dumps(contacts_json), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    con_mb = (OUT / "contacts.json").stat().st_size / 1e6
    print(f"\n  {len(loaded)} runs, {len(order)} cohorts | counts {total_mb:.1f} MB "
          f"+ contacts {con_mb:.2f} MB")
    print(f"  patients: {manifest['n_patients_in_coords']} in the coordinate file, "
          f"{sorted({len(c['pats']) for c in cohorts.values()})} per FBM cohort")
    print(f"  -> {OUT}")
    return 0


GLASS_VIEWS = ("lateral_L", "lateral_R", "dorsal", "frontal")


def run_figures(run: Path, clusters: list[int], tracked: set[str], k: int) -> dict:
    """Figures the PDF export can pull for this run, as paths relative to the run dir.

    Only files that exist AND are reachable over raw.githubusercontent are listed, so a
    missing figure shrinks the PDF instead of putting a broken box in it.

    Cluster ids come from labels.csv, never from the recon/ directory listing — five runs
    have a different number of recon/cluster_NN dirs than they have clusters (stale
    renders left behind by an earlier K), and enumerating the directory would pair a
    cluster with another run's glass brain.
    """
    def ok(rel: str) -> bool:
        p = run / rel
        if not p.exists():
            return False
        if not tracked:
            return True
        try:
            return str(p.relative_to(ROOT.parent)).replace("\\", "/") in tracked
        except ValueError:
            return False

    per_cluster = {}
    for c in clusters:
        views = {v: f"recon/cluster_{c:02d}/by_condition/{v}.png" for v in GLASS_VIEWS}
        views = {v: rel for v, rel in views.items() if ok(rel)}
        centroid = f"cluster_centroids/cluster_{c:02d}.png"
        entry = {"glass": views}
        if ok(centroid):
            entry["centroid"] = centroid
        if entry["glass"] or "centroid" in entry:
            per_cluster[str(c)] = entry

    overview = []
    for rel, title in (
        ("cluster_cards.png", "Cluster cards — waveform, glass brains, anatomy"),
        (f"timing/timing_k{k:02d}_panel.png", f"Cluster timing panel (K={k})"),
        ("timing/onset_across_k.png", "Onset ordering across K"),
        ("sweep_metrics.png", "K sweep — silhouette, CH, DB, cluster sizes"),
        ("consensus_heatmap.png", "Consensus heatmap"),
        ("centroids.png", "Cluster centroids"),
        ("centroid_distance_heatmap.png", "Centroid distance matrix"),
    ):
        if ok(rel):
            overview.append({"path": rel, "title": title})

    return {"per_cluster": per_cluster, "overview": overview}


if __name__ == "__main__":
    sys.exit(main())
