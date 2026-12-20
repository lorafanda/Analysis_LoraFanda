#!/usr/bin/env python3
"""
make_cluster_visualizer.py - cluster_visualizer.html: the paper's runs, in figure order.

    python make_cluster_visualizer.py              order json + html
    python make_cluster_visualizer.py --html-only  re-patch the html, keep the json
    python make_cluster_visualizer.py --json-only  recompute the order, keep the html

A COPY OF clustering_visualizer.html WITH FIVE CHANGES AND NO OTHERS.

1. Only the runs the paper uses. The manifest lists 21 runs; the copy keeps the ones a
   paper figure is built from - convex NMF on the four concat feature sets (FIG 1, FIG 3,
   FIG 2's feature-set half) and k-means and Ward on those sets (FIG 2's algorithm
   half) - in the paper's order, the standard (5 bands z-scored) first. The
   ungated cohort-2 runs and the per-condition cohort-3 runs are not offered.

2. No coverage panel. The two "Sampling" maps leave the dropdown and the report loses
   its "How well was this cohort sampled?" section and the two sampling turns. The
   coverage DATA is still loaded, marked hidden: the report measures its glass rotation
   box on the coverage map, and the patient gate on cluster maps never used it anyway.

3. Clusters in figure order. Every place the page iterates a cut's clusters - the map
   dropdown, the report's donut, table and per-cluster cards, the K-panel chips - goes
   through figureOrder(run, K, ids), which reads cluster_visualizer_order.json. That
   file is computed HERE with the figures' own code: for the four cNMF runs it is
   P2.block_order(), the call figure_1 makes, at every K of the sweep; for the algorithm
   runs it is the order of the reference cluster each one is Hungarian-matched to, which
   is how FIG 2 lays out its rows. Labels carry the position: "#2 · Cluster 3" is the
   second block from the left in FIG 1. The page also opens at K = 8, the paper's cut,
   where the sweep has it.

4. A COMPARE UI instead of the two dropdowns (2026-09-07). The runs become a permanent
   feature-set x algorithm MATRIX and the clusters a STRIP of chips in figure order, so
   what else there is to compare is on the panel rather than inside a menu. Two views do
   the comparing: OVERLAY draws several clusters on one brain, and GRID draws small
   multiples captured from the same canvas at one camera angle - every cluster of a run,
   or one position across the three algorithms or the four feature sets. Switching run
   keeps K and the POSITION, so you land on the matched cluster (FIG 2's correspondence),
   not on an unrelated cluster id. Glass is the only surface now: render() returns before
   painting a vertex in glass mode, so the surface buttons, the neighbourhood radius, the
   colour ceiling, the contrast and the min-n vertex gate were dead controls - they stay
   in the DOM, because render(), autoScale() and the report write into them, and are
   hidden. UI2_CSS and UI2_JS below hold the whole of it.

5. BRAIN CAPTURES IN THE REPORT (REPORT_3D: False / "stills" / True; "stills" since 2026-10-13 -
   the three probability stills and the three glass stills of every cluster at the K on
   screen, no turns, no every-K pass). With False: the three stills and the 360
   turn per cluster, the two whole-cohort turns and every cluster at every K are not
   captured and the sections built from them are not written. Everything else in the
   report is untouched - centroids, rasters, composition bars, K panel, published
   figures - so it is still one self-contained file per run, at about a tenth of the
   size and seconds rather than minutes. REPORT_3D = True restores all of it.

Every edit is an anchored substitution that must match exactly once in the source, so
a change to clustering_visualizer.html that moves an anchor fails here rather than
producing a copy that silently lost a patch. The copy is regenerated from the original
each time; nothing is hand-edited in it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SITE_DIR = Path.home() / "lorafanda.github.io"
SRC = SITE_DIR / "clustering_visualizer.html"
DST = SITE_DIR / "cluster_visualizer.html"
ORDER_JSON = SITE_DIR / "cluster_visualizer_order.json"
MANIFEST = (ROOT / "outputs" / "250_recon" / "fsaverage" / "coverage_viz" / "manifest.json")

PAPER_K = 8
# The report's BRAIN CAPTURES. False (2026-09-07): the stills, the 360 turns and the two
# sections built from them leave the report - "remove all 3D renderings, it is not needed
# for the cluster card until I decide to put them back". Everything else in the report is
# untouched: the centroids, the rasters, the composition bars, the K panel, the published
# figures. True brings every render back and nothing else moves.
# "stills" (2026-10-13, Lora: "include the brain screenshots the way it used to"): the three
# probability stills and the three glass stills of every cluster AT THE K ON SCREEN come back;
# the 360 turns, the two whole-cohort turns and the every-cluster-at-every-K pass stay out,
# so a report still takes seconds, not minutes, and stays small.
REPORT_3D = "stills"
# The four feature sets the page shows, in band order. A set missing from this list is
# invisible to the page however complete its runs are - the same trap as TRACKS in
# make_coverage_bundle.py, and it caught concat_bands15 / bands2 / hfa for three days.
# The pre-10-13 sets (concat_bands5z, concat_hg, concat_rawds) are deliberately out:
# they duplicated these four under near-identical names and only confused the matrix.
FSETS = ["concat_bands2", "concat_bands5", "concat_bands15", "concat_hfa",
         "concat_bands15z", "concat_bands15s",          # + the two band-equalised variants, 2026-11-03
         "concat_bands15t", "concat_bands15n", "concat_bands15nu",     # + the scaling grid, 2026-11-20
         "concat_bands5s", "concat_bands5n", "concat_bands5nu", "concat_hfas",
         "concat_bands15dct", "concat_bands15grad", "concat_bands15mom",   # the 2D shape sets, 2026-11-23
         "concat_bands15momw", "concat_bands15mom3", "concat_bands15mom6",  # moments over the whole window / three / six windows, 2026-12-10
         "concat_bands15thr"]                                               # the clipped map, 2026-12-17
METHODS = ["cnmf", "kmeans", "hierarchical"]          # archetypal analysis dropped 2026-09-06
COHORT_FALLBACK = "cohort1_n29"   # only used if a manifest carries several cohorts


def cohort_id(manifest) -> str:
    """Which cohort the manifest is for, read from the manifest and not pinned here.

    make_coverage_bundle names a cohort after its patient count, so the id moves with
    every rebuild (v8 cohort1_n27 -> v10 cohort1_n29). A pinned id silently matches no
    run at all, which is worse than failing: the page builds, with nothing in it.
    """
    ids = list(manifest.get("cohorts", {}))
    if len(ids) == 1:
        return ids[0]
    if COHORT_FALLBACK in ids:
        return COHORT_FALLBACK
    raise SystemExit(f"manifest carries {len(ids)} cohorts {ids} and none is "
                     f"{COHORT_FALLBACK}; re-run make_coverage_bundle.py")


def load_p2_f2():
    sp = importlib.util.spec_from_file_location("p2fig1", ROOT / "00_Paper2_Figures.py")
    P2 = importlib.util.module_from_spec(sp); sp.loader.exec_module(P2)
    sf = importlib.util.spec_from_file_location("p2fig2", ROOT / "00_paper2_figures2_2.py")
    F2 = importlib.util.module_from_spec(sf); sf.loader.exec_module(F2)
    return P2, F2


def paper_runs(manifest):
    """The manifest's runs that a paper figure is built from, in the paper's order."""
    by = {}
    cohort = cohort_id(manifest)
    for r in manifest["runs"]:
        parts = r["id"].split("__")
        if len(parts) != 3 or r.get("cohort_id") != cohort:
            continue
        method, fset, stamp = parts
        if method in METHODS and fset in FSETS:
            by[(method, fset)] = (r, stamp)
    out = []
    for method in METHODS:
        for fset in FSETS:
            if (method, fset) in by:
                out.append((method, fset) + by[(method, fset)])
    return out


def keys_of(meta, P2):
    return [f"{p}|{P2.norm(e)}" for p, e in zip(meta["patient_id"], meta["electrode"])]


def compute_order(manifest):
    P2, F2 = load_p2_f2()
    runs = paper_runs(manifest)
    ks = [int(k) for k in manifest.get("sweep_ks", list(range(5, 13)))]
    ref_fset = P2.MATCH_REF_FSET
    out, labels, skipped = {}, {}, []
    for method, fset, r, stamp in runs:
        out[r["id"]] = {}
        labels[r["id"]] = {"track_label": r.get("track_label"), "run": r.get("run"),
                           "method": method, "feature_set": fset}
    for k in ks:
        ref = P2.load_run(ref_fset, k)
        ref["fset"] = ref_fset
        C = P2.cube(ref["X"], ref)
        ref_means = np.stack([C[ref["lab"] == j].mean(0) for j in range(k)])
        ref_order = [int(j) for j in P2.block_order(ref_means, ref)[0]]
        ref_pos = {c: i for i, c in enumerate(ref_order)}
        ref_keys = keys_of(ref["meta"], P2)
        for method, fset, r, stamp in runs:
            rid = r["id"]
            try:
                d = None
                if method == "cnmf":
                    try:
                        d = P2.load_run(fset, k)
                    except SystemExit as e:
                        # a set without a band x cond x time layout (grad, mom): P2.cube would
                        # lie, so load_run refuses it; the run is matched onto the reference
                        # below, the way the hard methods are (2026-11-23)
                        if "reshape would lie" not in str(e):
                            raise
                if d is not None:
                    if d["run"].name != stamp:
                        raise RuntimeError(f"newest cnmf/{fset} run is {d['run'].name}, "
                                           f"manifest has {stamp}")
                    d["fset"] = fset
                    Cd = P2.cube(d["X"], d)
                    means = np.stack([Cd[d["lab"] == j].mean(0) for j in range(k)])
                    order = [int(j) for j in P2.block_order(means, d)[0]]
                else:
                    sol = F2.solution(method, fset, k)
                    if sol is None:
                        raise RuntimeError("no solution at this K")
                    if sol["run"].name != stamp:
                        raise RuntimeError(f"newest {method}/{fset} run is "
                                           f"{sol['run'].name}, manifest has {stamp}")
                    if sol["keys"] is not None and sol["keys"] != ref_keys:
                        raise RuntimeError("electrodes differ from the reference's")
                    m, _, _ = P2.match_clusters((sol["G"], sol["lab"]),
                                                (ref["Gn"], ref["lab"]))
                    n = int(sol["lab"].max()) + 1
                    order = sorted(range(n), key=lambda i: (ref_pos.get(int(m[i]), 10**6), i))
                out[rid][str(k)] = order
            except (Exception, SystemExit) as e:         # one bad cut, not a dead page
                skipped.append(f"{rid} K={k}: {e}")
        print(f"  K={k:<3} reference order {ref_order}")
    return {"generated": dt.date.today().isoformat(),
            "reference": f"cnmf / {ref_fset} - the figures' matching reference "
                         f"(P2.MATCH_REF_FSET); the reference itself is ordered by "
                         f"cross-condition similarity, as in FIG 1",
            "paper_k": PAPER_K, "sweep_ks": ks, "runs": out, "labels": labels,
            "skipped": skipped}


# ---------------------------------------------------------------------------
# the compare UI: a run matrix, a cluster strip, an overlay view and a grid view
# ---------------------------------------------------------------------------
UI2_CSS = r"""
  /* ── compare UI — make_cluster_visualizer.py ──────────────────────────── */
  /* ── the held-out view (2026-11-01): the story panel on the right ──────── */
  #u2ho { position:fixed; top:14px; right:14px; bottom:14px; width:440px; z-index:6; overflow-y:auto;
          background:var(--panel-bg); backdrop-filter:blur(8px); border-radius:10px; padding:12px 14px 16px;
          font-size:11.5px; line-height:1.45; color:var(--fg); box-shadow:0 4px 18px rgba(0,0,0,.25); }
  #u2ho h3 { font-size:12.5px; margin:14px 0 4px; font-weight:600; }
  #u2ho h3 small { color:var(--muted); font-weight:400; margin-left:6px; }
  #u2ho .hoh { font-size:13.5px; font-weight:600; margin:0 0 2px; }
  #u2ho .hoq { color:var(--muted); margin:0 0 6px; }
  #u2ho p { margin:4px 0; }
  #u2ho cite.hocite { font-style:normal; color:var(--muted); font-size:10.5px; cursor:help; }
  #u2ho .hobig { display:flex; gap:16px; align-items:flex-end; margin:6px 0 4px; }
  #u2ho .hobig b { font-size:26px; font-weight:600; line-height:1; display:block; }
  #u2ho .hobig span { font-size:10.5px; color:var(--muted); display:block; max-width:120px; }
  #u2ho .hotype { display:grid; grid-template-columns:120px 1fr 64px; gap:3px 8px; align-items:center; cursor:pointer;
                  padding:2px 4px; border-radius:5px; }
  #u2ho .hotype:hover { background:rgba(255,255,255,.06); }
  #u2ho .hotype.on { background:rgba(255,255,255,.10); box-shadow:inset 0 0 0 1px var(--accent); }
  #u2ho .hotype .nm { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-size:11px; }
  #u2ho .hotype .bars { position:relative; height:14px; background:rgba(255,255,255,.07); border-radius:3px; }
  #u2ho .hotype .bars i { position:absolute; left:0; top:0; height:14px; border-radius:3px; opacity:.45; }
  #u2ho .hotype .bars b { position:absolute; left:0; top:0; height:14px; border-radius:3px; border:1.5px solid; box-sizing:border-box; }
  #u2ho .hotype .nums { font-size:10.5px; color:var(--muted); white-space:nowrap; text-align:right; }
  #u2ho table.hocm { border-collapse:collapse; margin:4px 0 2px; }
  #u2ho table.hocm th, #u2ho table.hocm td { width:30px; height:24px; text-align:center; font-size:10.5px;
                                             border:1px solid rgba(0,0,0,.35); cursor:pointer; }
  #u2ho table.hocm th { font-weight:600; border:none; }
  #u2ho table.hocm td.sel { outline:2px solid #ff5a5f; outline-offset:-2px; }
  #u2ho table.hocm tr.rowsel th { text-decoration:underline; }
  #u2ho .hocmt { font-size:11px; font-weight:600; margin:6px 0 0; }
  #u2ho .hocmt span { font-weight:400; color:var(--muted); }
  #u2ho .hoseg { display:flex; gap:4px; flex-wrap:wrap; margin:4px 0; }
  #u2ho .hoseg button { font:inherit; font-size:10.5px; padding:3px 8px; border-radius:5px; cursor:pointer;
                        background:#15161b; color:var(--fg); border:1px solid rgba(255,255,255,.14); }
  #u2ho .hoseg button.on { background:var(--accent); color:#001; border-color:var(--accent); font-weight:700; }
  #u2ho .hoseg select { font:inherit; font-size:10.5px; background:#15161b; color:var(--fg);
                        border:1px solid rgba(255,255,255,.14); border-radius:5px; padding:2px 4px; }
  #u2ho .hopat { display:grid; grid-template-columns:72px 1fr 118px; gap:2px 8px; align-items:center; cursor:pointer;
                 padding:1px 4px; border-radius:4px; font-size:10.5px; }
  #u2ho .hopat:hover { background:rgba(255,255,255,.06); }
  #u2ho .hopat.on { background:rgba(255,255,255,.10); box-shadow:inset 0 0 0 1px var(--accent); }
  #u2ho .hopat .bars { position:relative; height:9px; background:rgba(255,255,255,.07); border-radius:2px; }
  #u2ho .hopat .bars i { position:absolute; left:0; top:0; height:9px; border-radius:2px; opacity:.7; }
  #u2ho .hopat .bars b { position:absolute; top:-2px; width:2px; height:13px; background:var(--fg); }
  #u2ho .hopat .nums { color:var(--muted); text-align:right; white-space:nowrap; }
  #u2ho .homore { color:var(--accent); cursor:pointer; font-size:10.5px; }
  #u2ho .holeg { display:flex; align-items:center; gap:6px; color:var(--muted); font-size:10.5px; margin:4px 0; }
  #u2ho .holeg .ramp { width:90px; height:8px; border:1px solid rgba(255,255,255,.2); background:linear-gradient(90deg,#e1e1e1,#1e1e1e); }
  #u2ho .hosw { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:3px; vertical-align:middle; }
  #u2ho details { margin:6px 0; }
  #u2ho details summary { cursor:pointer; color:var(--accent); font-size:11px; }
  #u2ho ol.horefs { padding-left:16px; font-size:10.5px; color:var(--muted); }
  #u2ho ol.horefs li { margin:2px 0; }
  #u2ho .howarn { color:#ffb454; }
  #u2ho .hok { color:#7fd38a; }
  body[data-u2mode="heldout"] #centroidPanel { display:none !important; }
  body[data-u2mode="heldout"] #prov { display:none !important; }
  body[data-u2mode="heldout"] #readout { display:none !important; }
  @media (max-width: 640px) {
    #u2ho { left:0; right:0; top:auto; bottom:0; width:auto; height:56vh; border-radius:12px 12px 0 0; }
  }
  #controls { width:304px; }
  /* the template's panel (its Run dropdown, pial / inflated / glass, radius ...) is
     what boot() would show until ui2Init() replaces it; nothing of it is on screen
     before the compare UI is built (ui2Init adds body.u2ready at its end) */
  body:not(.u2ready) #controls, body:not(.u2ready) #prov, body:not(.u2ready) #hint { visibility:hidden; }
  body:not(.u2ready) #ctlBody { transition:none; }   /* a phone folds it before the reveal */
  /* the splash is opaque (the template panel is not seen through it); the staged line
     sits on the white glass page, so it is dark and has no spinner */
  #status { background:#000; }
  #status.staged .spin { display:none; }
  #status.staged .statusText { color:#3a3f47; opacity:1; font-weight:500; }
  #status.failed .spin { animation:none; }
  /* the panel is taller than the one it replaces; on a short window it scrolls rather
     than clipping the report button. Collapsed it keeps overflow:hidden, so the
     max-height animation still works. */
  #controls:not(.collapsed) #ctlBody { overflow-y:auto; }
  #cbar { display:none !important; }      /* glass paints no vertex map to put a scale on */
  #ui2 .u2g { margin:12px 0 0; }
  #ui2 .u2t { font-size:11px; text-transform:uppercase; letter-spacing:.6px;
              color:var(--muted); margin-bottom:5px; }
  #ui2 .u2t .u2sub { text-transform:none; letter-spacing:0; opacity:.75; }
  #ui2 .u2mx { display:grid; grid-template-columns:68px repeat(3, 1fr); gap:3px; }
  #ui2 .u2hd { font-size:10px; color:var(--muted); text-align:center; padding-bottom:2px; }
  #ui2 .u2rl { font-size:10.5px; color:var(--muted); display:flex; align-items:center;
               white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  #ui2 .u2rl.on { color:var(--fg); }
  #ui2 .u2c { height:22px; border-radius:5px; background:#15161b; cursor:pointer; padding:0;
              border:1px solid rgba(255,255,255,.14); color:var(--muted);
              font:inherit; font-size:11px; line-height:1; }
  #ui2 .u2c:hover { border-color:var(--accent); color:var(--fg); }
  #ui2 .u2c.on { background:var(--accent); border-color:var(--accent); color:#001; font-weight:700; }
  #ui2 .u2c.off { cursor:default; opacity:.28; border-style:dashed; }
  /* the grey K in a run cell: the highest K of the sweep with no cluster over half one
     patient at the minimum loading set (patient_share_by_k.json, over the run's rows) */
  #ui2 .u2c .ck { font-style:normal; font-size:9.5px; font-weight:400; color:var(--muted);
                  font-variant-numeric:tabular-nums; }
  #ui2 .u2c:hover .ck { color:var(--fg); }
  #ui2 .u2c.on .ck { color:rgba(0,0,24,.6); margin-left:4px; }
  /* THE TOUR: a spotlight (a hole in a dimming shadow) and a card beside it */
  #u2tour { position:fixed; inset:0; z-index:60; display:none; }
  #u2tour.on { display:block; }
  #u2tour .spot { position:absolute; border-radius:10px; pointer-events:none;
                  box-shadow:0 0 0 9999px rgba(0,0,0,.62), 0 0 0 2px var(--accent), 0 0 18px rgba(90,176,255,.6);
                  transition:left .55s ease, top .55s ease, width .55s ease, height .55s ease; }
  #u2tour .card { position:absolute; width:360px; background:var(--panel-bg); backdrop-filter:blur(8px);
                  border:1px solid rgba(255,255,255,.14); border-radius:12px; padding:12px 14px;
                  box-shadow:0 8px 30px rgba(0,0,0,.5); transition:left .55s ease, top .55s ease;
                  font-size:12.5px; line-height:1.5; }
  #u2tour .card .n { font-size:10.5px; color:var(--muted); letter-spacing:.5px; text-transform:uppercase; }
  #u2tour .card h4 { margin:2px 0 6px; font-size:14px; }
  #u2tour .card p { margin:0 0 10px; color:var(--fg); }
  #u2tour .card .bar { height:3px; background:rgba(255,255,255,.12); border-radius:2px; margin:0 0 10px; }
  #u2tour .card .bar i { display:block; height:100%; background:var(--accent); border-radius:2px; transition:width .4s ease; }
  #u2tour .card .btns { display:flex; gap:6px; justify-content:flex-end; }
  #u2tour .card button { background:#15161b; color:var(--fg); border:1px solid rgba(255,255,255,.16);
                         border-radius:7px; padding:5px 11px; font:inherit; font-size:12px; cursor:pointer; }
  #u2tour .card button.on { background:var(--accent); color:#001; border-color:var(--accent); font-weight:600; }
  #u2tour .card button:disabled { opacity:.4; cursor:default; }
  #hint .tourbtn { cursor:pointer; color:var(--accent); }
  /* the legend of the "by DK region" colouring: the regions present, most contacts first */
  #ui2 .u2dk { display:flex; flex-wrap:wrap; gap:2px 9px; max-height:150px; overflow-y:auto; font-size:10px;
               color:var(--muted); margin-top:4px; }
  #ui2 .u2dk i { display:inline-block; width:8px; height:8px; border-radius:2px; margin-right:3px; vertical-align:-1px; }
  #ui2 .u2dk b { color:var(--fg); font-weight:600; }
  #ui2 .u2chips { display:grid; grid-template-columns:repeat(4, 1fr); gap:4px; }
  #ui2 .u2ch { display:flex; align-items:center; justify-content:center; gap:4px; height:24px;
               border-radius:6px; background:#15161b; cursor:pointer; padding:0 4px;
               border:1px solid rgba(255,255,255,.14); color:var(--fg); font:inherit; font-size:11px; }
  #ui2 .u2ch .sw { width:9px; height:9px; border-radius:2px; background:var(--c); flex:none; }
  #ui2 .u2ch i { font-style:normal; font-size:9.5px; color:var(--muted); }
  #ui2 .u2ch em.rl { font-style:normal; font-size:9px; font-weight:700; margin-left:1px; }
  #ui2 .u2ch:hover { border-color:var(--accent); }
  #ui2 .u2ch.on { background:#1d2029; border-color:var(--c); box-shadow:inset 0 0 0 1px var(--c); }
  #ui2 .u2ch.on i { color:#cdd3dc; }
  /* one patient holds more than half the cluster */
  .dom { color:#ff5a5f; font-weight:700; margin-left:1px; }
  /* the feature set the centroid is drawn on; green = the run's own features */
  #ui2 .u2rp { height:24px; border-radius:6px; background:#15161b; cursor:pointer; padding:0 4px;
               border:1px solid rgba(255,255,255,.14); color:var(--fg); font:inherit;
               font-size:10.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  #ui2 .u2rp:hover { border-color:var(--accent); }
  #ui2 .u2rp.own { border-color:#3fb950; }
  #ui2 .u2rp.on { background:var(--accent); color:#001; font-weight:700; }
  #ui2 .u2rp.on.own { box-shadow:inset 0 0 0 2px #3fb950; }
  #ui2 #cpPaperRow { display:block; color:var(--muted); font-size:10.5px; margin-top:6px;
                     cursor:pointer; line-height:1.35; }
  #ui2 #cpPaperRow input { accent-color:var(--accent); margin-right:4px; }
  /* the strip answers "is this centroid a type, or the mean of unlike things", which
     no centroid can show - too good to leave on a single unadvertised keystroke */
  #ui2 #cpSamp { display:block; width:100%; margin-top:7px; height:25px; cursor:pointer;
                 border-radius:6px; background:#15161b; color:var(--fg); font-size:10.5px;
                 border:1px solid rgba(255,255,255,.14); }
  #ui2 #cpSamp:hover { background:#1d1f27; }
  #ui2 #cpSamp .hint { color:var(--muted); }
  #ui2 .u2t .ownkey { color:#3fb950; }
  #ui2 .segs button { padding:4px 0; font-size:11.5px; }
  #ui2 #u2gridby button { font-size:10.5px; }
  #ui2 .cohort { margin-top:5px; }
  #ui2 #kRow .ksub { display:none; }      /* the group already carries the heading */
  #ui2.u2busy { opacity:.55; pointer-events:none; }

  /* The grid of small multiples, over the canvas. The controls stay on top of it and
     usable - changing run, K or cluster re-captures it - so the panels start clear of
     them; the centroid and the provenance box are about the single selected cluster and
     step aside while the grid is up. */
  #u2grid { position:fixed; inset:0; z-index:4; background:rgba(0,0,0,.94);
            display:none; grid-template-rows:auto 1fr; padding:12px 14px 14px 332px; }
  #u2grid.on { display:grid; }
  body.u2gridon #prov { display:none !important; }

  /* THE CENTROID, PER VIEW. One cluster: bottom right, as before. Grid: bottom left,
     the width of the control panel, under it, and hovering a panel previews that
     cluster. Overlay: the single panel gives way to one small centroid per selected
     cluster, laid out around the edges so the brain stays visible. The writing that
     used to sit under it is gone - the feature set is chosen on the left panel. */
  #centroidPanel { z-index:6; }
  #centroidPanel #cpNote, #centroidPanel #cpRepRow { display:none !important; }
  body[data-u2mode="grid"] #centroidPanel, body[data-u2mode="views"] #centroidPanel { left:14px; right:auto; bottom:14px; width:304px; }
  body[data-u2mode="grid"] #centroidPanel canvas, body[data-u2mode="views"] #centroidPanel canvas { width:276px; height:124px; }
  body[data-u2mode="grid"] #ctlBody, body[data-u2mode="views"] #ctlBody { max-height:calc(100vh - 320px); }
  /* THE THREE LIVE VIEWS: the screen right of the control panel, the top view on the left, the two
     laterals stacked on the right; the live canvas is hidden under them and drawn into them */
  #u2views { position:fixed; top:14px; right:14px; bottom:30px; left:332px; z-index:3; display:none;
             grid-template-columns:1.15fr 1fr; grid-template-rows:1fr 1fr; gap:0; }
  /* no background here: the glass is semi-transparent white in the frame and reads as grey only over
     the page's black body, exactly as the single brain does */
  #u2views.on { display:grid; }
  #u2views figure { margin:0; position:relative; min-width:0; min-height:0; overflow:hidden; }
  #u2views figure[data-v="top"] { grid-row:1 / 3; }
  #u2views figure canvas { display:block; width:100%; height:100%; }
  #u2views figure span { position:absolute; left:10px; top:8px; font-size:11px; color:var(--muted); pointer-events:none; }
  body[data-u2mode="views"] #brain canvas { visibility:hidden; }
  body[data-u2mode="views"] #prov { display:none !important; }    /* the run box would sit on the right lateral */
  body[data-u2mode="overlay"] #centroidPanel { display:none !important; }
  body[data-u2mode="overlay"] #prov { display:none !important; }
  #u2cens { position:fixed; inset:0; z-index:6; display:none; pointer-events:none; }
  #u2cens.on { display:block; }
  /* the width and the canvas size must match U2_CW / U2_CANH in UI2_JS */
  #u2cens .u2cen { position:absolute; width:276px; padding:5px 6px 6px; cursor:grab;
                   background:var(--panel-bg); backdrop-filter:blur(8px); border-radius:9px;
                   border:1px solid rgba(255,255,255,.10); border-left:3px solid var(--c);
                   box-shadow:0 6px 24px rgba(0,0,0,.45); pointer-events:auto;
                   touch-action:none; user-select:none; }
  #u2cens .u2cen:hover { border-color:var(--accent); border-left-color:var(--c); }
  #u2cens .u2cen.drag { cursor:grabbing; border-color:var(--accent); }
  #u2cens .u2cen .h { display:flex; align-items:center; gap:5px; font-size:10.5px; margin:0 0 4px; }
  #u2cens .u2cen .h .sw { width:9px; height:9px; border-radius:2px; background:var(--c); flex:none; }
  #u2cens .u2cen .h i { font-style:normal; font-size:9.5px; color:var(--muted); margin-left:auto; }
  #u2cens .u2cen canvas { display:block; width:276px; height:122px; border-radius:5px;
                          background:#ffffff; }
  #u2gh { display:flex; align-items:center; gap:8px; flex-wrap:wrap; padding:0 0 9px;
          border-bottom:1px solid rgba(255,255,255,.08); }
  #u2gh .t { font-size:13px; font-weight:600; }
  #u2gh .s { font-size:11px; color:var(--muted); }
  #u2gh .sp { margin-left:auto; }
  #u2gh button { background:#15161b; color:var(--muted); font:inherit; font-size:11px;
                 border:1px solid rgba(255,255,255,.14); border-radius:6px;
                 padding:4px 9px; cursor:pointer; }
  #u2gh button:hover { color:var(--fg); border-color:var(--accent); }
  #u2gg { overflow:auto; display:grid; gap:10px; padding-top:10px; align-content:start;
          grid-template-columns:repeat(auto-fill, minmax(212px, 1fr)); }
  #u2gg figure { margin:0; cursor:pointer; border-radius:9px; overflow:hidden; background:#000;
                 border:1px solid rgba(255,255,255,.10); }
  #u2gg figure:hover { border-color:var(--accent); }
  #u2gg figure.on { border-color:var(--c); box-shadow:inset 0 0 0 1px var(--c); }
  #u2gg img { display:block; width:100%; height:auto; }
  #u2gg .cap { display:flex; align-items:center; gap:6px; padding:5px 7px 6px; font-size:11px;
               border-top:1px solid rgba(255,255,255,.07); }
  #u2gg .cap .sw { width:9px; height:9px; border-radius:2px; background:var(--c); flex:none; }
  #u2gg .cap .lab { color:var(--muted); font-size:10px; margin-left:auto;
                    font-variant-numeric:tabular-nums; }
  #u2gg .miss { display:grid; place-items:center; height:118px; color:var(--muted);
                font-size:11px; text-align:center; padding:8px; }

  /* THE SAMPLES BEHIND A CLUSTER (2026-10-15). Double-click a grid panel, or press v,
     and the overlay splits in two: the panels compress into the top half and every
     electrode that cluster contains is drawn underneath as its own concatenated ERSP,
     on the same global colour scale the centroid above it uses. The question it answers
     is whether a centroid is a response TYPE or the average of unlike things - which no
     centroid, however well drawn, can show. The grid stays on screen on purpose: the
     samples are only readable against the mean they came from - and because that is
     the reason, v opens the grid when it is closed (2026-10-16) instead of returning
     early, which was indistinguishable from a broken key. */
  #u2grid.sampon { grid-template-rows:auto minmax(0, 1fr) minmax(0, 1fr); }
  #u2samp { display:none; overflow:auto; margin-top:9px; padding-top:1px;
            border-top:1px solid rgba(255,255,255,.16); }
  #u2grid.sampon #u2samp { display:block; }
  /* the header scrolls with nothing - it carries the counts and the two definitions */
  #u2samp .sh { position:sticky; top:0; z-index:2; display:flex; align-items:baseline;
                gap:8px; flex-wrap:wrap; padding:8px 0 8px; background:rgba(0,0,0,.94); }
  #u2samp .sh .t { font-size:12.5px; font-weight:600; }
  #u2samp .sh .s { font-size:10.5px; color:var(--muted); }
  #u2samp .sh .sp { margin-left:auto; }
  #u2samp .sh button { background:#15161b; color:var(--muted); font:inherit; font-size:10.5px;
                       border:1px solid rgba(255,255,255,.14); border-radius:6px;
                       padding:3px 8px; cursor:pointer; }
  #u2samp .sh button:hover { color:var(--fg); border-color:var(--accent); }
  #u2samp .sh button.on { color:var(--fg); border-color:var(--accent); background:#1d2230; }
  #u2samp .rows { display:grid; gap:7px; align-content:start; padding-bottom:10px;
                  grid-template-columns:repeat(auto-fill, minmax(188px, 1fr)); }
  #u2samp .r { border-radius:7px; overflow:hidden; background:#000;
               border:1px solid rgba(255,255,255,.10); border-left:3px solid var(--c); }
  /* a SOLID left edge is an argmax member, a DASHED one an electrode that only clears
     the loading minimum - the difference the two definitions turn on, per row */
  #u2samp .r.weak { border-left-style:dashed; }
  #u2samp .r canvas { display:block; width:100%; height:auto; background:#ffffff; }
  #u2samp .r .c { display:flex; align-items:center; gap:5px; padding:3px 6px 4px;
                  font-size:10px; border-top:1px solid rgba(255,255,255,.07); }
  #u2samp .r .c b { font-weight:600; overflow:hidden; text-overflow:ellipsis;
                    white-space:nowrap; }
  #u2samp .r .c .lab { color:var(--muted); margin-left:auto; flex:none;
                       font-variant-numeric:tabular-nums; }
  #u2samp .note { color:var(--muted); font-size:11px; padding:10px 2px 14px; }

  /* ON A PHONE the panel is a sheet that opens upward from a pill at the bottom left,
     closed until tapped, so the brain has the screen and the pill is never over it. The
     centroid sits above the pill at the full width; in the grid it steps aside (the
     grid is the clusters). The run box shrinks into the top-right corner, the keyboard
     hint has nothing to say to a thumb. Desktop: none of this applies. */
  /* (this block sits above the page's own panel rules, so anything that competes with
     one of them is written `body #x` to outrank it) */
  @media (max-width: 640px) {
    body #controls { top:auto; bottom:10px; left:10px; right:10px; width:auto; z-index:7;
                     padding:8px 12px 10px; }
    body #controls.collapsed { right:auto; padding:7px 13px; border-radius:999px; }
    body #controls.collapsed #ctlBody { width:0; }   /* else the folded body still sets the pill's width */
    body #controls h2 { font-size:12.5px; }
    body #ctlBody, body[data-u2mode="grid"] #ctlBody { max-height:calc(100vh - 150px); }
    body #centroidPanel { left:10px; right:10px; bottom:52px; width:auto; padding:8px 10px 9px; }
    body #centroidPanel canvas { width:100%; height:auto; }
    #controls:not(.collapsed) ~ #centroidPanel { display:none; }
    body[data-u2mode="grid"] #centroidPanel { display:none !important; }
    body #prov { top:8px; right:8px; max-width:64vw; font-size:9.5px; line-height:1.4; }
    body #hint { display:none; }
    #u2grid { padding:10px 8px 54px; }
    #u2gg { grid-template-columns:repeat(auto-fill, minmax(160px, 1fr)); gap:8px; }
    #u2samp .rows { grid-template-columns:repeat(auto-fill, minmax(148px, 1fr)); gap:6px; }
    #u2cens .u2cen { width:min(276px, calc(100vw - 20px)); }
    #u2cens .u2cen canvas { width:100%; height:auto; }
  }
"""

# Appended to the page's own <script>, so it shares scope with everything above it:
# state, nv, CONTACTS, DEFS, RUN, KSEL, labelsForK, _OCT, captureView, figureOrder.
UI2_JS = r'''
// ─────────────────────────────────────────────────────────────────────────────
// COMPARE UI — cluster_visualizer.html only; built by make_cluster_visualizer.py.
//
// WHAT CHANGED AND WHY. The Run dropdown held twelve runs and the Visualization
// dropdown held K clusters, so "what do the other two algorithms do with this
// cluster" meant opening two menus and remembering what the last one looked like.
// Both are permanent now: the runs as a feature-set × algorithm MATRIX (along a row
// to change algorithm, down a column to change feature set) and the clusters as a
// STRIP of chips in figure order. Two views do the comparing — OVERLAY draws several
// clusters on one brain, GRID draws small multiples from this same canvas at one
// camera angle, across the clusters of a run or across the algorithms / feature sets
// at one position.
//
// POSITION, NOT CLUSTER ID, travels between runs. "#3" is the third block in FIG 1,
// and figureOrder() gives every run the order its clusters were matched into (FIG 2's
// row order). Switching algorithm keeps the position, so what appears is that
// cluster's counterpart rather than cluster id 3 of an unrelated numbering.
//
// GLASS ONLY. render() returns before painting a vertex when state.glass is set, so
// the surface buttons, the neighbourhood radius, the colour ceiling, the contrast and
// the min-n vertex gate changed nothing that was on screen. They stay in the DOM —
// render(), autoScale() and the report all write into them — and are hidden.
//
// Nothing here recomputes a clustering. Every dot is the page's own contact geometry
// and every panel is a capture of this canvas, so a grid cell is exactly what the big
// view shows at that angle.
// ─────────────────────────────────────────────────────────────────────────────
// the loading screen (the turning brain) stays up at least this long, so a cached
// load does not flash past it
const U2_MIN_LOAD_MS = 2000;
let U2_HOLD = false, U2_HIDE_PENDING = false;   // boot(): the splash is up; a hide was asked for meanwhile
const UI2 = { on:false, mode:"single", sel:new Set(), gridBy:"clusters",
              typMax:1, sizeOn:true, loadOn:true,   // the Mahalanobis share kept; size = typicality, colour = loading (2026-12-07)
              busy:false, gridOpen:false, seq:0, report:false,
              samp:null,            // {cid, runId, by, scale}: the electrodes under the grid
              cenPos:new Map() };   // cluster -> where its overlay card was dragged
const U2_METHODS = [["cnmf", "cNMF"], ["kmeans", "k-means"], ["hierarchical", "Ward"]];
const U2_MLABEL  = { cnmf:"cNMF", kmeans:"k-means", hierarchical:"Ward" };
const U2_FSETS   = [["concat_bands2", "2 bands"], ["concat_bands5", "5 bands"],
                    ["concat_bands15", "15 bands"], ["concat_hfa", "HFA"],
                    ["concat_bands15z", "15 bands z"], ["concat_bands15s", "15 bands shape"],
                    ["concat_bands15t", "15 bands ternary"], ["concat_bands15n", "15 bands noise"],
                    ["concat_bands15nu", "15 bands noise, unit"], ["concat_bands5s", "5 bands shape"],
                    ["concat_bands5n", "5 bands noise"], ["concat_bands5nu", "5 bands noise, unit"],
                    ["concat_hfas", "HFA shape"],
                    ["concat_bands15dct", "15 bands DCT"], ["concat_bands15grad", "15 bands gradients"],
                    ["concat_bands15mom", "15 bands moments"],
                    ["concat_bands15momw", "15 bands moments, whole window"],
                    ["concat_bands15mom3", "15 bands moments, three windows"],
                    ["concat_bands15mom6", "15 bands moments, six windows"],
                    ["concat_bands15thr", "15 bands thresholded"]];
const u2esc = t => String(t == null ? "" : t)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const u2Split = id => { const p = String(id).split("__"); return { method:p[0], fset:p[1] }; };
const u2Run   = (m, f) => ((M && M.runs) || []).find(r => r.id.indexOf(m + "__" + f + "__") === 0);
const u2Defs  = () => DEFS.filter(d => d.cluster !== undefined && !d.hidden);
const u2Pos   = () => { const i = u2Defs().findIndex(d => d.id === state.map); return i < 0 ? 0 : i; };
// the selected positions in words, for the grid header: "all 7 clusters", "position #2", "positions #1 #4"
const u2PosLabel = () => {
  const defs = u2Defs(), n = UI2.sel.size;
  if (!n) return `all ${defs.length} clusters`;
  return (n > 1 ? "positions " : "position ")
       + defs.map((d, i) => UI2.sel.has(d.cluster) ? `#${i + 1}` : "").filter(Boolean).join(" ");
};
// the run's own row count for a cluster, at no gate: the number the manifest publishes
// and the report prints, kept for the tooltips
const u2Rows  = c => (RUN && RUN.cluster_sizes && RUN.cluster_sizes[String(c)]) || 0;

// ── what is actually on the brain, and whose it is ───────────────────────────
// cluster_sizes and cluster_patient_counts in the bundle are computed over the run's
// ROWS with no loading gate, so they cannot follow the minimum-loading slider. These
// count the CONTACTS the slider leaves drawn - the same test updateElectrodes applies -
// so the number on a chip is the number of dots on the brain and the composition is the
// composition of those dots. Counted over localised contacts, which is fewer than the
// run's rows: the tooltips carry both.
const u2TallyCache = new Map();
function u2TallyOf(key, lab, load, cohortId, rel, G, K, typ) {
  const ck = `${key}|${state.minLoad}|${UI2.typMax}|${rel ? "r" : "-"}|${G ? "g" : "a"}`;
  if (u2TallyCache.has(ck)) return u2TallyCache.get(ck);
  const n = {}, pat = {}, rl = {};
  // GRADED MEMBERSHIP (2026-12-03): with the full loadings G(i, j) a contact counts in every cluster its
  // loading reaches - the slider's minimum, at least chance 1/K - so one contact can sit in several
  // clusters, as it does on the brain; without them, its argmax cluster(s) as before
  const Kn = Math.max(2, Number(K) || Number(KSEL) || 7), floor = Math.max(state.minLoad, 1 / Kn);
  if (lab && CONTACTS) {
    for (const i of (CONTACTS.cohorts[cohortId] || [])) {
      const L = lab[i];
      if (!Array.isArray(L) || !L.length) continue;
      if (!u2TypKeep(typ, i)) continue;                 // the Mahalanobis slider (2026-12-07)
      let M;
      if (G) {
        M = [];
        for (let j = 0; j < Kn; j++) { const g = G(i, j); if (g != null && g > 0 && g >= floor) M.push(j); }
      } else {
        if (load) { const lv = load[i]; if (lv == null || lv < state.minLoad) continue; }
        M = L;
      }
      const p = CONTACTS.patient[i];
      for (const c of M) {
        n[c] = (n[c] || 0) + 1;
        const m = pat[c] || (pat[c] = {});
        m[p] = (m[p] || 0) + 1;
        if (rel && rel[i] === 1) rl[c] = (rl[c] || 0) + 1;
      }
    }
  }
  const out = { n, pat, rel: rel ? rl : null };
  if (u2TallyCache.size > 80) u2TallyCache.clear();
  u2TallyCache.set(ck, out);
  return out;
}
// RELIABILITY (2026-10-13): contacts.json["reliability"][run] marks, per contact, whether it
// gets the same component from the full fit and from each trial half (plot_hg_timebins_test).
// Measured at the run's published K only, so the chips show it at that K and not at others.
const relForK = () => (RUN0 && CONTACTS && CONTACTS.reliability && Number(KSEL) === Number(RUN0.k))
  ? (CONTACTS.reliability[RUN0.id] || null) : null;
const u2Now   = () => u2TallyOf(`${RUN0 ? RUN0.id : "?"}|${KSEL}`, labelsForK(), loadingsForK(),
                                RUN ? RUN.cohort_id : "", relForK(), u2Gfull(), Number(KSEL), typForK());
// THE FULL LOADINGS of the run on screen at K: (contact i, cluster j) -> loading, from the centroid
// bundle's w.bin (the run's rows) through rows.bin (contact -> row); null for a hard partition, or
// until the centroid bundle has landed (loadCentroids redraws when it does)
function u2Gfull() {
  if (!CEN || !CEN.W || !SWEEP || !SWEEP.rows || !RUN0) return null;
  const k = Number(KSEL), off = CEN.meta.w_offsets[String(k)];
  if (off === undefined) return null;
  const W = CEN.W, sc = CEN.meta.w_scale, rows = SWEEP.rows;
  return (i, j) => { const r = rows[i]; return r === 65535 ? null : W[off + r * k + j] * sc; };
}
// the same for another run (the grid's panels): its centroid json + w.bin and its rows.bin, once per run
const u2CenCache = new Map();
async function u2Gof(r, k) {
  if (!r || !r.sweep || !r.sweep.rows) return null;
  if (!u2CenCache.has(r.id)) {
    u2CenCache.set(r.id, (async () => {
      try {
        const meta = await (await fetch(CENTROIDS + r.id + ".json", { cache: "no-store" })).json();
        if (!meta.w_file) return null;
        const W = new Uint16Array(await (await fetch(CENTROIDS + meta.w_file)).arrayBuffer());
        const rows = new Uint16Array(await (await fetch(`${BUNDLE}${r.dir}/` + r.sweep.rows, { cache: "no-store" })).arrayBuffer());
        return { meta, W, rows };
      } catch (e) { return null; }
    })());
  }
  const c = await u2CenCache.get(r.id);
  if (!c) return null;
  const kk = Number(k), off = c.meta.w_offsets[String(kk)];
  if (off === undefined) return null;
  const sc = c.meta.w_scale;
  return (i, j) => { const row = c.rows[i]; return row === 65535 ? null : c.W[off + row * kk + j] * sc; };
}
const u2RelPct = c => { const T = u2Now(); if (!T.rel || !T.n[c]) return null;
  return Math.round(100 * (T.rel[c] || 0) / T.n[c]); };
const u2RelCol = p => p >= 70 ? "#7fd38a" : p >= 50 ? "#f0c060" : "#f08080";
const u2RelText = c => { const p = u2RelPct(c); return p == null ? "" :
  ` · ${p}% reliable (${u2Now().rel[c] || 0} of ${u2Size(c)} drawn: same component from both trial halves)`; };
const u2Size  = c => u2Now().n[c] || 0;          // contacts drawn at the current minimum

// ── one patient, more than half the cluster ──────────────────────────────────
// A cluster that is mostly one patient is that patient's cortex, not a response type
// shared across the cohort, and it is the first thing to know before reading anything
// into it. Recomputed with the counts above, so raising the minimum can make the mark
// appear or go away - which is itself worth seeing.
function u2Dom(counts) {
  if (!counts) return null;
  let tot = 0, pid = null, top = 0;
  for (const p in counts) { tot += counts[p]; if (counts[p] > top) { top = counts[p]; pid = p; } }
  if (!tot || !pid) return null;
  return { pid, n: top, tot, frac: top / tot };
}
const u2DomOf = cid => u2Dom(u2Now().pat[cid]);
const u2DomPct = d => d ? Math.round(100 * d.frac) : 0;
const u2DomMark = d => (d && d.frac > 0.5) ? '<b class="dom" title="one patient holds more '
  + `than half of this cluster">*</b>` : "";
const u2DomText = d => d
  ? ` · biggest patient ${d.pid}, ${u2DomPct(d)}%${d.frac > 0.5 ? " — over half" : ""}` : "";

// ── the highest K with no cluster over half one patient, per run ─────────────
// Lora, 2026-11-30: "in gray writing the highest K at which the data is still < 50 % one
// patient, dynamically changing with the min loading slider". patient_share_by_k.json
// (make_coverage_bundle.py) holds, per run, per K of the sweep and per stop of the slider,
// the cluster whose members are most one patient's: [share, cluster, patient, n]. It is
// counted over the run's ROWS, so a patient without coordinates (EL056, PAT_6717 on v18 /
// v19) counts here although the page never draws him and the chips' red star cannot see
// him. The rule is the star's: over half = one patient. A hard partition has no loadings,
// so its one entry per K stands at every stop of the slider.
let U2_SHARE = null;
const U2_NL = String.fromCharCode(10);
async function u2LoadShare() {
  try { U2_SHARE = await (await fetch(BUNDLE + "patient_share_by_k.json", { cache: "no-store" })).json(); }
  catch (e) { console.warn("patient_share_by_k.json: not in this bundle", e); U2_SHARE = null; }
}
function u2ShareAt(runId) {
  const d = U2_SHARE && U2_SHARE.runs && U2_SHARE.runs[runId];
  if (!d || !d.ks || !d.ks.length) return null;
  const gates = d.gates || [0], pct = Math.round(state.minLoad * 100);
  let gi = gates.indexOf(pct);
  if (gi < 0) { gi = 0; for (let i = 0; i < gates.length; i++) if (gates[i] <= pct) gi = i; }   // the stop at or below
  const perK = d.ks.map(k => {
    // at the run's published K the page shows the published fit, which for convex NMF is
    // not the sweep's cut at that K (300 vs 1000 iterations): read the published rows there
    const P = (d.published && Number(d.published.k) === Number(k)) ? d.published : null;
    const rows = P ? (P.rows || []) : (d.by_k[String(k)] || []);
    return { k, pub: !!P, best: rows[Math.min(gi, rows.length - 1)] || null }; });
  // the highest K that passes - every K is read on its own partition, so a K above a
  // failing one can pass; the tooltip lists them all
  let clean = null;
  for (const p of perK) if (p.best && p.best[0] <= 0.5) clean = p.k;
  return { gate: gates.length > 1 ? pct / 100 : null, perK, clean, nRows: d.n_rows, nPat: d.n_patients };
}
const u2ShareK = sh => sh.clean == null ? "\u2013" : String(sh.clean);
function u2ShareTitle(sh) {
  const head = (sh.clean == null ? "one patient over half of a cluster at every K"
                : `up to K ${sh.clean}: no cluster over half one patient`)
    + (sh.gate == null ? " (hard partition: no loading gate)" : ` at loading \u2265 ${sh.gate.toFixed(2)}`)
    + ` \u00b7 over the run's ${sh.nRows} rows, contacts without coordinates included`
    + ` \u00b7 the K sweep's cuts, the published cut at its K`;
  const lines = sh.perK.map(p => !p.best ? `K ${p.k}: no contact passes the gate`
    : `K ${p.k}${p.pub ? " (published cut)" : ""}: ${p.best[0] > 0.5 ? "\u2717" : "\u2713"} `
      + `biggest patient ${Math.round(100 * p.best[0])} % `
      + `(${p.best[2]}, c${p.best[1]}, n ${p.best[3]})`);
  return head + U2_NL + lines.join(U2_NL);
}
// the run note's clause, for the run on screen
function u2ShareNote() {
  const sh = RUN0 ? u2ShareAt(RUN0.id) : null;
  if (!sh) return "";
  return ` \u00b7 grey K in the cells: the highest K with no cluster over half one patient`
    + (sh.gate == null ? "" : ` at loading \u2265 ${sh.gate.toFixed(2)}`)
    + `, over the run's rows (this run: <b>${u2esc(u2ShareK(sh))}</b>; hover a cell for every K)`;
}

// clusterRGB() indexed by POSITION rather than by cluster id, so #3 is the same colour
// in every run of the matrix — which is what makes a cross-run grid readable. For the
// current run the two agree exactly: DEFS iterates RUN.clusters, already in figure order.
function u2Hue(pos, K) {
  const h = ((360 * pos) / (K || 1)) / 360, s2 = 0.62, l = 0.52;
  const k = n => (n + h * 12) % 12, a = s2 * Math.min(l, 1 - l);
  const f = n => l - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)));
  return [Math.round(255 * f(0)), Math.round(255 * f(8)), Math.round(255 * f(4))];
}
const u2CSS = c => `rgb(${c[0]},${c[1]},${c[2]})`;

// ── the contact geometry, with the cluster set as an argument ────────────────
// updateElectrodes() draws ONE cluster of the current run. The overlay and every grid
// cell need the same dots for an arbitrary (labels, loadings, set of clusters), so the
// loop lives here once: the same sphere, the same loading gate, the same size and
// grey ramp.
// THE PIE (2026-12-03, Lora: "if an electrode is in multiple clusters, use multiple parts of the sphere with
// different colours, like a pie"): a contact in several drawn clusters is one sphere cut into wedges round
// the left-right axis - the pie faces a lateral view - one wedge per cluster, its angle the share of that
// loading among them, the strongest first from the top. The sphere is U2_SEG meridians x U2_RING rings;
// vertices are shared inside a wedge and split at its edges, so the colour boundary is crisp and the
// shading smooth. A contact in one cluster is the same sphere in one colour.
// WEAK CONTACTS RECEDE (2026-12-07, Lora: "make the grey similar to the fsaverage brain's rendered colour, so
// it seems less significant"). No base colour can do that alone: the shader darkens a sphere towards its rim
// whatever the base. So the contacts go in four meshes by the lead of their top loading, each with its own
// opacity - Niivue's alpha is per mesh - and the weak ones blend into the glass and take its tone. The meshes
// are added weakest first, so the paint order holds across them too. The grey itself is light, U2_GREY.
const U2_GREY = 230, U2_BINS = [[2, 0.3], [4, 0.5], [6, 0.75], [Infinity, 0.999]];   // [lead below, opacity]
const u2BinOf = lead => U2_BINS.findIndex(b => lead < b[0]);
let U2_ELEC = [];                      // the contact meshes on the scene; the page's elecMesh is their last
function u2DropElec() {                // every contact mesh off the scene (Niivue removes by identity)
  for (const m of U2_ELEC) if (nv.meshes.includes(m)) { try { nv.removeMesh(m); } catch (e) {} }
  U2_ELEC = [];
  if (elecMesh && nv.meshes.includes(elecMesh)) { try { nv.removeMesh(elecMesh); } catch (e) {} }
  elecMesh = null;
}
function u2AddElec(ms) {               // the meshes u2Mesh built, weakest first
  if (!ms) return;
  for (const m of ms) nv.addMesh(m);
  U2_ELEC = ms; elecMesh = ms[ms.length - 1];
}
const U2_SEG = 24, U2_RING = 6;
const U2_UNIT = (() => {            // the unit sphere's ring points, [ring t - 1][meridian s] -> [x, y, z]
  const P = [];
  for (let t = 1; t < U2_RING; t++) {
    const ph = Math.PI * t / U2_RING, row = [];
    for (let s = 0; s < U2_SEG; s++) {
      const th = 2 * Math.PI * s / U2_SEG;
      row.push([Math.cos(ph), Math.sin(ph) * Math.sin(th), Math.sin(ph) * Math.cos(th)]);
    }
    P.push(row);
  }
  return P;
})();
// one wedge: the columns from meridian sa to meridian sb (the whole sphere when sb - sa === U2_SEG), colour c;
// returns the next free vertex index. Triangles wind counter-clockwise seen from outside (Niivue culls the back).
function u2Wedge(pts, tris, cols, vi, x, y, z, r, sa, sb, c) {
  const full = sb - sa === U2_SEG, nm = full ? U2_SEG : sb - sa + 1;
  const put = (ux, uy, uz) => { pts.push(x + ux * r, y + uy * r, z + uz * r); cols.push(c[0], c[1], c[2], 255); };
  const p0 = vi, p1 = vi + 1;                       // the poles, +x and -x
  put(1, 0, 0); put(-1, 0, 0);
  const base = vi + 2;
  for (let t = 1; t < U2_RING; t++)
    for (let m = 0; m < nm; m++) { const u = U2_UNIT[t - 1][(sa + m) % U2_SEG]; put(u[0], u[1], u[2]); }
  const at = (t, m) => base + (t - 1) * nm + (m % nm);
  for (let m = 0; m < sb - sa; m++) {
    tris.push(p0, at(1, m + 1), at(1, m));
    for (let t = 1; t < U2_RING - 1; t++)
      tris.push(at(t, m), at(t, m + 1), at(t + 1, m),  at(t + 1, m), at(t, m + 1), at(t + 1, m + 1));
    tris.push(at(U2_RING - 1, m), at(U2_RING - 1, m + 1), p1);
  }
  return base + (U2_RING - 1) * nm;
}
function u2Mesh(lab, load, want, colourOf, minLoad, cohortId, K, typ, G) {
  if (!CONTACTS || !lab || !want || !want.size) return null;
  const tscale = U2_TYP_SCALE();
  const Kn = Math.max(2, Number(K) || Number(KSEL) || 7), floor = Math.max(minLoad, 1 / Kn);
  const items = [];                                  // one per drawn contact, emitted in paint order below
  for (const i of (CONTACTS.cohorts[cohortId] || [])) {
    const L = lab[i];
    if (!Array.isArray(L) || !L.length) continue;
    if (HEMI_ONLY && CONTACTS.hemi[i] !== HEMI_ONLY) continue;
    // MEMBERSHIP (2026-12-03, Lora: "the same electrode should appear in multiple clusters"): with the full
    // loadings a contact belongs to every drawn cluster its loading reaches - the slider's minimum, at
    // least chance 1/K; without them it is its argmax cluster(s). hit = [cluster, loading], strongest first.
    let hit, lv = null;
    if (G) {
      hit = [];
      for (const j of want) { const g = G(i, j); if (g != null && g > 0 && g >= floor) hit.push([j, g]); }
      if (!hit.length) continue;
      hit.sort((a, b) => b[1] - a[1]);
      lv = hit[0][1];
    } else {
      if (load) { lv = load[i]; if (lv === null || lv === undefined || lv < minLoad) continue; }
      hit = L.filter(c => want.has(c)).map(c => [c, 1]);
      if (!hit.length) continue;
    }
    let w = 1, r = 1.73, gl = 1, bin = U2_BINS.length - 1;
    if (lv !== null) {
      // the lead over the rest (2026-12-03, the rule of updateElectrodes): 1 at chance, grey below 6, full size at 34
      const lead = lv >= 1 ? 1e9 : lv * (Kn - 1) / (1 - lv);
      w = Math.max(0, Math.min(1, (lead - 1) / (34 - 1)));
      r = 1.05 + 2.18 * w;
      gl = Math.pow(Math.max(0, Math.min(1, (lead - 1) / (6 - 1))), 2);   // light grey below a lead of 6
      bin = u2BinOf(lead);                                                 // and see-through, by the lead's bin
    }
    if (!u2TypKeep(typ, i)) continue;                      // the Mahalanobis slider (2026-12-07)
    // the encodings (2026-12-07, Lora: "a button on/off for the sizing and for the colour/transparency, so I
    // can look at one or the other"): size = typicality where the run has it; colour and transparency = loading
    r = UI2.sizeOn ? u2SizeOf(typ ? typ[i] : null, tscale, r) : 1.73;
    if (!UI2.loadOn) { gl = 1; bin = U2_BINS.length - 1; }
    // the wedges: the clusters' colours - one colour by patient or by DK region - greyed by the top loading's lead
    const grey = c => gl < 1 ? [Math.round(U2_GREY + (c[0] - U2_GREY) * gl), Math.round(U2_GREY + (c[1] - U2_GREY) * gl),
                                Math.round(U2_GREY + (c[2] - U2_GREY) * gl)] : c;
    let wedges;
    if (state.elecColour === "patient") wedges = [{ c: grey(patientRGB(CONTACTS.patient[i])), s: 1 }];
    else if (state.elecColour === "dk") wedges = [{ c: grey(dkRGB(i)), s: 1 }];
    else {
      const tot = hit.reduce((s, h) => s + h[1], 0);
      wedges = hit.map(h => ({ c: grey(colourOf([h[0]]) || [255, 232, 64]), s: h[1] / tot }));
    }
    items.push({ i, lv: lv === null ? 0 : lv, bin, r, wedges });
  }
  if (!items.length) return null;
  // PAINT ORDER (2026-12-03, Lora: "first plot lower loading then higher loading, so they are not overwritten
  // by lower loading"): no mesh here writes depth (every opacity is below 1), so a later contact paints over
  // an earlier one wherever they overlap - the weakest bin first, then by loading, the strongest last, on top.
  items.sort((a, b) => a.bin - b.bin || a.lv - b.lv);
  const sets = U2_BINS.map(() => ({ pts: [], tris: [], cols: [], vi: 0 }));
  for (const it of items) {
    const S = sets[it.bin], [x, y, z] = CONTACTS.xyz[it.i];
    let sa = 0, cum = 0;                              // wedge k: the meridians up to round(its cumulative share), at least one
    for (let k = 0; k < it.wedges.length; k++) {
      cum += it.wedges[k].s;
      const sb = k === it.wedges.length - 1 ? U2_SEG : Math.min(U2_SEG, Math.max(sa + 1, Math.round(cum * U2_SEG)));
      if (sb <= sa) continue;
      S.vi = u2Wedge(S.pts, S.tris, S.cols, S.vi, x, y, z, it.r, sa, sb, it.wedges[k].c);
      sa = sb;
    }
  }
  try {
    // one mesh per bin, weakest first, each at its bin's opacity: Niivue blends a mesh below 1 and does not
    // write its depth. Its shader takes the alpha from the mesh, never from the vertices.
    const ms = [];
    sets.forEach((S, b) => { if (S.vi) ms.push(new NVMesh(new Float32Array(S.pts), new Uint32Array(S.tris), "electrodes",
                                                        new Uint8Array(S.cols), U2_BINS[b][1], true, nv.gl)); });
    return ms.length ? ms : null;
  } catch (e) { console.error("contact overlay failed:", e); return null; }
}

// OVERLAY. updateElectrodes() is called from a dozen places, so the mode is read here
// rather than at every call site; single mode falls straight through to the page's own.
const u2SingleElectrodes = updateElectrodes;
// THE DRAWN SET (2026-12-02, Lora: "when I unselect all clusters I want all of them to show up in all
// views; once I start clicking on a cluster I want it to show up"): the selected clusters, or every
// cluster of the run when nothing is selected - in the single view and the overlay alike; the grid's
// cross-run panels read the same selection by position (u2Snap). The report keeps the page's own
// one-cluster draw (UI2.report), since it walks the clusters through state.map.
const u2Want = () => UI2.sel.size ? UI2.sel : new Set(u2Defs().map(d => d.cluster));
// TYPICALITY (2026-12-03, part 2 of the loading rule): how far a contact's response sits from its cluster's
// centroid, as a rank within the cluster (0 = closest, 1 = farthest; the bundle's typicality_by_k.bin, uint8
// x 200, 255 = none). It sizes the contact - closest = largest - so size says something colour does not
// (colour = the loading's lead; size = how typical). The published cut has its own row, the sweep's Ks theirs.
function u2TypRow(typ, name) {
  if (!typ || !typ.data || !typ.rows) return null;
  const n = CONTACTS.xyz.length, ri = typ.rows.indexOf(name);
  return ri < 0 ? null : typ.data.subarray(ri * n, (ri + 1) * n);
}
const typForK = () => (RUN && SWEEP) ? u2TypRow(SWEEP.typ, Number(KSEL) === Number(RUN0.k) ? "published" : String(KSEL)) : null;
const U2_TYP_SCALE = () => (SWEEP && SWEEP.typ && SWEEP.typ.scale) || 200;
// THE MAHALANOBIS SLIDER (2026-12-07, Lora: "a Mahalanobis slider, same as the loading one"): keep the contacts
// within the given share of their cluster by the typicality rank - the diagonal Mahalanobis distance to the
// centroid (each feature over the cluster's own SD), ranked within the cluster, 0 = closest. Contacts the run
// has no rank for stay. Applied to what is drawn and to what the chips count; the centroid stays by loading.
function u2TypKeep(typ, i) {
  if (!typ || UI2.typMax >= 1) return true;
  const tv = typ[i];
  return tv === 255 || tv === undefined || tv / U2_TYP_SCALE() <= UI2.typMax;
}
function u2TypNote() {
  const n = $("u2typnote"), s = $("u2typMax");
  if (!n || !s) return;
  const has = !!typForK();
  s.disabled = !has;
  n.textContent = !has ? "no typicality rank for this run at this K"
    : UI2.typMax >= 1 ? "every contact; lower it to keep only the share of each cluster closest to its centroid (diagonal Mahalanobis distance, ranked within the cluster)"
    : `the ${Math.round(UI2.typMax * 100)}% of each cluster closest to its centroid (diagonal Mahalanobis distance, ranked within the cluster); the rest is neither drawn nor counted`;
}
function u2SizeOf(tv, scale, fallback) {   // the size in mm: typicality where the run has it, else the lead ramp
  if (tv === undefined || tv === null || tv === 255) return fallback;
  return 1.35 + 1.25 * (1 - tv / scale);
}
updateElectrodes = function () {
  if (UI2.on && UI2.mode === "heldout") { u2DropElec(); return hoElectrodes(); }
  if (U2V.on) return u2vMeshes();            // the three live views: the meshes per hemisphere set
  if (!UI2.on || UI2.report || !state.showElec) { u2DropElec(); return u2SingleElectrodes(); }
  u2DropElec();
  const defs = u2Defs(), K = defs.length;
  const pos = new Map(defs.map((d, i) => [d.cluster, i]));
  u2AddElec(u2Mesh(labelsForK(), loadingsForK(), u2Want(),
                   hit => u2Hue(pos.has(hit[0]) ? pos.get(hit[0]) : 0, K),
                   state.minLoad, RUN.cohort_id, undefined, typForK(), u2Gfull()));
  nv.drawScene();
};

// the strip and the matrix follow every re-cut and every run change, and this is the one
// call both paths already make
const u2RefreshMapList = refreshMapList;
refreshMapList = function () {
  u2RefreshMapList();
  // a new run or a new cut is a new set of clusters, so where their cards were dragged
  // means nothing any more; the ring lays itself out again
  UI2.cenPos.clear();
  if (UI2.on) UI2.sel.clear();     // a new cut: nothing selected, every cluster drawn (2026-12-02)
  if (UI2.on) u2Sync();
  if (UI2.on && UI2.mode === "heldout") hoRefresh();
};

// ── another run's labels at a K, for the cross-run grids ─────────────────────
// The published cut is already in memory (CONTACTS.runs / CONTACTS.loadings); any other
// K comes from that run's own sweep, fetched once and kept. No coverage, no neighbour
// index: a glass panel is contacts only.
const u2RD = new Map();
async function u2Data(runId, k) {
  if (RUN0 && runId === RUN0.id && Number(k) === Number(KSEL))
    return { lab: labelsForK(), load: loadingsForK(), clusters: (RUN.clusters || []).slice(),
             sizes: RUN.cluster_sizes || {}, pat: RUN.cluster_patient_counts || {},
             cohort: RUN.cohort_id, typ: typForK(), G: u2Gfull() };
  const key = runId + "|" + k;
  if (u2RD.has(key)) return u2RD.get(key);
  const r = ((M && M.runs) || []).find(x => x.id === runId);
  let out = null;
  try {
    const typFile = async () => {                       // the run's typicality rows, once per run
      if (!r || !r.sweep || !r.sweep.typicality) return null;
      try {
        const buf = await (await fetch(`${BUNDLE}${r.dir}/` + r.sweep.typicality, { cache: "no-store" })).arrayBuffer();
        return { rows: r.sweep.typicality_rows || [], scale: r.sweep.typicality_scale || 200, data: new Uint8Array(buf) };
      } catch (e) { return null; }
    };
    if (r && Number(r.k) === Number(k)) {
      out = { lab: CONTACTS.runs[runId] || null,
              load: (CONTACTS.loadings || {})[runId] || null,
              clusters: figureOrder(runId, k, (r.clusters || []).slice()),
              sizes: r.cluster_sizes || {}, pat: r.cluster_patient_counts || {},
              cohort: r.cohort_id, typ: u2TypRow(await typFile(), "published"), G: await u2Gof(r, k) };
    } else if (r && r.sweep) {
      const base = `${BUNDLE}${r.dir}/`;
      const [labels, stats, loadings, typ] = await Promise.all([
        fetch(base + r.sweep.labels).then(x => x.json()),
        fetch(base + r.sweep.stats).then(x => x.json()),
        r.sweep.loadings ? fetch(base + r.sweep.loadings).then(x => x.json()).catch(() => null)
                         : Promise.resolve(null),
        typFile(),
      ]);
      const st = stats[String(k)] || {};
      out = { lab: labels[String(k)] || null,
              load: (loadings || {})[String(k)] || null,
              clusters: figureOrder(runId, k, (st.clusters || []).slice()),
              sizes: st.cluster_sizes || {}, pat: st.cluster_patient_counts || {},
              cohort: r.cohort_id, typ: u2TypRow(typ, String(k)), G: await u2Gof(r, k) };
    }
  } catch (e) { console.warn("compare grid: cannot read", runId, "at K =", k, e); out = null; }
  u2RD.set(key, out);
  return out;
}

// ── the panel ────────────────────────────────────────────────────────────────
function u2Build() {
  $("ui2").innerHTML = `
    <div class="u2g">
      <div class="u2t">Run <span class="u2sub">feature set × algorithm</span></div>
      <div id="u2runs" class="u2mx"></div>
      <div class="cohort" id="u2runnote">—</div>
    </div>
    <div class="u2g" id="u2kwrap"><div class="u2t">Clusters (K)</div></div>
    <div class="u2g">
      <div class="u2t">Cluster <span class="u2sub" id="u2selnote"></span></div>
      <div id="u2chips" class="u2chips"></div>
    </div>
    <div class="u2g">
      <div class="u2t">View</div>
      <div class="segs" id="u2mode">
        <button type="button" data-m="single" class="on">one</button>
        <button type="button" data-m="overlay">overlay</button>
        <button type="button" data-m="grid">grid</button>
        <button type="button" data-m="views" title="three live views: the top, the right hemisphere from the right, the left from the left (key o)">three views</button>
        <button type="button" data-m="heldout" title="where a type's electrodes land when a model that never saw their patient places them">held-out</button>
      </div>
      <div class="segs" id="u2gridby" style="display:none;margin-top:4px">
        <button type="button" data-g="clusters" class="on">clusters</button>
        <button type="button" data-g="algorithms">algorithms</button>
        <button type="button" data-g="fsets">feature sets</button>
      </div>
      <div class="cohort" id="u2modenote">—</div>
    </div>
    <div class="u2g">
      <div class="u2t">Contact colour</div>
      <div class="segs" id="u2colour">
        <button type="button" data-c="cluster" class="on">by cluster</button>
        <button type="button" data-c="patient">by patient</button>
        <button type="button" data-c="dk" title="Desikan-Killiany region of the contact, FreeSurfer's colours">by DK region</button>
      </div>
      <div class="cohort" id="u2colnote">—</div>
      <div id="u2dklegend" class="u2dk"></div>
    </div>
    <div class="u2g" id="u2cenwrap">
      <div class="u2t">Centroid on <span class="u2sub" id="u2cennote"></span></div>
      <div id="u2reps" class="u2chips"></div>
    </div>
    <div class="u2g" id="u2loadwrap"><div class="u2t">Minimum loading</div></div>
    <div class="u2g" id="u2typwrap"><div class="u2t">Mahalanobis <span class="u2sub">share of each cluster kept</span></div>
      <div class="row"><label>keep</label><span class="rwrap"><input type="range" id="u2typMax" min="0" max="100" step="5" value="100"></span><span class="val" id="u2typVal">100%</span></div>
      <div class="cohort" id="u2typnote">—</div>
    </div>
    <div class="u2g"><div class="u2t">Encodings <span class="u2sub">switch one off to read the other</span></div>
      <div class="segs" id="u2enc">
        <button type="button" data-e="size" class="on" title="the closest to the cluster's centroid are the largest (typicality rank)">size = typicality</button>
        <button type="button" data-e="load" class="on" title="below a lead of 6 a contact fades to grey and turns see-through">colour = loading</button>
      </div>
    </div>
    <div class="u2g" id="u2btns"></div>`;
  // MOVED, not rebuilt: these carry the handlers wireUI() bound to them, and the K
  // buttons carry their own display toggling.
  $("u2kwrap").appendChild($("kRow"));
  $("u2loadwrap").appendChild($("loadRow"));
  $("u2loadwrap").appendChild($("loadNote"));
  $("u2btns").appendChild($("pdfBtn"));
  // the centroid's "paper definition" toggle belongs with the other centroid controls
  // now that nothing is written under the centroid itself
  $("u2cenwrap").appendChild($("cpPaperRow"));
  { const b = $("cpSamp"); if (b) $("u2cenwrap").appendChild(b); }
  // the surface / radius / ceiling / contrast / vertex-gate controls: hidden, kept
  document.querySelectorAll("#ctlBody .grp").forEach(g => { g.style.display = "none"; });
  const g = document.createElement("div");
  g.id = "u2grid";
  g.innerHTML = `<div id="u2gh"></div><div id="u2gg"></div><div id="u2samp"></div>`;
  document.body.appendChild(g);
  const c = document.createElement("div");
  c.id = "u2cens";
  document.body.appendChild(c);
  u2vBuild();                                 // the three live views' canvases
  window.addEventListener("resize", () => { if (UI2.mode === "overlay") u2Cens(); });
}

// ── which feature set the centroid is drawn on ───────────────────────────────
// The same clusters, averaged over another representation of the same electrodes -
// the bundle ships the proof that the rows line up. The run's OWN features carry a
// green outline, so a centroid drawn on anything else is visibly a cross-representation
// view rather than the thing the clustering was fitted to.
function u2Reps() {
  const box = $("u2reps");
  if (!box) return;
  if (!CEN || !CEN_INDEX) { box.innerHTML = ""; $("u2cennote").textContent = ""; return; }
  const own = CEN.meta.feature_set;
  const have = Object.keys(CEN_INDEX.feature_sets).filter(f => (f === own || CEN_INDEX.rows_aligned)
                                                         && (!f.startsWith("feat:") || f === "feat:" + own));
  // the listed sets and nothing else. This used to append every set the centroid
  // bundle happened to carry but U2_FSETS did not list, unlabelled, which is how
  // raw "concat_b..." keys ended up as chips next to the named ones.
  const fv = "feat:" + own;
  const order = (have.includes(fv) ? [fv] : []).concat(U2_FSETS.map(x => x[0]).filter(f => have.includes(f)));
  box.innerHTML = order.map(f => {
    const short = f === fv ? "features" : (U2_FSETS.find(x => x[0] === f) || [f, f])[1];
    const mine = f === own || f === fv;
    return `<button type="button" class="u2rp${f === CEN_REP ? " on" : ""}`
         + `${mine ? " own" : ""}" data-rep="${u2esc(f)}" `
         + `title="${u2esc(repLabel(f))}${mine ? " — this run's own features" : ""}">`
         + `${u2esc(short)}</button>`;
  }).join("");
  box.querySelectorAll("button[data-rep]").forEach(b => { b.onclick = () => u2SetRep(b.dataset.rep); });
  $("u2cennote").innerHTML = order.length > 1
    ? `<span class="ownkey">green</span> = this run's own`
    : "";
}

async function u2SetRep(rep) {
  if (UI2.busy || rep === CEN_REP) return;
  u2Lock(true);
  try {
    CEN_REP = rep;
    if (CEN && CEN_INDEX.feature_sets["feat:" + CEN.meta.feature_set]) CEN_FEAT = rep.startsWith("feat:");
    const sel = $("cpRep"); if (sel) sel.value = rep;    // the hidden select stays in step
    await cenX(rep);
  } catch (e) {
    console.warn("centroid representation:", e);
  } finally {
    // the open samples strip is drawn ON this representation too, so it has to follow.
    // Without this its canvases keep the PREVIOUS representation while the centroid
    // above them switches - two different feature sets on screen, both captioned as one,
    // which is the exact comparison the strip exists to make.
    u2Lock(false); u2Reps(); drawCentroid(); if (UI2.samp) u2Samples();
  }
}

// ── the centroid, per view ───────────────────────────────────────────────────
function u2SizeCP() {
  const cv = $("cpCanvas");
  if (!cv) return;
  const w = (UI2.mode === "grid" || UI2.mode === "views") ? 276 : 380;
  if (cv.width !== w) { cv.width = w; cv.height = Math.round(w * 170 / 380); }
}

// hovering a panel in the by-cluster grid previews that cluster without selecting it
function u2Preview(cid) {
  const cv = $("cpCanvas");
  if (!cv || !CEN || !CEN_INDEX || cid === undefined || Number.isNaN(cid)) return;
  try {
    const st = renderCentroid(cv.getContext("2d"), cv.width, cv.height, Number(KSEL),
                              Number(cid), CEN_REP, state.minLoad, false, cv.width / 380);
    if (!st) return;
    cpHover(cv, st, cv.width / 380);
  } catch (e) { return; }
  const pos = u2Defs().findIndex(d => Number(d.cluster) === Number(cid));
  const dm = u2DomOf(Number(cid));
  $("cpTitle").textContent = `#${pos + 1} · Cluster ${cid} · n = ${u2Size(cid)}`
    + (dm ? ` (${dm.pid} ${u2DomPct(dm)}%)` : "");
  $("centroidPanel").classList.remove("hidden");
}

// OVERLAY: one small centroid per selected cluster, laid out around the edges of the
// window so the brain in the middle stays visible. Slots are filled edge by edge -
// right, bottom, top, then the left below the control panel - taking roughly an equal
// share of each, so three cards sit on three sides rather than stacking in a column.
// card width and canvas height; the CSS above repeats them and must agree. Wide enough
// that the centroid's right-hand gutter - the colour bar or the y axis, the scale every
// cluster of the run shares - is drawn at a readable size next to the heatmap.
const U2_CW = 276, U2_CANH = 122, U2_CH = U2_CANH + 21;
const u2Clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function u2Slots(n) {
  const W = window.innerWidth, H = window.innerHeight, m = 14, gap = 8;
  const ctl = $("controls").getBoundingClientRect();
  const x0 = Math.max(m, ctl.right + gap);                 // rows must clear the panel
  const rightX = W - m - U2_CW, bottomY = H - m - 18 - U2_CH, topY = m;
  // a phone: the controls are a pill at the bottom (44 px with its margin, whatever the
  // sheet is doing mid-fold), so one column down the right side from the top to the
  // pill; anything past it takes the fallback corner and is dragged
  if (u2Phone()) {
    const cap = Math.max(1, Math.floor((H - 44 - m) / (U2_CH + gap)));
    return Array.from({ length: Math.min(n, cap) }, (_, i) => ({ x: rightX, y: m + i * (U2_CH + gap) }));
  }
  const colCap = Math.max(1, Math.floor((H - 2 * m + gap) / (U2_CH + gap)));
  const rowCap = Math.max(0, Math.floor((rightX - gap - x0 + gap) / (U2_CW + gap)));
  const leftCap = Math.max(0, Math.floor((H - m - (ctl.bottom + gap) + gap) / (U2_CH + gap)));
  const edges = [
    { cap: colCap,  at: i => ({ x: rightX, y: m + i * (U2_CH + gap) }) },
    { cap: rowCap,  at: i => ({ x: rightX - (i + 1) * (U2_CW + gap), y: bottomY }) },
    { cap: rowCap,  at: i => ({ x: rightX - (i + 1) * (U2_CW + gap), y: topY }) },
    { cap: leftCap, at: i => ({ x: m, y: ctl.bottom + gap + i * (U2_CH + gap) }) },
  ];
  const out = [];
  let rem = n;
  for (let e = 0; e < edges.length && rem > 0; e++) {
    const take = Math.min(edges[e].cap, Math.ceil(rem / (edges.length - e)));
    for (let i = 0; i < take; i++) out.push(edges[e].at(i));
    rem -= take;
  }
  return out;
}

function u2Cens() {
  const box = $("u2cens");
  if (!box) return;
  const show = UI2.on && UI2.mode === "overlay" && CEN && CEN_INDEX && UI2.sel.size > 0
               && CEN.meta.ks.includes(Number(KSEL));
  box.classList.toggle("on", !!show);
  if (!show) { box.innerHTML = ""; return; }
  const defs = u2Defs(), K = defs.length;
  const items = defs.map((d, i) => ({ d, i })).filter(x => UI2.sel.has(x.d.cluster));
  // a card the user has dragged keeps where it was put; the ring is laid out around the
  // ones that have not been moved, so dragging one does not shuffle the rest
  const slots = u2Slots(items.filter(x => !UI2.cenPos.has(x.d.cluster)).length);
  let q = 0;
  box.innerHTML = items.map(x => {
    const put = UI2.cenPos.get(x.d.cluster);
    const s = put ? { x: u2Clamp(put.x, 0, window.innerWidth - U2_CW - 4),
                      y: u2Clamp(put.y, 0, window.innerHeight - U2_CH - 4) }
                  : (slots[q++] || { x: 14, y: 14 });
    const dom = u2DomOf(x.d.cluster);
    return `<div class="u2cen" style="left:${s.x}px;top:${s.y}px;--c:${u2CSS(u2Hue(x.i, K))}" `
         + `title="cluster ${x.d.cluster} · ${u2Size(x.d.cluster)} contacts drawn of `
         + `${u2Rows(x.d.cluster)} in the run${u2esc(u2DomText(dom))}`
         + ` — drag to move, click to drop it from the overlay">`
         + `<div class="h"><span class="sw"></span><b>#${x.i + 1}</b>${u2DomMark(dom)}`
         + `<i>${u2Size(x.d.cluster)}`
         + `${dom ? ` (${u2esc(dom.pid)} ${u2DomPct(dom)}%)` : ""}</i></div>`
         + `<canvas width="${U2_CW}" height="${U2_CANH}"></canvas></div>`;
  }).join("");
  box.querySelectorAll(".u2cen").forEach((el, i) => {
    const cv = el.querySelector("canvas");
    try {
      const st = renderCentroid(cv.getContext("2d"), cv.width, cv.height, Number(KSEL),
                                Number(items[i].d.cluster), CEN_REP, state.minLoad, false, cv.width / 380);
      if (st && st.cfvGeom && window.CFV) cv.addEventListener("mousemove", e => {   // the value under the pointer, as the card's tooltip
        const r = cv.getBoundingClientRect();
        const p = window.CFV.probe((e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height,
                                   cv.width, cv.height, st.mean, st.cfvGeom, { scale: cv.width / 380 });
        if (p) el.title = p.text;
      });
    } catch (e) { console.warn("overlay centroid:", e); }
    u2Drag(el, items[i].d);
  });
}

// Drag a card anywhere, click it to drop the cluster from the overlay: one pointer
// gesture, told apart by whether it moved. The pointer is captured, so a fast drag does
// not escape the card, and the brain underneath never sees the gesture.
function u2Drag(el, d) {
  const cid = Number(d.cluster);
  let sx = 0, sy = 0, ox = 0, oy = 0, moved = false, live = false;
  el.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    live = true; moved = false;
    sx = e.clientX; sy = e.clientY;
    ox = el.offsetLeft; oy = el.offsetTop;
    try { el.setPointerCapture(e.pointerId); } catch (err) {}
    e.preventDefault();
  });
  el.addEventListener("pointermove", e => {
    if (!live) return;
    const dx = e.clientX - sx, dy = e.clientY - sy;
    if (!moved && Math.abs(dx) + Math.abs(dy) < 4) return;
    if (!moved) { moved = true; el.classList.add("drag"); }
    const x = u2Clamp(ox + dx, 0, window.innerWidth - el.offsetWidth);
    const y = u2Clamp(oy + dy, 0, window.innerHeight - el.offsetHeight);
    el.style.left = x + "px"; el.style.top = y + "px";
    UI2.cenPos.set(cid, { x, y });
  });
  const end = e => {
    if (!live) return;
    live = false;
    el.classList.remove("drag");
    try { el.releasePointerCapture(e.pointerId); } catch (err) {}
    if (!moved) u2ClickChip(d.id, cid);
  };
  el.addEventListener("pointerup", end);
  el.addEventListener("pointercancel", end);
}

// every path that redraws the single centroid - the map select, the minimum-loading
// slider, a new run's bundle - also sizes it for the current view and refreshes the
// overlay ring, so there is one place this can go out of step and it is here
const u2DrawCentroid1 = drawCentroid;
drawCentroid = function () {
  u2SizeCP();
  u2DrawCentroid1();
  if (UI2.on) u2Reps();     // loadCentroids ends here, and only then is CEN_INDEX known
  u2Cens();
};

function u2Runs() {
  const box = $("u2runs");
  if (!box || !RUN0) return;
  const cur = u2Split(RUN0.id);
  let h = `<div class="u2hd"></div>`
        + U2_METHODS.map(m => `<div class="u2hd">${u2esc(m[1])}</div>`).join("");
  for (const [f, short] of U2_FSETS) {
    h += `<div class="u2rl${f === cur.fset ? " on" : ""}" `
       + `title="${u2esc(REP_LABEL[f] || f)}">${u2esc(short)}</div>`;
    for (const [m, mlab] of U2_METHODS) {
      const r = u2Run(m, f), on = (m === cur.method && f === cur.fset);
      const sh = r ? u2ShareAt(r.id) : null;   // the grey K, at the slider's stop
      h += r
        ? `<button type="button" class="u2c${on ? " on" : ""}" data-run="${u2esc(r.id)}" `
          + `title="${u2esc(mlab + " · " + (REP_LABEL[f] || f) + " · " + r.run
                          + (sh ? U2_NL + u2ShareTitle(sh) : ""))}">`
          + `${on ? "✓" : ""}${sh ? `<i class="ck">${u2esc(u2ShareK(sh))}</i>` : ""}</button>`
        : `<div class="u2c off" title="not published"></div>`;
    }
  }
  box.innerHTML = h;
  box.querySelectorAll("button[data-run]").forEach(b => { b.onclick = () => u2GoRun(b.dataset.run); });
  u2RunNote();
}

// The run note, on its own because it has to be redrawn after the centroid index lands
// and u2Build() cannot do that: u2Build assigns $("ui2").innerHTML, and the init sequence
// appendChild's cpPaperRow and cpSamp INTO that markup, so re-running it throws them away
// and the next drawCentroid() reads .checked off a null cpPaper.
function u2RunNote() {
  const box = $("u2runnote");
  if (!box || !RUN0) return;
  const cur = u2Split(RUN0.id);
  // HOW FAR THIS RUN IS FROM THE ONE BEFORE IT. The matrix exists to be compared across,
  // and until now you compared from memory. Both labelings come from the centroid bundle,
  // so they are the same electrodes in the same order at the same K.
  let cmp = "";
  if (U2_PREV && CEN && CEN.meta.labels && U2_PREV.id !== RUN0.id
      && U2_PREV.k === Number(KSEL)) {
    const now = CEN.meta.labels[String(KSEL)];
    const r = now ? u2ARI(U2_PREV.lab, now) : null;
    if (r !== null) cmp = ` · <b>ARI ${r.toFixed(2)}</b> against ${u2esc(U2_PREV.name)},`
                        + ` the run you came from`;
  }
  // and WHEN the numbers on screen were built. The bundle has always recorded this and the
  // page has never shown it, on a page whose standing failure is serving a cohort that has
  // since been refitted.
  const gen = CEN_INDEX && CEN_INDEX.generated;
  box.innerHTML = `<b>${u2esc(U2_MLABEL[cur.method] || cur.method)}</b> · `
    + `${u2esc(REP_LABEL[cur.fset] || cur.fset)} — switching keeps K and the position, so `
    + `you land on the matched cluster` + cmp
    + (gen ? ` · bundle built ${u2esc(gen)}` : "")
    + (HO.index && HO.index.runs && HO.index.runs[RUN0.id] ? ` · <b>held-out</b> view available` : "")
    + u2ShareNote();
}

function u2Chips() {
  const box = $("u2chips");
  if (!box || !RUN) return;
  const defs = u2Defs(), K = defs.length;
  box.innerHTML = defs.map((d, i) => {
    const on = UI2.mode === "heldout" ? (HO.row === d.cluster) : UI2.sel.has(d.cluster);
    const dom = u2DomOf(d.cluster);
    return `<button type="button" class="u2ch${on ? " on" : ""}" data-map="${u2esc(d.id)}" `
         + `data-c="${d.cluster}" style="--c:${u2CSS(u2Hue(i, K))}" `
         + `title="position #${i + 1} in figure order · cluster ${d.cluster} · `
         + `${u2Size(d.cluster)} contacts drawn of ${u2Rows(d.cluster)} in the run`
         + `${u2esc(u2DomText(dom))}${u2esc(u2RelText(d.cluster))}">`
         + `<span class="sw"></span><b>#${i + 1}</b>${u2DomMark(dom)}`
         + `<i>${u2Size(d.cluster)}</i>`
         + (u2RelPct(d.cluster) == null ? "" : `<em class="rl" style="color:${u2RelCol(u2RelPct(d.cluster))}">${u2RelPct(d.cluster)}%</em>`)
         + `</button>`;
  }).join("");
  box.querySelectorAll("button[data-map]").forEach(b => {
    b.onclick = () => u2ClickChip(b.dataset.map, Number(b.dataset.c));
  });
  const pos = u2Pos(), d = defs[pos], n = UI2.sel.size;
  const dm = d ? u2DomOf(d.cluster) : null;
  $("u2selnote").textContent = (UI2.mode !== "heldout" && n === 0)
    ? `all ${K} clusters drawn · click a chip to narrow`
    : (UI2.mode !== "heldout" && n > 1)
    ? `${n} selected`
    : (d ? `#${pos + 1} · cluster ${d.cluster} · n=${u2Size(d.cluster)}`
         + (dm ? ` (${dm.pid} ${u2DomPct(dm)}%)` : "")
         + (u2RelPct(d.cluster) == null ? "" : ` · ${u2RelPct(d.cluster)}% reliable`) : "");
}

function u2Note() {
  const n = $("u2modenote");
  if (!n) return;
  n.innerHTML = UI2.mode === "heldout"
    ? hoNote()
    : UI2.mode === "views"
    ? "Three live views of the same brain: the top with both hemispheres, the right hemisphere from the right, "
      + "the left from the left, orientations fixed. Scroll zooms the view under the mouse; the contacts follow "
      + "every change in all three. Key <b>o</b>."
    : UI2.mode === "single"
    ? "The selected clusters on the glass brain, every cluster when none is selected. A contact belongs to every cluster its loading reaches (the minimum loading, at least chance); in several of the selected clusters it is a pie, one wedge per cluster, the wedge's angle that loading's share. Colour strength = how decisively it belongs (its top loading's lead); size = how typical its response is of its cluster (closest to the centroid = largest). The strongest contacts are painted last, on top." + (relForK() ? " The coloured % on a chip: its drawn contacts "
        + "that get the same component from both trial halves (green ≥ 70, amber ≥ 50)." : "")
    : UI2.mode === "overlay"
      ? "Click chips to add or drop clusters. A contact in more than one selected cluster "
        + "is a <b>pie</b>: one wedge per cluster, its angle that loading's share."
      : (UI2.gridBy === "clusters"
          ? "Every cluster of this run at one camera angle. Click a panel to open it."
          : UI2.gridBy === "algorithms"
            ? "This position under each algorithm, same feature set and K."
            : "This position on each feature set, same algorithm and K.");
}

function u2Sync() {
  u2TypNote();
  document.body.dataset.u2mode = UI2.mode;      // the centroid's place is a CSS matter
  u2Runs(); u2Chips(); u2Note(); u2Reps(); u2SyncColour();   // the DK legend follows the run and K
  $("u2gridby").style.display = UI2.mode === "grid" ? "" : "none";
  $("u2mode").querySelectorAll("button").forEach(b =>
    b.classList.toggle("on", b.dataset.m === UI2.mode));
  $("u2gridby").querySelectorAll("button").forEach(b =>
    b.classList.toggle("on", b.dataset.g === UI2.gridBy));
}

function u2Lock(on) { UI2.busy = on; $("ui2").classList.toggle("u2busy", on); }

// Selecting a cluster goes through the (hidden) map select, so everything wired to it —
// the render, the contacts, the centroid panel — happens exactly as it always did.
// The open samples strip is drawn for ONE cluster, and UI2.samp.cid was written in
// exactly one place - u2SampToggle - so selecting another cluster left the strip on
// the previous one under a grid and a centroid that had both moved. Every selection
// change in single and grid mode funnels through u2Pick, so it follows from here.
function u2SampFollow(cid) {
  if (!UI2.samp || cid === undefined || cid === null) return;
  // a panel belonging to another run is not ours to re-aim: cluster 3 of k-means is
  // not cluster 3 of cNMF. u2Grid() closes it on a run change, which is correct.
  if (UI2.samp.runId !== (RUN0 && RUN0.id)) return;
  if (UI2.samp.cid === Number(cid)) return;
  UI2.samp.cid = Number(cid);
  u2Samples();
}

function u2Pick(mapId) {
  const sel = $("mapSel");
  if (!sel) return;
  state.map = mapId;
  sel.value = mapId;
  sel.dispatchEvent(new Event("change"));
  const d = u2Defs().find(x => x.id === mapId);
  if (d) u2SampFollow(d.cluster);
  u2Sync();
}

function u2ClickChip(mapId, cid) {
  if (UI2.busy) return;
  if (UI2.mode === "heldout") { hoRow(cid); return; }
  // the chips TOGGLE in every view (2026-12-02): nothing selected = every cluster drawn, a click
  // narrows to that cluster, more clicks add. The current cluster (centroid panel, report) is the
  // one just clicked, or the only one left selected.
  if (UI2.sel.has(cid)) UI2.sel.delete(cid); else UI2.sel.add(cid);
  const only = UI2.sel.size === 1 ? u2Defs().find(x => UI2.sel.has(x.cluster)) : null;
  u2Pick(only ? only.id : mapId);
  if (UI2.mode === "grid" && UI2.gridOpen) u2Grid();
}

// ADJUSTED RAND INDEX over two labelings of the same electrodes: 1 is the same
// partition, 0 is what chance would give, and it is the number the paper already uses
// for cross-algorithm agreement, so the page and the table speak the same language.
function u2ARI(a, b) {
  if (!a || !b) return null;
  const n = Math.min(a.length, b.length);
  const tab = new Map(), ra = new Map(), rb = new Map();
  let N = 0;
  for (let i = 0; i < n; i++) {
    const x = a[i], y = b[i];
    if (x === undefined || y === undefined || x === null || y === null || x < 0 || y < 0) continue;
    const key = x + "," + y;
    tab.set(key, (tab.get(key) || 0) + 1);
    ra.set(x, (ra.get(x) || 0) + 1);
    rb.set(y, (rb.get(y) || 0) + 1);
    N++;
  }
  if (N < 2) return null;
  const c2 = v => v * (v - 1) / 2;
  let sij = 0, sa = 0, sb = 0;
  for (const v of tab.values()) sij += c2(v);
  for (const v of ra.values()) sa += c2(v);
  for (const v of rb.values()) sb += c2(v);
  const exp = sa * sb / c2(N), max = (sa + sb) / 2;
  return max === exp ? null : (sij - exp) / (max - exp);
}
let U2_PREV = null;          // {id, k, lab, name} - the run the matrix was last on

async function u2GoRun(id) {
  if (!id || UI2.busy || (RUN0 && RUN0.id === id)) return;
  const pos = u2Pos();
  const posSel = [...UI2.sel].map(c => u2Defs().findIndex(x => x.cluster === c)).filter(i => i >= 0);
  // remembered BEFORE the switch, while CEN still holds the outgoing run. The labels
  // array survives because loadCentroids() replaces CEN rather than mutating it.
  const was = (RUN0 && CEN && CEN.meta.labels && CEN.meta.labels[String(KSEL)])
    ? (() => { const s = u2Split(RUN0.id);
               return { id: RUN0.id, k: Number(KSEL), lab: CEN.meta.labels[String(KSEL)],
                        name: (U2_MLABEL[s.method] || s.method) + " · "
                              + (REP_LABEL[s.fset] || s.fset) }; })()
    : null;
  u2Lock(true);
  try {
    await selectRun(id, true);            // keepK: the same cut under the other algorithm
    U2_PREV = was;
    const defs = u2Defs(), d = defs[Math.min(pos, defs.length - 1)];
    // the same positions stay selected under the other run (none = every cluster, as before)
    UI2.sel = new Set(posSel.map(i => defs[i]).filter(Boolean).map(x => x.cluster));
    if (d) u2Pick(d.id);
  } catch (e) {
    console.error("run switch failed:", e);
  } finally {
    u2Lock(false);
    u2Sync();
    if (UI2.mode === "grid" && UI2.gridOpen) u2Grid();
  }
}

function u2SetMode(m) {
  const was = UI2.mode;
  UI2.mode = m;
  if (was === "heldout" && m !== "heldout") hoLeave();
  if (was === "views" && m !== "views") u2vClose();
  if (m === "grid") { u2Sync(); drawCentroid(); u2Grid(); }
  else if (m === "views") { u2CloseGrid(); u2Sync(); drawCentroid(); u2vOpen(); }
  else if (m === "heldout") { u2CloseGrid(); u2Sync(); hoEnter(); }
  else { u2CloseGrid(); updateElectrodes(); u2Sync(); drawCentroid(); }
}

// ── the grid of small multiples ──────────────────────────────────────────────
function u2Panels() {
  const defs = u2Defs(), K = defs.length, pos = u2Pos(), cur = u2Split(RUN0.id);
  if (UI2.gridBy === "clusters")
    return defs.map((d, i) => ({ runId: RUN0.id, k: KSEL, cluster: d.cluster, pos: i, K,
                                 title: `#${i + 1}`, sub: `cluster ${d.cluster}` }));
  if (UI2.gridBy === "algorithms")
    return U2_METHODS.map(([m, lab]) => {
      const r = u2Run(m, cur.fset);
      return r ? { runId: r.id, k: KSEL, pos, K, title: lab,
                   sub: REP_LABEL[cur.fset] || cur.fset } : null;
    }).filter(Boolean);
  return U2_FSETS.map(([f]) => {
    const r = u2Run(cur.method, f);
    return r ? { runId: r.id, k: KSEL, pos, K, title: REP_LABEL[f] || f,
                 sub: U2_MLABEL[cur.method] || cur.method } : null;
  }).filter(Boolean);
}

// ONE crop box for the whole grid, measured with every contact of the run drawn, the way
// the report measures its own. Without it each panel is trimmed to its own dots, so a
// tight cluster fills its cell and a spread one shrinks — the panels would stop being
// comparable, which is the entire point of a grid.
async function u2Box() {
  u2DropElec();
  u2AddElec(u2Mesh(labelsForK(), loadingsForK(), new Set(RUN.clusters || []),
                   () => [255, 232, 64], 0, RUN.cohort_id));
  const b = await new Promise(res => {
    requestAnimationFrame(() => {
      try { nv.drawScene(); } catch (e) {}
      const box = inkBox(canvasEl, true), pad = 10;
      res(box ? { x: Math.max(0, box.x - pad), y: Math.max(0, box.y - pad),
                  w: Math.min(canvasEl.width, box.w + 2 * pad),
                  h: Math.min(canvasEl.height, box.h + 2 * pad) } : null);
    });
  });
  u2DropElec();
  return b;
}

async function u2Snap(p, box, w) {
  const D = await u2Data(p.runId, p.k);
  if (!D || !D.lab) return null;
  const ids = D.clusters || [];
  const cid = (p.cluster !== undefined) ? p.cluster : ids[p.pos];
  if (cid === undefined) return null;
  // the drawn set (2026-12-02): this panel's own cluster in the by-clusters grid; in the cross-run
  // grids the positions selected in the current run, in this run's ids - every cluster when none
  const posSel = UI2.sel.size ? [...UI2.sel].map(c => u2Defs().findIndex(x => x.cluster === c)) : ids.map((_, i) => i);
  const want = (p.cluster !== undefined) ? new Set([cid])
             : new Set(posSel.filter(i => i >= 0 && i < ids.length).map(i => ids[i]));
  if (!want.size) return null;
  const posOf = new Map(ids.map((c, i) => [c, i]));
  const az = nv.scene.renderAzimuth, el = nv.scene.renderElevation;
  u2DropElec();
  u2AddElec(u2Mesh(D.lab, D.load, want, hit => u2Hue(posOf.has(hit[0]) ? posOf.get(hit[0]) : p.pos, p.K),
                   state.minLoad, D.cohort, p.K, D.typ, D.G));
  const im = box ? await captureRaw(az, el, w, box, true)
                 : await captureView(az, el, w, true);
  u2DropElec();
  // counted the same way as the chips: the contacts this panel actually drew
  const T = u2TallyOf(`${p.runId}|${p.k}`, D.lab, D.load, D.cohort, null, D.G, p.k, D.typ);
  const one = want.size === 1;
  return { im, cid, n: [...want].reduce((s, c) => s + (T.n[c] || 0), 0), many: one ? 0 : want.size,
           rows: one ? (D.sizes || {})[String(cid)] : undefined, dom: one ? u2Dom(T.pat[cid]) : null };
}

// ── THREE LIVE VIEWS (2026-12-02, Lora: "bigger, in the same look as the single brain, the screen
// right of the header split in three; drag / scroll per view; electrodes refreshed in all three").
// ONE Niivue scene, drawn three times per refresh into three canvases: the top (both hemispheres)
// on the left, the right hemisphere from the right and the left from the left stacked on the right.
// Each view has a fixed camera (scroll zooms it; no dragging). The contacts are built once per
// change as three meshes (left / right / both) and switched per view, so nothing is rebuilt while
// dragging; any redraw of the live scene marks the three for a refresh. Key o.
const U2V = { on:false, dirty:false, raf:null, drag:null, size:null, inRender:false, meshes:{},
  views:[{ id:"top", hemi:"both", az:0, el:90, zoom:1.7, label:"top \u00b7 both hemispheres" },
         { id:"rh", hemi:"rh", az:270, el:0, zoom:1.6, label:"right lateral \u00b7 right hemisphere" },
         { id:"lh", hemi:"lh", az:90, el:0, zoom:1.6, label:"left lateral \u00b7 left hemisphere" }] };
function u2vBuild() {
  const box = document.createElement("div");
  box.id = "u2views";
  box.innerHTML = U2V.views.map(v =>
    `<figure data-v="${v.id}"><canvas></canvas><span>${u2esc(v.label)}</span></figure>`).join("");
  document.body.appendChild(box);
  for (const v of U2V.views) {
    const fig = box.querySelector(`figure[data-v="${v.id}"]`);
    // the orientation is fixed (Lora, 2026-12-02: "dragging shouldn't be possible"); scroll zooms the view
    fig.onwheel = e => {
      e.preventDefault();
      v.zoom = Math.max(1, Math.min(4, v.zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1)));
      u2vRender(v);
    };
  }
  window.addEventListener("resize", () => { if (U2V.on) { u2vSize(); U2V.dirty = true; } });
}
function u2vSize() {
  const dpr = window.devicePixelRatio || 1;
  for (const v of U2V.views) {
    const cv = document.querySelector(`#u2views figure[data-v="${v.id}"] canvas`);
    const r = cv.getBoundingClientRect();
    cv.width = Math.max(2, Math.round(r.width * dpr)); cv.height = Math.max(2, Math.round(r.height * dpr));
  }
}
// the contacts, as three meshes: the left hemisphere's, the right's, both - the lateral views show
// one side's dots only, as the cluster cards do
function u2vMeshes() {
  u2DropElec();
  U2V.meshes = {};
  if (state.showElec) {
    const defs = u2Defs(), K = defs.length, pos = new Map(defs.map((d, i) => [d.cluster, i]));
    const was = HEMI_ONLY;
    for (const h of ["lh", "rh", "both"]) {
      HEMI_ONLY = h === "both" ? null : h;
      const ms = u2Mesh(labelsForK(), loadingsForK(), u2Want(),
                        hit => u2Hue(pos.has(hit[0]) ? pos.get(hit[0]) : 0, K), state.minLoad, RUN.cohort_id,
                        undefined, typForK(), u2Gfull());
      if (ms) { for (const m of ms) { m.visible = false; nv.addMesh(m); } U2V.meshes[h] = ms; U2_ELEC.push(...ms); }
    }
    HEMI_ONLY = was;
    elecMesh = U2_ELEC[U2_ELEC.length - 1] || null;   // what the page's own removal finds
  }
  U2V.dirty = true;
}
function u2vRender(v) {
  const cv = document.querySelector(`#u2views figure[data-v="${v.id}"] canvas`);
  if (!cv || !nv) return;
  U2V.inRender = true;
  try {
    // ZOOM BY CROPPING, not by moving the camera: a camera zoom clips the glass surface at the near
    // plane. The frame is drawn v.zoom times larger than the section and its centre is copied in.
    const W = cv.width, H = cv.height, z = v.zoom;
    nv.canvas.width = Math.round(W * z); nv.canvas.height = Math.round(H * z);
    for (const h of ["lh", "rh"]) { const m = hemis[h] && hemis[h].mesh; if (m) m.visible = (v.hemi === "both" || h === v.hemi); }
    for (const [h, ms] of Object.entries(U2V.meshes)) for (const m of ms) m.visible = (h === v.hemi);
    nv.scene.renderAzimuth = v.az; nv.scene.renderElevation = v.el; nv.scene.volScaleMultiplier = 1;
    nv.drawScene();
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(nv.canvas, Math.round((nv.canvas.width - W) / 2), Math.round((nv.canvas.height - H) / 2), W, H, 0, 0, W, H);
  } catch (e) { console.warn("three views:", e); }
  U2V.inRender = false;
}
function u2vLoop() {
  if (!U2V.on) return;
  if (U2V.dirty) { U2V.dirty = false; for (const v of U2V.views) u2vRender(v); }
  U2V.raf = requestAnimationFrame(u2vLoop);
}
function u2vOpen() {
  if (U2V.on) return;
  U2V.on = true;
  U2V.size = { w: nv.canvas.width, h: nv.canvas.height, az: nv.scene.renderAzimuth,
               el: nv.scene.renderElevation, zoom: nv.scene.volScaleMultiplier };
  if (!nv.__u2vDraw) {                       // any redraw of the live scene marks the views for a refresh
    nv.__u2vDraw = nv.drawScene.bind(nv);
    nv.drawScene = function () { const r = nv.__u2vDraw(); if (U2V.on && !U2V.inRender) U2V.dirty = true; return r; };
  }
  $("u2views").classList.add("on");
  u2vSize();
  u2vMeshes();
  u2vLoop();
}
function u2vClose() {
  if (!U2V.on) return;
  U2V.on = false;
  if (U2V.raf) cancelAnimationFrame(U2V.raf);
  U2V.raf = null; U2V.drag = null;
  $("u2views").classList.remove("on");
  u2DropElec();
  U2V.meshes = {};
  for (const h of ["lh", "rh"]) { const m = hemis[h] && hemis[h].mesh; if (m) m.visible = true; }
  const s = U2V.size;
  if (s) { nv.scene.renderAzimuth = s.az; nv.scene.renderElevation = s.el; nv.scene.volScaleMultiplier = s.zoom; }
  try { nv.resizeListener(); } catch (e) { if (s) { nv.canvas.width = s.w; nv.canvas.height = s.h; } }
}

// ── THE TOUR (2026-12-03, Lora: "a nice demo click by click animated visual in the beginning for
// those who want to know how to use the site, mainly on what the values mean"). A spotlight flies
// from control to control with a card that says what the numbers mean, and clicks for the viewer
// where a click shows it (a chip, the slider, the colour switch). First visit only, the ? in the
// hint replays it; Esc skips, arrows and Enter step. Held-out and grid are left out for now.
const tourSleep = ms => new Promise(r => setTimeout(r, ms));
async function tourChips() {
  const b = document.querySelector("#u2chips button");
  if (!b) return;
  b.click(); await tourSleep(1500); b.click(); await tourSleep(500);
}
async function tourSlider() {
  const s = $("minLoad");
  if (!s || s.disabled) return;
  for (const v of ["35", "0"]) {
    s.value = v;
    s.dispatchEvent(new Event("input", { bubbles: true }));
    s.dispatchEvent(new Event("change", { bubbles: true }));
    await tourSleep(1500);
  }
}
async function tourColour() {
  for (const c of ["patient", "dk", "cluster"]) {
    const b = document.querySelector(`#u2colour button[data-c="${c}"]`);
    if (b) b.click();
    await tourSleep(1600);
  }
}
const U2_TOUR = [
  { el: "#ctlHead", title: "What this page is",
    text: "One clustering of the language-task electrodes at a time, on a glass brain. A run is a feature set "
        + "(how each electrode's response is described) times an algorithm. This tour says what the numbers mean. "
        + "Esc skips it, the ? at the bottom brings it back." },
  { el: "#u2runs", title: "Runs: feature set \u00d7 algorithm",
    text: "Rows are feature sets, columns are algorithms, the ticked cell is the run on screen. The grey digit in "
        + "every cell is the highest K at which no cluster is over half one patient, at the minimum loading set "
        + "below. Clicking a cell switches runs and lands on the matched cluster." },
  { el: "#kRow", title: "K, the number of clusters",
    text: "The marked K is the published cut; the others re-cut the same run from its sweep. Every number on the "
        + "page follows the K shown." },
  { el: "#u2chips", title: "The clusters", do: tourChips,
    text: "One chip per cluster, in figure order (#1 is the first block of FIG 1). The number is the contacts "
        + "whose loading on that cluster reaches the minimum (a contact can count in several); a red star means "
        + "one patient holds more than half of them. Nothing selected draws every cluster; a click narrows to "
        + "that cluster, another click drops it again." },
  { rect: () => ({ left: 330, top: 70, width: Math.max(200, innerWidth - 330 - 360), height: Math.max(200, innerHeight - 190) }),
    title: "The contacts",
    text: "Colour is the cluster; a contact in several clusters is a pie, one wedge per cluster, its angle that "
        + "loading's share. How strong the colour is says how decisively the contact belongs: its top loading's "
        + "lead over the other components. Below a lead of 6 it fades to grey and into the glass. "
        + "Size says how typical its response is of its cluster: the closest to the cluster's centroid are "
        + "the largest." },
  { el: "#u2loadwrap", title: "Minimum loading", do: tourSlider,
    text: "A loading is the share of a contact's response on its component; the shares sum to 1 over the K "
        + "components, so the green mark, 1/K, is chance. A contact belongs to every cluster its loading reaches: "
        + "the slider's minimum, at least chance. The chip counts and the grey K in the matrix follow it. Hard "
        + "partitions (k-means, Ward) have no loadings: one cluster per contact." },
  { el: "#u2typwrap", title: "Mahalanobis",
    text: "Keeps the share of each cluster closest to its centroid, by the rank of the diagonal Mahalanobis "
        + "distance (every feature over the cluster's own SD). 100% keeps all; what is cut is neither drawn nor "
        + "counted. The Encodings buttons switch the size (typicality) and the colour and transparency (loading) "
        + "off one at a time, to read one without the other." },
  { el: "#u2colour", title: "Contact colour", do: tourColour,
    text: "By patient gives every patient a hue, to see when a cluster is one patient's strip. By DK region "
        + "colours each contact by its Desikan-Killiany region, the largest-weight cortical label of its "
        + "electrodes table or the parcel whose white matter it sits in, in FreeSurfer's colours, with a "
        + "legend of the regions present." },
  { el: "#centroidPanel", title: "The centroid",
    text: "The cluster's mean time-frequency response per condition, audio, picture, reading, over its members "
        + "above the minimum loading, weighted by loading, on the representation chosen under Centroid on. "
        + "The band is one SD." },
  { el: "#u2mode", title: "Views",
    text: "One draws the selected clusters. Overlay draws several, a contact in more than one of them as a pie. "
        + "Three views (key o) shows the top and both laterals at once. Keys: arrows for cluster and feature set, "
        + "1 2 3 for the algorithm, r held turns the brain." },
];
const TOUR = { i: -1, on: false, running: false };
function u2TourBuild() {
  const t = document.createElement("div");
  t.id = "u2tour";
  t.innerHTML = `<div class="spot"></div><div class="card"><div class="n"></div><h4></h4><p></p>
    <div class="bar"><i></i></div><div class="btns"><button type="button" data-a="back">back</button>
    <button type="button" data-a="skip">skip</button><button type="button" data-a="next" class="on">next</button></div></div>`;
  document.body.appendChild(t);
  t.querySelectorAll("button").forEach(b => { b.onclick = () => {
    const a = b.dataset.a;
    if (a === "next") u2TourGo(TOUR.i + 1); else if (a === "back") u2TourGo(TOUR.i - 1); else u2TourEnd();
  }; });
  window.addEventListener("keydown", e => {
    if (e.target && (e.target.tagName === "SELECT" || e.target.tagName === "INPUT")) return;
    if (!TOUR.on) { if (e.key === "?") { u2TourStart(); e.preventDefault(); } return; }
    if (e.key === "Escape") u2TourEnd();
    else if (e.key === "ArrowRight" || e.key === "Enter") u2TourGo(TOUR.i + 1);
    else if (e.key === "ArrowLeft") u2TourGo(TOUR.i - 1);
    else return;
    e.preventDefault(); e.stopPropagation();
  }, true);
  window.addEventListener("resize", () => { if (TOUR.on) u2TourPlace(); });
}
function u2TourStart() {
  if (!$("u2tour")) u2TourBuild();
  if (UI2.mode !== "single") u2SetMode("single");
  TOUR.on = true;
  $("u2tour").classList.add("on");
  u2TourGo(0);
}
function u2TourEnd() {
  TOUR.on = false; TOUR.i = -1;
  const t = $("u2tour"); if (t) t.classList.remove("on");
  try { localStorage.setItem("u2tour", "seen"); } catch (e) {}
}
async function u2TourGo(i) {
  if (!TOUR.on || TOUR.running) return;
  if (i >= U2_TOUR.length) return u2TourEnd();
  if (i < 0) i = 0;
  TOUR.i = i; TOUR.running = true;
  const s = U2_TOUR[i], t = $("u2tour");
  t.querySelector(".n").textContent = `${i + 1} / ${U2_TOUR.length}`;
  t.querySelector("h4").textContent = s.title;
  t.querySelector("p").textContent = s.text;
  t.querySelector(".bar i").style.width = `${100 * (i + 1) / U2_TOUR.length}%`;
  t.querySelector('button[data-a="back"]').disabled = i === 0;
  t.querySelector('button[data-a="next"]').textContent = i === U2_TOUR.length - 1 ? "done" : "next";
  const el = s.el ? document.querySelector(s.el) : null;
  if (el && el.scrollIntoView) el.scrollIntoView({ block: "nearest" });
  u2TourPlace();
  if (s.do) { try { await s.do(); } catch (e) {} u2TourPlace(); }
  TOUR.running = false;
}
function u2TourPlace() {
  const s = U2_TOUR[TOUR.i]; if (!s) return;
  const t = $("u2tour"), spot = t.querySelector(".spot"), card = t.querySelector(".card");
  const el = s.el ? document.querySelector(s.el) : null;
  const pad = s.pad === undefined ? 6 : s.pad;
  const r = s.rect ? s.rect() : (el ? el.getBoundingClientRect()
                               : { left: innerWidth / 2 - 150, top: innerHeight / 2 - 100, width: 300, height: 200 });
  const x = r.left - pad, y = r.top - pad, w = r.width + 2 * pad, h = r.height + 2 * pad;
  Object.assign(spot.style, { left: x + "px", top: y + "px", width: w + "px", height: h + "px" });
  // the card sits right of the spot when there is room, else below it, else above
  const cw = 360, ch = card.offsetHeight || 220;
  let cx = x + w + 14, cy = y;
  if (cx + cw > innerWidth - 10) { cx = Math.min(x, innerWidth - cw - 10); cy = y + h + 14; }
  if (cy + ch > innerHeight - 10) cy = Math.max(10, y - ch - 14);
  Object.assign(card.style, { left: Math.max(10, cx) + "px", top: Math.max(10, cy) + "px" });
}

// ── HOLD r TO ROTATE (2026-12-02, Lora): the brain turns about the vertical axis while r is held,
// a full turn in 12 seconds; released, it stays where it is. The live canvas only.
let U2_ROT = null;
function u2RotStart() {
  if (U2_ROT || UI2.gridOpen || U2V.on) return;
  let last = performance.now();
  const step = now => {
    if (!U2_ROT) return;
    const dt = now - last; last = now;
    try { nv.scene.renderAzimuth = (nv.scene.renderAzimuth + 360 * dt / 12000) % 360; nv.drawScene(); } catch (e) {}
    U2_ROT = requestAnimationFrame(step);
  };
  U2_ROT = requestAnimationFrame(step);
}
function u2RotStop() { if (U2_ROT) { cancelAnimationFrame(U2_ROT); U2_ROT = null; } }
window.addEventListener("keyup", e => { if (e.key === "r") u2RotStop(); });
window.addEventListener("blur", u2RotStop);

function u2Head(txt, sub, prog) {
  $("u2gh").innerHTML = `<div class="t">${u2esc(txt)}</div><div class="s">${u2esc(sub)}</div>
    <div class="sp"></div>
    <button type="button" data-v="left">left</button>
    <button type="button" data-v="right">right</button>
    <button type="button" data-v="top">top</button>
    <button type="button" data-v="front">front</button>
    <button type="button" data-v="live">live angle</button>
    <button type="button" data-v="close">close ✕</button>
    <div class="s" id="u2prog">${u2esc(prog || "")}</div>`;
  $("u2gh").querySelectorAll("button[data-v]").forEach(b => {
    b.onclick = () => {
      const v = b.dataset.v;
      if (v === "close") return u2SetMode("single");
      const A = { left:[90, 0], right:[270, 0], top:[0, 90], front:[180, 0] }[v];
      if (A) { nv.scene.renderAzimuth = A[0]; nv.scene.renderElevation = A[1]; }
      u2Grid();
    };
  });
}

// The minimum-loading slider moved. It changes which contacts are drawn, so the counts
// and the composition on every chip and card change with it - and an open grid is now
// showing the wrong dots, so it re-captures once the slider settles rather than on every
// pixel of the drag.
let u2GridTimer = null;
function u2GridSoon() {
  if (!UI2.gridOpen) return;
  clearTimeout(u2GridTimer);
  u2GridTimer = setTimeout(() => { if (UI2.busy) return u2GridSoon(); u2Grid(); }, 450);
}
function u2MinLoad() {
  if (!UI2.on) return;
  u2Runs();   // the grey K in every run cell follows the gate
  // drawCentroid too: the panel is computed FROM state.minLoad - renderCentroid takes
  // it and cenMean weights every electrode by it - so without this the slider moved
  // the number and left the drawing at the previous threshold. The strip follows on
  // u2GridSoon's rebuild, which is debounced on purpose: it can hold 1400 canvases.
  u2Chips(); u2Cens(); u2SyncColour(); drawCentroid(); u2GridSoon();   // the class counts follow the gate
}

function u2CloseGrid() {
  u2SampClose();                     // the strip is part of the grid, not of the run
  UI2.gridOpen = false;
  const g = $("u2grid"); if (g) g.classList.remove("on");
  document.body.classList.remove("u2gridon");
}

async function u2Grid() {
  if (UI2.busy || !RUN) return;
  const seq = ++UI2.seq;
  UI2.gridOpen = true;
  $("u2grid").classList.add("on");
  document.body.classList.add("u2gridon");
  const panels = u2Panels(), cur = u2Split(RUN0.id);
  const what = UI2.gridBy === "clusters"
    ? `${U2_MLABEL[cur.method] || cur.method} · ${REP_LABEL[cur.fset] || cur.fset} · K=${KSEL}`
    : UI2.gridBy === "algorithms"
      ? `${u2PosLabel()} · ${REP_LABEL[cur.fset] || cur.fset} · K=${KSEL}`
      : `${u2PosLabel()} · ${U2_MLABEL[cur.method] || cur.method} · K=${KSEL}`;
  u2Head(UI2.gridBy === "clusters" ? "Every cluster, one angle"
       : UI2.gridBy === "algorithms" ? "The same position, three algorithms"
       : "The same position, four feature sets", what, "capturing…");
  const gg = $("u2gg");
  gg.innerHTML = panels.map((p, i) =>
    `<figure data-i="${i}" style="--c:${u2CSS(u2Hue(p.pos, p.K))}">
       <div class="miss">…</div>
       <div class="cap"><span class="sw"></span><b>${u2esc(p.title)}</b>
         <span class="lab">${u2esc(p.sub)}</span></div>
     </figure>`).join("");
  u2Lock(true);
  const W = Math.max(220, Math.min(520, Math.round(canvasEl.width / 3)));
  try {
    const box = await u2Box();
    for (let i = 0; i < panels.length; i++) {
      if (seq !== UI2.seq) return;                       // superseded by a newer grid
      const r = await u2Snap(panels[i], box, W);
      const fig = gg.querySelector(`figure[data-i="${i}"]`);
      if (!fig) continue;
      const slot = fig.querySelector(".miss, img");
      if (r && r.im && r.im.data) {
        const im = document.createElement("img");
        im.src = r.im.data;
        im.alt = `${panels[i].title} — ${panels[i].sub}`;
        slot.replaceWith(im);
        fig.dataset.cluster = r.cid;
        fig.dataset.run = panels[i].runId;
        fig.querySelector(".cap").innerHTML =
          `<span class="sw"></span><b>${u2esc(panels[i].title)}</b>${u2DomMark(r.dom)}`
          + `<span class="lab">${u2esc(panels[i].sub)} · n=${r.n}${r.many ? ` · ${r.many} clusters` : ""}`
          + `${r.dom ? ` (${u2esc(r.dom.pid)} ${u2DomPct(r.dom)}%)` : ""}</span>`;
        fig.title = `cluster ${r.cid} · ${r.n} contacts drawn`
                  + `${r.rows !== undefined ? " of " + r.rows + " in the run" : ""}`
                  + u2DomText(r.dom);
      } else {
        slot.textContent = "not published at this K";
      }
      const pr = $("u2prog"); if (pr) pr.textContent = `${i + 1} / ${panels.length}`;
    }
    const pr = $("u2prog");
    if (pr) pr.textContent = `${panels.length} panels · click one to open it`;
    const here = (u2Defs()[u2Pos()] || {}).cluster;
    gg.querySelectorAll("figure").forEach(f => {
      f.classList.toggle("on", f.dataset.run === RUN0.id
                               && Number(f.dataset.cluster) === Number(here));
      // hovering previews that cluster's centroid in the panel at the bottom left;
      // only within one run, since the centroid bundle is loaded per run
      if (UI2.gridBy === "clusters") {
        f.onmouseenter = () => u2Preview(Number(f.dataset.cluster));
        f.onmouseleave = () => drawCentroid();
      }
      // ONE click opens the cluster, TWO show the electrodes it contains. The open
      // waits out the double-click window: fired at once it closes the grid before
      // the second click can land, and the strip belongs to the grid.
      let hold = null;
      f.onclick = () => {
        if (hold) return;
        hold = setTimeout(async () => {
          hold = null;
          const runId = f.dataset.run, cid = Number(f.dataset.cluster);
          if (!runId) return;
          UI2.mode = "single"; u2CloseGrid();
          if (runId !== RUN0.id) await u2GoRun(runId);
          else {
            const d = u2Defs().find(x => Number(x.cluster) === cid);
            if (d) { UI2.sel = new Set([cid]); u2Pick(d.id); }
          }
          updateElectrodes(); u2Sync();
        }, 240);
      };
      f.ondblclick = () => {
        if (hold) { clearTimeout(hold); hold = null; }
        if (!f.dataset.run || f.dataset.cluster === undefined) return;
        u2SampToggle(Number(f.dataset.cluster), f.dataset.run);
      };
    });
  } catch (e) {
    console.error("compare grid failed:", e);
    const pr = $("u2prog"); if (pr) pr.textContent = "failed — see the console";
  } finally {
    u2Lock(false);
    updateElectrodes();                 // the live view comes back exactly as it was
    // K moving under the strip is fine - the same cluster at another cut. The RUN
    // moving is not: cluster 3 of k-means is not cluster 3 of cNMF, and re-aiming
    // the id would draw different electrodes under an unchanged heading.
    if (UI2.samp) { if (UI2.samp.runId !== RUN0.id) u2SampClose(); else u2Samples(); }
  }
}

// ── the electrodes behind a cluster ──────────────────────────────────────────
// A centroid is a mean, and the mean of unlike things looks exactly like a type. These
// panels draw the electrodes THEMSELVES - one small concatenated ERSP per electrode -
// underneath the grid, so the mean and the things it is a mean of are on screen at the
// same time. Double-click a panel, or press v. Nothing is fetched: x_<fset>.bin IS the
// matrix the centroid is averaged from, and cenWeights() already says which rows belong.
const U2_SW = 300, U2_SH = 132;        // the backing store of one sample canvas
let _u2SampObs = null;                 // panels draw as they scroll in, not all at once

// Row i of the feature matrix, as the stats object renderCentroid draws. No SD: one
// electrode has no spread.
function cenRow(i, rep) {
  const g = cenGeom(rep); if (!g) return null;
  const X = _cenX.get(g.rep);
  if (!X || X.length !== g.n * g.F || i < 0 || i >= g.n) return null;
  const s = CEN_INDEX.x_scale, mean = new Float32Array(g.F), b = i * g.F;
  for (let f = 0; f < g.F; f++) mean[f] = X[b + f] * s;
  return { mean, sd:null, empty:false, g, w:null, nMembers:1, nPass:1, weighted:false };
}
// "PAT_3066|HAD1" per row, if the bundle published the electrode order it proves
// identical across runs. A bundle from before row_keys was added still works - it just
// cannot put a name on a panel, and says "row 142" instead.
function cenRowName(i) {
  const keys = CEN_INDEX && CEN_INDEX.row_keys;
  if (!keys || !keys[i]) return { pid:"", el:"row " + i };
  const p = String(keys[i]).split("|");
  return { pid:p[0] || "", el:p[1] || ("row " + i) };
}

function u2SampClose() {
  UI2.samp = null;
  if (_u2SampObs) { _u2SampObs.disconnect(); _u2SampObs = null; }
  const g = $("u2grid"); if (g) g.classList.remove("sampon");
  const s = $("u2samp"); if (s) s.innerHTML = "";
}
// v and double-click are the same toggle; asking again for the cluster already open
// closes it. The membership definition starts as the one the centroid panel is showing,
// so the strip underneath is the mean above broken into its parts and not another cut.
function u2SampToggle(cid, runId) {
  const id = runId || (RUN0 && RUN0.id);
  if (cid === undefined || Number.isNaN(Number(cid))) return;
  if (UI2.samp && UI2.samp.cid === Number(cid) && UI2.samp.runId === id) return u2SampClose();
  const paper = !!(($("cpPaper") || {}).checked);
  UI2.samp = { cid:Number(cid), runId:id, scale:"centroid",
               by:(paper || !(CEN && CEN.W)) ? "argmax" : "load" };
  u2Samples();
}

function u2Samples() {
  const S = $("u2samp"), G = $("u2grid");
  if (!S || !G || !UI2.samp) return;
  G.classList.add("sampon");
  const note = t => { S.innerHTML = `<div class="note">${u2esc(t)}</div>`; };
  const cid = UI2.samp.cid, k = Number(KSEL);
  // the centroid bundle is loaded for ONE run at a time, so these can only ever be the
  // open run's electrodes. The algorithm and feature-set grids show other runs' panels.
  if (UI2.samp.runId !== (RUN0 && RUN0.id))
    return note("that panel belongs to another run \u2014 open it (\u2193 \u2191 or 1 2 3), then press v");
  if (!CEN || !CEN_INDEX) return note("no centroid bundle for this run");
  if (!CEN.meta.ks.includes(k)) return note(`this run has no cut at K=${k}`);
  const g = cenGeom(CEN_REP); if (!g) return note("no geometry for " + CEN_REP);
  if (!_cenX.get(g.rep)) {                       // the matrix for a cross-run "shown on"
    cenX(g.rep).then(() => { if (UI2.samp) u2Samples(); });
    return note("loading the electrode matrix\u2026");
  }
  const lab = CEN.meta.labels[String(k)];
  const r = cenWeights(k, cid, state.minLoad, false);
  if (!r || !lab) return note("no membership at this K");
  const weighted = r.weighted, byLoad = UI2.samp.by === "load" && weighted;
  // WHICH ELECTRODES. "argmax" is the paper's definition - the ones whose largest
  // loading is this cluster. "loading" is the panel's - every electrode at or over the
  // minimum, which takes in electrodes that belong more to another cluster, and those
  // are the ones worth looking at. Strongest loading first, so the top of the strip is
  // the cluster at its purest and the bottom is where it frays.
  // the RAW loading, not cenWeights's: that one is zeroed under the minimum, which is
  // right for a weighted mean and wrong for a label - an argmax member just under the
  // slider would read 0.00 and sort to the bottom of its own cluster. The minimum still
  // decides which electrodes the loading view shows; it does not decide the number.
  const woff = weighted ? CEN.meta.w_offsets[String(k)] : undefined;
  const rawW = i => woff === undefined ? 0 : CEN.W[woff + i * k + cid] * CEN.meta.w_scale;
  const rows = [];
  for (let i = 0; i < g.n; i++) {
    const isMem = lab[i] === cid;
    if (byLoad ? !(r.w[i] > 0) : !isMem) continue;
    rows.push({ i, w: weighted ? rawW(i) : 1, isMem });
  }
  rows.sort((a, b) => (b.w - a.w) || (a.i - b.i));
  if (!rows.length) return note("no electrode in this cluster at that definition");
  const nm = (RUN && RUN.clusters) ? RUN.clusters.map(Number).indexOf(cid) + 1 : 0;
  const defTxt = byLoad
    ? `loading \u2265 ${state.minLoad.toFixed(2)} \u00b7 ${r.nMembers} of them are argmax members`
    : weighted ? `argmax members \u00b7 ${r.nPass} clear loading ${state.minLoad.toFixed(2)}`
               : "members of a hard partition \u00b7 no loadings to order by";
  // a line panel is bounded by CEN_YLIM, a heatmap by CEN_VLIM - name the one the reader
  // is actually looking at. There is no per-strip scale any more: the limits are fixed
  // and shared, so the escape hatch this used to need is gone with it.
  const scTxt =
      `the shared \u00b1${g.nb <= 2 ? CEN_YLIM : cenLimits(0, g.rep).vlim} ${g.unit} scale \u2014 the same on every feature set with this unit, `
      + `so this panel, the centroid above it and any other run are comparable by eye`;
  S.innerHTML =
    `<div class="sh">
       <div class="t">Cluster ${cid}${nm ? ` (#${nm})` : ""} \u00b7 ${rows.length} electrodes</div>
       <div class="s">${u2esc(defTxt)} \u00b7 on ${u2esc(REP_LABEL[g.rep] || g.rep)} \u00b7 ${u2esc(scTxt)}</div>
       <div class="sp"></div>
       <button type="button" data-a="load"${weighted ? "" : " disabled"}>loading</button>
       <button type="button" data-a="argmax">argmax</button>
       <button type="button" data-a="close">close \u2715</button>
     </div><div class="rows">`
    + rows.map(x => {
        const n = cenRowName(x.i);
        return `<div class="r${x.isMem ? "" : " weak"}" data-i="${x.i}" style="--c:${clusterCSS(cid)}"`
             + ` title="${u2esc(n.pid + " " + n.el)}${weighted ? ` \u00b7 loading ${x.w.toFixed(3)}` : ""}`
             + `${x.isMem ? " \u00b7 argmax member" : " \u00b7 argmax goes to another cluster"}">`
             + `<canvas width="${U2_SW}" height="${U2_SH}"></canvas>`
             + `<div class="c"><b>${u2esc(n.pid)}</b><span>${u2esc(n.el)}</span>`
             + `<span class="lab">${weighted ? x.w.toFixed(2) : ""}</span></div></div>`;
      }).join("")
    + `</div>`;
  S.querySelectorAll(".sh button[data-a]").forEach(b => {
    b.classList.toggle("on", b.dataset.a === UI2.samp.by);
    b.onclick = () => {
      const a = b.dataset.a;
      if (a === "close") return u2SampClose();
      UI2.samp.by = a;
      u2Samples();
    };
  });
  S.scrollTop = 0;
  // DRAWN AS THEY SCROLL IN. A cluster at K=6 can hold 400 electrodes, and 400 canvases
  // drawn up front lock the tab for seconds and hold tens of MB of backing store. Each
  // is drawn once, the first time it comes near the viewport, and then left alone.
  if (_u2SampObs) _u2SampObs.disconnect();
  _u2SampObs = new IntersectionObserver(es => {
    for (const e of es) {
      if (!e.isIntersecting) continue;
      const el = e.target;
      if (_u2SampObs) _u2SampObs.unobserve(el);
      if (el.dataset.drawn) continue;
      el.dataset.drawn = "1";
      const cv = el.querySelector("canvas"), st = cenRow(Number(el.dataset.i), g.rep);
      if (!cv || !st) continue;
      renderCentroid(cv.getContext("2d"), cv.width, cv.height, k, cid, g.rep, 0, false,
                     cv.width / 380, st);
    }
  }, { root:S, rootMargin:"320px 0px" });
  S.querySelectorAll(".r").forEach(el => _u2SampObs.observe(el));
}

// ── keys ─────────────────────────────────────────────────────────────────────
function u2Keys(e) {
  if (!UI2.on || UI2.busy) return;
  if (e.target && (e.target.tagName === "SELECT" || e.target.tagName === "INPUT")) return;
  const defs = u2Defs(), pos = u2Pos(), cur = u2Split(RUN0.id);
  const step = (arr, val, d) => {
    const i = arr.findIndex(x => x[0] === val);
    return arr[(Math.max(0, i) + d + arr.length) % arr.length][0];
  };
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    const d = defs[(pos + (e.key === "ArrowRight" ? 1 : defs.length - 1)) % defs.length];
    if (d) {
      UI2.sel = new Set([d.cluster]);
      u2Pick(d.id);
      if (UI2.mode === "grid" && UI2.gridOpen) u2Grid();
    }
  } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    const r = u2Run(cur.method, step(U2_FSETS, cur.fset, e.key === "ArrowDown" ? 1 : -1));
    if (r) u2GoRun(r.id);
  } else if (e.key === "1" || e.key === "2" || e.key === "3") {
    const m = U2_METHODS[Number(e.key) - 1], r = m && u2Run(m[0], cur.fset);
    if (r) u2GoRun(r.id);
  } else if (e.key === "g") {
    u2SetMode(UI2.mode === "grid" ? "single" : "grid");
  } else if (e.key === "o") {
    u2SetMode(UI2.mode === "views" ? "single" : "views");
  } else if (e.key === "r") {
    if (!e.repeat) u2RotStart();           // held: the key repeats, the loop runs once
  } else if (e.key === "v") {
    // the electrodes behind the SELECTED panel. The strip sits under the grid and
    // is only readable against the means it came from - so rather than do nothing
    // with the grid shut (which read as a dead key), v opens the grid itself.
    const d = u2Defs()[u2Pos()];
    if (!d || d.cluster === undefined) return;
    if (!UI2.gridOpen) {
      u2SetMode("grid");
      if (!UI2.gridOpen) return;   // u2Grid() bails while a capture is in flight;
    }                              // never leave the strip under no grid
    u2SampToggle(d.cluster, RUN0.id);
  } else { return; }
  e.preventDefault();
}


// ── HELD-OUT PLACEMENT (2026-11-01) ───────────────────────────────────────────
// Where a type's electrodes land when a model that never saw their patient places them:
// prediction strength (Tibshirani & Walther 2005) blocked by patient, and the stricter
// half-split version (Lange et al. 2004). Data: runs/<run>/heldout.json, written by
// make_heldout_bundle.py from the MMD script's confusion tables at the paper's K of the
// run's feature set. The panel follows the validation story - the question, one number,
// per type, where the misses go, on the brain, is it patients, what it means, the
// distances - and every statement ends with the paper it rests on.
const HO = { data:null, run:null, index:null, src:"lopo", colour:"miss", pat:"", row:null,
             cell:null, byIdx:null, pos:null, allPat:false };
const HO_REFS = {
  TW05: ["Tibshirani & Walther 2005", "Tibshirani R, Walther G (2005). Cluster validation by prediction strength. Journal of Computational and Graphical Statistics 14(3): 511-528."],
  L04:  ["Lange et al. 2004", "Lange T, Roth V, Braun ML, Buhmann JM (2004). Stability-based validation of clustering solutions. Neural Computation 16(6): 1299-1323."],
  V17:  ["Varoquaux et al. 2017", "Varoquaux G, Raamana PR, Engemann DA, Hoyos-Idrobo A, Schwartz Y, Thirion B (2017). Assessing and tuning brain decoders: cross-validation, caveats, and guidelines. NeuroImage 145: 166-179."],
  K55:  ["Kuhn 1955", "Kuhn HW (1955). The Hungarian method for the assignment problem. Naval Research Logistics Quarterly 2: 83-97."],
  D10:  ["Ding et al. 2010", "Ding C, Li T, Jordan MI (2010). Convex and semi-nonnegative matrix factorizations. IEEE Transactions on Pattern Analysis and Machine Intelligence 32(1): 45-55."],
  G12:  ["Gretton et al. 2012", "Gretton A, Borgwardt KM, Rasch MJ, Schölkopf B, Smola A (2012). A kernel two-sample test. Journal of Machine Learning Research 13: 723-773."],
  M03:  ["Monti et al. 2003", "Monti S, Tamayo P, Mesirov J, Golub T (2003). Consensus clustering: a resampling-based method for class discovery and visualization of gene expression microarray data. Machine Learning 52: 91-118."],
  S14:  ["Şenbabaoğlu et al. 2014", "Şenbabaoğlu Y, Michailidis G, Li JZ (2014). Critical limitations of consensus clustering in class discovery. Scientific Reports 4: 6207."],
  R87:  ["Rousseeuw 1987", "Rousseeuw PJ (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics 20: 53-65."],
};
const hoCite = (...ks) => ` <cite class="hocite" title="${u2esc(ks.map(k => HO_REFS[k][1]).join("   "))}">(${ks.map(k => HO_REFS[k][0]).join("; ")})</cite>`;
const hoPct = v => (v === null || v === undefined || !isFinite(v)) ? "–" : Math.round(100 * v) + " %";
const hoF2 = v => (v === null || v === undefined || !isFinite(v)) ? "–" : Number(v).toFixed(2);

async function hoIndex() {
  if (HO.index) return HO.index;
  try { HO.index = await (await fetch(BUNDLE + "heldout_index.json", { cache: "no-store" })).json(); }
  catch (e) { HO.index = { runs: {} }; }
  return HO.index;
}
async function hoLoad(runId) {
  if (HO.run === runId && HO.data) return HO.data;
  HO.data = null; HO.run = runId; HO.byIdx = null; HO.pos = null; HO.cell = null; HO.row = null;
  const ix = await hoIndex();
  const ent = ix.runs && ix.runs[runId];
  if (!ent) return null;
  try {
    const d = await (await fetch(BUNDLE + ent.file, { cache: "no-store" })).json();
    if (HO.run !== runId) return HO.data;         // the run moved on while this loaded
    HO.data = d;
    HO.byIdx = new Map(d.contacts.idx.map((ci, n) => [ci, n]));
    HO.pos = new Map(d.order.map((c, i) => [c, i]));
    return d;
  } catch (e) { console.warn("held-out: cannot read", ent.file, e); return null; }
}

// ── colours ──────────────────────────────────────────────────────────────────
// hit rate: light grey (never placed in its type) to near black (always); the type
// colours are the page's own, by figure position, so a destination reads like a chip
const hoGrey = v => { const g = Math.round(225 - 195 * Math.max(0, Math.min(1, v))); return [g, g, g]; };
const hoTypeRGB = c => u2Hue((HO.pos && HO.pos.has(c)) ? HO.pos.get(c) : 0, HO.data ? HO.data.k : 7);
const hoTypeCSS = c => u2CSS(hoTypeRGB(c));
const hoHit  = n => HO.src === "lopo" ? HO.data.contacts.lopo_hit[n]  : HO.data.contacts.halves_hit[n];
const hoGoes = n => HO.src === "lopo" ? HO.data.contacts.lopo_goes[n] : HO.data.contacts.halves_goes[n];
const hoConf = () => HO.src === "lopo" ? HO.data.lopo : HO.data.halves;
const hoT = t => { const T = HO.data.types.find(x => x.cluster === t); return T || {}; };
const hoName = t => `c${t}` + (hoT(t).name ? " " + hoT(t).name : "");
function hoVisible(n, ci) {
  if (HO.row !== null && HO.data.contacts.type[n] !== HO.row) return false;
  if (HO.pat && CONTACTS.patient[ci] !== HO.pat) return false;
  return true;
}
function hoInCell(n) {
  if (!HO.cell) return true;
  const t = HO.data.contacts.type[n], h = hoHit(n);
  if (t !== HO.cell[0] || h === null) return false;
  if (HO.cell[0] === HO.cell[1]) return h >= 0.5;
  return hoGoes(n) === HO.cell[1] && h < 1;
}

// ── the electrodes: every contact of the run, coloured by the held-out placement ──
function hoElectrodes() {
  if (!HO.data || !CONTACTS) return u2SingleElectrodes();
  u2DropElec();
  const C = HO.data.contacts, pts = [], tris = [], cols = [];
  let vi = 0;
  for (let n = 0; n < C.idx.length; n++) {
    const ci = C.idx[n];
    if (HEMI_ONLY && CONTACTS.hemi[ci] !== HEMI_ONLY) continue;
    const t = C.type[n], h = hoHit(n);
    let colr, r = 1.73, al = 255;
    if (HO.colour === "hit") { colr = h === null ? [200, 200, 205] : hoGrey(h); r = 1.4 + 0.9 * (h === null ? 0.5 : 1 - h); }
    else if (HO.colour === "miss") {
      if (h !== null && h >= 0.999) { colr = [205, 208, 214]; r = 1.25; }
      else { colr = hoTypeRGB(hoGoes(n)); r = 2.3; }
    } else if (HO.colour === "cons") {
      const v = (C.cons_own && C.cons_other && C.cons_own[n] !== null) ? (C.cons_own[n] - C.cons_other[n]) : null;
      colr = v === null ? [200, 200, 205] : hoGrey(v); r = 1.4 + 0.9 * (v === null ? 0.5 : 1 - Math.max(0, Math.min(1, v)));
    } else if (HO.colour === "type") colr = hoTypeRGB(t);
    else colr = patientRGB(CONTACTS.patient[ci]);
    const vis = hoVisible(n, ci), lit = vis && hoInCell(n);
    if (!vis) { al = 26; r = 1.0; }
    else if (HO.cell && !lit) { colr = [200, 200, 205]; al = 70; r = 0.9; }   // the rest steps back in grey
    else if (HO.cell) { r = Math.max(r, 2.6); }
    const [x, y, z] = CONTACTS.xyz[ci];
    for (const o of _OCT) pts.push(x + o[0] * r, y + o[1] * r, z + o[2] * r);
    for (const f of _OCTF) tris.push(vi + f[0], vi + f[1], vi + f[2]);
    for (let j = 0; j < _OCT.length; j++) cols.push(colr[0], colr[1], colr[2], al);
    vi += _OCT.length;
  }
  if (vi) {
    try { elecMesh = new NVMesh(new Float32Array(pts), new Uint32Array(tris), "electrodes",
                                new Uint8Array(cols), 1.0, true, nv.gl); nv.addMesh(elecMesh); }
    catch (e) { console.error("held-out overlay failed:", e); }
  }
  nv.drawScene();
}

// ── entering, leaving, following the run ─────────────────────────────────────
async function hoEnter() {
  let p = $("u2ho");
  if (!p) { p = document.createElement("div"); p.id = "u2ho"; document.body.appendChild(p); }
  p.innerHTML = `<div class="hoh">loading the held-out placement …</div>`;
  const d = await hoLoad(RUN0.id);
  if (UI2.mode !== "heldout") return;
  if (d && Number(KSEL) !== Number(d.k)) {
    // measured at the paper's K of this feature set: the brain goes there too
    try { await applyK(d.k); refreshMapList(); autoScale(); render(); } catch (e) { console.warn(e); }
  }
  hoPanel(); updateElectrodes(); u2Note();   // the mode note was written before the data arrived
}
function hoLeave() { const p = $("u2ho"); if (p) p.remove(); HO.cell = null; HO.row = null; HO.pat = ""; }
async function hoRefresh() {
  if (!RUN0 || UI2.mode !== "heldout") return;
  if (HO.run !== RUN0.id) await hoLoad(RUN0.id);
  if (UI2.mode !== "heldout") return;
  hoPanel(); updateElectrodes(); u2Note();
}
function hoNote() {
  return HO.data
    ? "Every electrode of the run, coloured by where a model that never saw its patient put it. "
      + "The panel on the right tells the story; click a matrix cell, a type or a patient to light up its electrodes."
    : "No held-out tables for this run yet: run 00_paper2_figure6_mmd.py on it, then make_heldout_bundle.py.";
}
function hoRow(t) { HO.row = HO.row === t ? null : t; HO.cell = null; hoPanel(); updateElectrodes(); u2Chips(); }
function hoCell(i, j, src) { HO.src = src; HO.cell = (HO.cell && HO.cell[0] === i && HO.cell[1] === j) ? null : [i, j]; HO.row = null; hoPanel(); updateElectrodes(); }
function hoPatient(p) { HO.pat = HO.pat === p ? "" : p; hoPanel(); updateElectrodes(); }

// ── the numbers the sentences are made of (all from heldout.json + contacts.json) ──
function hoChance() {
  const C = HO.data.contacts, byP = new Map();
  for (let n = 0; n < C.idx.length; n++) {
    const p = CONTACTS.patient[C.idx[n]];
    const m = byP.get(p) || new Map();
    m.set(C.type[n], (m.get(C.type[n]) || 0) + 1); byP.set(p, m);
  }
  let s = 0; for (const m of byP.values()) s += Math.max(...m.values());
  return s / C.idx.length;
}
function hoPatients() {
  const C = HO.data.contacts, byP = new Map();
  for (let n = 0; n < C.idx.length; n++) {
    const p = CONTACTS.patient[C.idx[n]];
    const r = byP.get(p) || { p, n: 0, lo: [], ha: [], missH: 0 };
    r.n++;
    if (C.lopo_hit[n] !== null) r.lo.push(C.lopo_hit[n]);
    if (C.halves_hit[n] !== null) { r.ha.push(C.halves_hit[n]); r.missH += 1 - C.halves_hit[n]; }
    byP.set(p, r);
  }
  const rows = [...byP.values()];
  const N = C.idx.length, totMiss = rows.reduce((a, r) => a + r.missH, 0) || 1;
  for (const r of rows) {
    r.hitL = r.lo.length ? r.lo.reduce((a, b) => a + b, 0) / r.lo.length : null;
    r.hitH = r.ha.length ? r.ha.reduce((a, b) => a + b, 0) / r.ha.length : null;
    r.excess = (r.missH / totMiss) / (r.n / N);
  }
  rows.sort((a, b) => ((a.hitH === null ? 9 : a.hitH) - (b.hitH === null ? 9 : b.hitH)));
  return rows;
}
function hoSpearman(a, b) {
  const rk = v => { const o = v.map((x, i) => [x, i]).sort((p, q) => p[0] - q[0]); const r = new Array(v.length); o.forEach((p, i) => r[p[1]] = i); return r; };
  const ra = rk(a), rb = rk(b), n = a.length, ma = (n - 1) / 2, mb = (n - 1) / 2;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { num += (ra[i] - ma) * (rb[i] - mb); da += (ra[i] - ma) ** 2; db += (rb[i] - mb) ** 2; }
  return da && db ? num / Math.sqrt(da * db) : NaN;
}

// ── the panel: the story, every statement with its reference ───────────────
function hoPanel() {
  const p = $("u2ho");
  if (!p) return;
  const d = HO.data;
  const cur = u2Split(RUN0.id);
  const runName = `${u2esc(U2_MLABEL[cur.method] || cur.method)} · ${u2esc(REP_LABEL[cur.fset] || cur.fset)}`;
  if (!d) {
    p.innerHTML = `<div class="hoh">Held-out placement</div><div class="hoq">${runName}</div>
      <p class="howarn">No held-out tables for this run yet.</p>
      <p>They come from <code>00_paper2_figure6_mmd.py</code> (its leave-one-patient-out and patient-halves
      confusions, 2026-10-30) through <code>make_heldout_bundle.py</code>. The 15 bands × convex NMF run has them.</p>`;
    return;
  }
  const K = d.k, order = d.order, T = Object.fromEntries(d.types.map(t => [t.cluster, t]));
  const kWarn = Number(KSEL) !== Number(K)
    ? `<p class="howarn">Measured at K = ${K}, the paper's cut for this feature set; the brain is re-cut at K = ${KSEL}. The types below are the K = ${K} partition.</p>` : "";
  const chance = hoChance();
  const recL = order.map(t => T[t].lopo_recall), recH = order.map(t => T[t].halves_recall);
  const rho = hoSpearman(recL, recH);
  const holds = order.filter(t => T[t].lopo_recall >= 0.9 && T[t].halves_recall >= 0.7);
  const leaks = order.filter(t => T[t].lopo_recall < 0.85 || T[t].halves_recall < 0.5);
  const mid = order.filter(t => !holds.includes(t) && !leaks.includes(t));
  const pats = hoPatients();
  const worst = pats.slice().sort((a, b) => b.excess - a.excess).slice(0, 3);
  const keep80 = pats.filter(r => r.hitH !== null && r.hitH >= 0.8).length;
  const nSeeds = d.params.n_lopo_seeds || "several";
  const srcName = HO.src === "lopo" ? "leave one patient out" : "patient halves";

  // 1 - one number
  let h = `<div class="hoh">Do the types survive a patient the model never saw?</div>
    <div class="hoq">${runName} · K = ${K} · ${d.n} electrodes, ${d.n_patients} patients</div>${kWarn}
    <h3>1 · The answer in one number</h3>
    <div class="hobig">
      <div><b>${hoPct(d.lopo.overall)}</b><span>leave one patient out: refit on the other ${d.n_patients - 1}, place the held-out patient</span></div>
      <div><b>${hoPct(d.halves.overall)}</b><span>patient halves: refit on half, place the other half (harsher)</span></div>
      <div><b style="color:var(--muted)">≈ ${hoPct(chance)}</b><span>chance: every electrode given its patient's commonest type</span></div>
    </div>
    <p>${hoPct(d.lopo.overall)} of held-out electrodes land in their published type when a model fitted without their patient
    places them; that is the prediction strength of the partition, blocked by patient.${hoCite("TW05")}
    Refitting on half the patients keeps ${hoPct(d.halves.overall)}, because the model itself is then less sure, which is the
    stability reading of the same test.${hoCite("L04")}</p>`;

  // 2 - per type
  h += `<h3>2 · Per type <small>filled = halves, outline and tick = leave one out; click to follow a type</small></h3>`;
  for (const t of order) {
    const x = T[t], c = hoTypeCSS(t);
    h += `<div class="hotype${HO.row === t ? " on" : ""}" data-t="${t}" title="${u2esc(hoName(t))}: leave-one-out recall ${hoF2(x.lopo_recall)} (IQR over folds ${hoF2(x.lopo_q25)}–${hoF2(x.lopo_q75)}), halves ${hoF2(x.halves_recall)} (${hoF2(x.halves_q25)}–${hoF2(x.halves_q75)}); n ${x.n}, ${x.n_patients} patients">
      <span class="nm" style="color:${c}"><span class="hosw" style="background:${c}"></span>${u2esc(hoName(t))}</span>
      <span class="bars"><i style="width:${100 * x.halves_recall}%;background:${c}"></i><b style="width:${100 * x.lopo_recall}%;border-color:${c}"></b></span>
      <span class="nums">${hoPct(x.lopo_recall)} · ${hoPct(x.halves_recall)}</span></div>`;
  }
  h += `<p>The ranking of the types is the same under both tests (Spearman ρ ${hoF2(rho)}); the spread is not:
    ${hoPct(Math.min(...recL))} to ${hoPct(Math.max(...recL))} with one patient out, ${hoPct(Math.min(...recH))} to
    ${hoPct(Math.max(...recH))} with half the patients out.${hoCite("TW05", "L04")}`
    + (holds.length ? ` Hold in both: ${holds.map(hoName).map(u2esc).join(", ")}.` : "")
    + (leaks.length ? ` Leak: ${leaks.map(t => `${u2esc(hoName(t))} (${hoPct(T[t].lopo_recall)} / ${hoPct(T[t].halves_recall)})`).join(", ")}.` : "")
    + ` The weaker the model, the more the fragile types dissolve into their neighbours.${hoCite("L04")}</p>`;

  // 3 - where the misses go
  const cm = (M, src, title, sub) => {
    const tot = M.map(r => r.reduce((a, b) => a + b, 0) || 1);
    let t = `<div class="hocmt">${title} <span>${sub}</span></div><table class="hocm"><tr><th></th>`
      + order.map(j => `<th style="color:${hoTypeCSS(j)}">c${j}</th>`).join("") + `</tr>`;
    for (const i of order) {
      t += `<tr class="${HO.row === i ? "rowsel" : ""}"><th data-row="${i}" style="color:${hoTypeCSS(i)};text-align:right;padding-right:4px">c${i}</th>`;
      for (const j of order) {
        const v = M[i][j] / tot[i], g = Math.round(235 - 235 * v);
        const sel = HO.cell && HO.cell[0] === i && HO.cell[1] === j && HO.src === src;
        t += `<td data-i="${i}" data-j="${j}" data-src="${src}" class="${sel ? "sel" : ""}" style="background:rgb(${g},${g},${g});color:${v > 0.55 ? "#fff" : "#1b232c"};font-weight:${i === j ? 700 : 400}" title="published ${u2esc(hoName(i))}: ${Math.round(100 * v)} % of its held-out electrodes placed in c${j} (${M[i][j]} placements)">${Math.round(100 * v)}</td>`;
      }
      t += `</tr>`;
    }
    return t + `</table>`;
  };
  h += `<h3>3 · Where the misses go <small>rows: the published type · columns: where its held-out electrodes were placed · % of the row</small></h3>`
    + cm(d.lopo.matrix, "lopo", "A · leave one patient out", `${nSeeds} refit seed(s) × ${d.n_patients} folds · overall ${hoPct(d.lopo.overall)}`)
    + cm(d.halves.matrix, "halves", "B · patient halves", `${d.params.n_splits} splits · overall ${hoPct(d.halves.overall)}`);
  const leakyH = order.filter(t => T[t].halves_recall < 0.75);
  h += `<p>` + (leakyH.length
    ? leakyH.map(t => { const x = T[t]; const row = d.halves.matrix[t], tot = row.reduce((a, b) => a + b, 0) || 1;
        const dest = order.filter(j => j !== t).map(j => [j, row[j] / tot]).sort((a, b) => b[1] - a[1]).filter(z => z[1] >= 0.05).slice(0, 2);
        return `${u2esc(hoName(t))} goes to ${dest.map(z => `c${z[0]} (${hoPct(z[1])})`).join(" and ")}.`; }).join(" ")
    : "No type loses more than a quarter of its electrodes under the halves test.")
    + ` A row is read as a confusion of the prediction-strength test: each held-out electrode is placed by the refit and counted against its published type.${hoCite("TW05")}
    The refit's clusters are aligned to the published ones on the kept electrodes first, one to one, by the Hungarian assignment.${hoCite("K55")}</p>`;

  // 4 - on the brain
  const seg = (id, opts, cur) => `<div class="hoseg" id="${id}">` + opts.map(([v, lab, tip]) =>
    `<button type="button" data-v="${v}" class="${cur === v ? "on" : ""}" title="${u2esc(tip || "")}">${lab}</button>`).join("") + `</div>`;
  h += `<h3>4 · On the brain <small>every electrode at its fsaverage position</small></h3>
    <div class="holeg">colour by</div>` + seg("hocolour", [
      ["miss", "where misses go", "a hit is a small grey dot; a miss is painted in the colour of the type it was placed in"],
      ["hit", "hit rate", "light grey never placed in its type, black always"],
      ["cons", "consensus margin", "own-type consensus minus best-other, from the patient-resampling sweep: black = always with its type"],
      ["type", "type", "the published type"], ["patient", "patient", "the page's patient hues"]], HO.colour)
    + `<div class="holeg">source</div>` + seg("hosrc", [["lopo", "leave one patient out", ""], ["halves", "patient halves", ""]], HO.src)
    + `<div class="holeg">patient <select id="hopat"><option value="">all</option>${pats.slice().sort((a, b) => a.p < b.p ? -1 : 1).map(r => `<option value="${u2esc(r.p)}"${HO.pat === r.p ? " selected" : ""}>${u2esc(r.p)}</option>`).join("")}</select>`
    + (HO.cell ? ` <span>· cell c${HO.cell[0]} → c${HO.cell[1]} lit</span>` : "") + (HO.row !== null ? ` <span>· ${u2esc(hoName(HO.row))} only</span>` : "") + `</div>`
    + (HO.colour === "hit" || HO.colour === "cons" ? `<div class="holeg">0 <span class="ramp"></span> 1</div>` : "")
    + `<p>In <b>where misses go</b> a confusion cell becomes a set of coloured points: if they sit in one territory the two types
    overlap there, if they sit in one patient it is that patient.${hoCite("TW05")} The <b>hit rate</b> is the share of an electrode's
    held-out placements that landed in its own type (${srcName}); the <b>consensus margin</b> is how much more often it stays with
    its type than with any other when 20 % of the patients are dropped.${hoCite("M03", "S14")}</p>`;

  // 5 - is it patients
  const show = HO.allPat ? pats : pats.slice(0, 8);
  h += `<h3>5 · Is it patients? <small>mean hit rate per patient, worst first · bar = halves, tick = leave one out</small></h3>`;
  for (const r of show) {
    h += `<div class="hopat${HO.pat === r.p ? " on" : ""}" data-p="${u2esc(r.p)}" title="${u2esc(r.p)}: ${r.n} electrodes · leave-one-out ${hoF2(r.hitL)} · halves ${hoF2(r.hitH)} · ${r.excess.toFixed(1)}× its share of the halves misses">
      <span>${u2esc(r.p)}</span>
      <span class="bars"><i style="width:${100 * (r.hitH || 0)}%;background:${u2CSS(patientRGB(r.p))}"></i>${r.hitL !== null ? `<b style="left:${100 * r.hitL}%"></b>` : ""}</span>
      <span class="nums">n ${r.n} · ${r.excess.toFixed(1)}× the misses</span></div>`;
  }
  if (pats.length > 8) h += `<div class="homore" id="homore">${HO.allPat ? "fewer" : `all ${pats.length} patients`}</div>`;
  h += `<p>Misses are not spread evenly: ${worst.map(r => `${u2esc(r.p)} (${r.excess.toFixed(1)}× its share of electrodes)`).join(", ")}
    carry more than their share of the halves misses; ${keep80} of ${pats.length} patients keep at least 80 %. That is why the
    split is by patient and not by electrode: contacts of one patient share a reference and a region and are not independent
    samples.${hoCite("V17")}</p>`;

  // 6 - what it means
  const la = d.label_agreement || {};
  h += `<h3>6 · What it means, and what it does not</h3>
    <p>A miss is an electrode whose response sits between two types, placed by a model that never saw its patient; it is not
    an error of the electrode.${hoCite("TW05")} The halves test refits the model on half a cohort and so mixes refit instability
    with placement; it is read beside the leave-one-out, not instead of it.${hoCite("L04")} The types are the paper's partition
    at K = ${K}, the sweep fit the figures use`
    + (la.published !== null && la.published !== undefined && la.published < 0.999
       ? `; it agrees with this page's published labels on ${hoPct(la.published)} of the electrodes, so a few chips count differently` : "")
    + `.${hoCite("D10")}</p>`;

  // 7 - the distances, folded
  const mm = d.mmd || {}, pr = (mm.pairs || []).slice().sort((a, b) => a.ratio - b.ratio);
  const consRank = order.slice().sort((a, b) => (T[b].consensus || 0) - (T[a].consensus || 0));
  h += `<details><summary>7 · The distances behind it: MMD², consensus, silhouette</summary>`
    + (pr.length ? `<p>MMD² between every pair of types on held-out patients runs from ${hoF2(pr[0].mmd2)} (c${pr[0].i}–c${pr[0].j})
      to ${hoF2(pr[pr.length - 1].mmd2)} (c${pr[pr.length - 1].i}–c${pr[pr.length - 1].j}); every pair differs on held-out patients
      in at least ${hoPct(Math.min(...pr.map(x => x.share_p)))} of the splits, and ${pr.filter(x => x.ratio < 1).length} of ${pr.length}
      pairs sit closer than two sectors of a featureless Gaussian cloud (${hoF2(mm.cloud)}).${hoCite("G12")}</p>` : "")
    + `<p>Consensus under patient resampling, the mean of M over the pairs inside a type: ${consRank.map(t => `c${t} ${hoF2(T[t].consensus)}`).join(", ")}.${hoCite("M03", "S14")}</p>`
    + `<p>Silhouette z against the Gaussian cloud per type: ${order.slice().sort((a, b) => (T[b].sil_z || 0) - (T[a].sil_z || 0)).map(t => `c${t} ${T[t].sil_z === null ? "–" : (T[t].sil_z >= 0 ? "+" : "") + Number(T[t].sil_z).toFixed(1)}`).join(", ")}.${hoCite("R87")}</p>
    </details>`;

  // references
  h += `<details><summary>References</summary><ol class="horefs">` + Object.values(HO_REFS).map(r => `<li>${u2esc(r[1])}</li>`).join("") + `</ol></details>
    <div class="holeg">heldout.json built ${u2esc(d.written)} · ${d.params.n_perm} shuffles, ${d.params.n_splits} halves, ${d.params.n_cloud} cloud draws</div>`;
  p.innerHTML = h;

  // handlers
  p.querySelectorAll(".hotype").forEach(e => e.onclick = () => hoRow(Number(e.dataset.t)));
  p.querySelectorAll("table.hocm th[data-row]").forEach(e => e.onclick = () => hoRow(Number(e.dataset.row)));
  p.querySelectorAll("table.hocm td[data-i]").forEach(e => e.onclick = () => hoCell(Number(e.dataset.i), Number(e.dataset.j), e.dataset.src));
  p.querySelectorAll("#hocolour button").forEach(b => b.onclick = () => { HO.colour = b.dataset.v; hoPanel(); updateElectrodes(); });
  p.querySelectorAll("#hosrc button").forEach(b => b.onclick = () => { HO.src = b.dataset.v; HO.cell = null; hoPanel(); updateElectrodes(); });
  const ps = p.querySelector("#hopat"); if (ps) ps.onchange = () => { HO.pat = ps.value; hoPanel(); updateElectrodes(); };
  p.querySelectorAll(".hopat").forEach(e => e.onclick = () => hoPatient(e.dataset.p));
  const more = p.querySelector("#homore"); if (more) more.onclick = () => { HO.allPat = !HO.allPat; hoPanel(); };
}

// ── init, after boot has a run on screen ─────────────────────────────────────
function u2SyncColour() {
  const mode = state.elecColour;
  $("u2colour").querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.c === mode));
  // THE LEGEND under the note (2026-12-02): by patient, the run's patients with their hue; by DK
  // region, the Desikan-Killiany regions among the run's contacts (contacts.json dk, the rule of
  // member_measures/region_figures.py) in FreeSurfer's colours, grey = subcortical / unsegmented. Both
  // counted over the run's contacts, most first. The switch applies in every view.
  const leg = $("u2dklegend");
  leg.innerHTML = "";
  const ids = (CONTACTS && RUN && CONTACTS.cohorts[RUN.cohort_id]) || [], lab = labelsForK();
  const mine = ids.filter(i => { const L = lab && lab[i]; return Array.isArray(L) && L.length; });
  const count = f => {
    const m = new Map();
    for (const i of mine) { const k = f(i); if (k != null) m.set(k, (m.get(k) || 0) + 1); }
    return [...m.entries()].sort((a, b) => b[1] - a[1]);
  };
  const chips = (per, colourOf) => per.map(([k, c]) => {
    const rgb = colourOf(k);
    return `<span><i style="background:rgb(${rgb[0]},${rgb[1]},${rgb[2]})"></i>${u2esc(k)} <b>${c}</b></span>`;
  }).join("");
  if (mode === "patient") {
    const per = count(i => CONTACTS.patient[i]);
    $("u2colnote").textContent = `${per.length} patients \u00b7 hue is stable across runs and K, and arbitrary`;
    leg.innerHTML = chips(per, patientRGB);
  } else if (mode === "dk") {
    const has = !!(CONTACTS && CONTACTS.dk && CONTACTS.dk_colours);
    const per = has ? count(i => CONTACTS.dk[i] >= 0 ? CONTACTS.dk_regions[CONTACTS.dk[i]] : null) : [];
    const nDk = per.reduce((t, e) => t + e[1], 0);
    $("u2colnote").textContent = has
      ? `Desikan-Killiany region of the contact (the largest-weight cortical label of its electrodes table, or the `
        + `parcel whose white matter it sits in), FreeSurfer's colours \u00b7 ${nDk} of ${mine.length} contacts of `
        + `the run have one; grey = subcortical or unsegmented`
      : "no Desikan-Killiany regions in this bundle (make_coverage_bundle.py --dk-only)";
    leg.innerHTML = chips(per, r => CONTACTS.dk_colours[r] || [154, 160, 170]);
  } else {
    // the three classes of the lead over the rest, counted over the run's drawn contacts
    const load = loadingsForK(), K = Number(KSEL) || (RUN && Number(RUN.k)) || 7;
    let near = 0, shared = 0, clear = 0;
    if (load) for (const i of mine) {
      const lv = load[i];
      if (lv == null || lv < state.minLoad) continue;
      const lead = lv >= 1 ? 1e9 : lv * (K - 1) / (1 - lv);
      if (lead < 2) near++; else if (lead < 6) shared++; else clear++;
    }
    $("u2colnote").textContent = "the cluster palette, matching the figures" + (load
      ? ` \u00b7 by the top loading's lead over the other components (the same rule at every K): `
        + `near chance (lead < 2, grey) ${near} \u00b7 shared (2 to 6, pale and see-through) ${shared} \u00b7 clear (\u2265 6, full) ${clear}`
      : " \u00b7 a hard partition: every contact is a full member");
  }
}

// ON A PHONE (the CSS's 640-px sheet) the controls fold to a pill: at the start, so
// the brain comes first, and when a view is chosen, since the sheet would cover the
// grid or the overlay just asked for. Chips, K and run buttons leave it open.
const U2_NARROW = window.matchMedia("(max-width: 640px)");
const u2Phone = () => U2_NARROW.matches;
function u2Fold(open) {
  const c = $("controls");
  if (c.classList.contains("collapsed") === !open) return;
  c.classList.toggle("collapsed", !open); $("ctlChevron").textContent = open ? "\u25be" : "\u25b8";
}
// THE LOADING ROW, before render()'s glass early return. render() sets the caption and
// the slider's enabled state after painting the vertices, and in glass mode it returns
// before painting - so with glass from the first frame the row was never set, and on a
// run switch in glass mode it had always been stale.
function syncLoadRow() {
  const hasLoad = !!loadingsForK();
  $("loadRow").style.opacity = hasLoad ? "1" : ".35";
  $("minLoad").disabled = !hasLoad;
  $("loadNote").textContent = hasLoad
    ? `graded: a contact belongs to every cluster its loading reaches - this minimum, at least chance 1/K - `
      + `so one contact can sit in several - a pie of their colours; colour by the loading's lead, size by typicality`
    : "graded loading — convex-NMF runs only; this run is a hard partition";
}

// crossing the line either way (a rotated phone, a resized window) takes the fold along;
// watched from both events, since an emulated viewport fires only the resize
let u2WasNarrow = U2_NARROW.matches;
const u2Cross = () => { if (U2_NARROW.matches !== u2WasNarrow) { u2WasNarrow = U2_NARROW.matches; u2Fold(!u2WasNarrow); } };
U2_NARROW.addEventListener("change", u2Cross);
window.addEventListener("resize", u2Cross);

async function ui2Init() {
  u2Build();
  // glass is the only surface here, and boot() loaded it as such (see the boot patch in
  // make_cluster_visualizer.py): no pial-then-glass reload, nothing to click
  UI2.on = true;
  const d0 = u2Defs()[u2Pos()];
  if (d0) UI2.sel = new Set([d0.cluster]);
  $("u2mode").querySelectorAll("button").forEach(b => {
    b.onclick = () => { if (UI2.busy) return; if (u2Phone()) u2Fold(); u2SetMode(b.dataset.m); };
  });
  $("u2gridby").querySelectorAll("button").forEach(b => {
    b.onclick = () => { if (UI2.busy) return; UI2.gridBy = b.dataset.g; u2Sync(); u2Grid(); };
  });
  // Colour only: every filter that decides WHICH contacts are drawn is left alone, so
  // flipping this re-encodes the same picture instead of changing it. A cluster that is
  // one patient's electrode strip is a solid block of one hue under "by patient" and
  // invisible under "by cluster", which is the question this cohort keeps raising.
  $("u2colour").querySelectorAll("button").forEach(b => {
    b.onclick = () => {
      if (UI2.busy || state.elecColour === b.dataset.c) return;
      state.elecColour = b.dataset.c;
      // colouring contacts you cannot see is not a setting anyone means to choose
      if (!state.showElec) { state.showElec = true; const c = $("showElec"); if (c) c.checked = true; }
      u2SyncColour();
      updateElectrodes();
      u2GridSoon();                        // an open grid or three-views panel takes the new colours
    };
  });
  u2SyncColour();
  // the report is built one cluster at a time, never from a grid or an overlay
  $("pdfBtn").onclick = async () => {
    u2SetMode("single");
    UI2.report = true;                 // the report walks the clusters through state.map: the page's own draw
    try { await exportReport(); } finally { UI2.report = false; }
    u2Sync(); updateElectrodes();
  };
  $("u2typMax").oninput = e => {
    UI2.typMax = Number(e.target.value) / 100;
    $("u2typVal").textContent = `${e.target.value}%`;
    u2TallyCache.clear(); updateElectrodes(); u2Chips(); u2SyncColour(); u2TypNote();
  };
  $("u2enc").querySelectorAll("button").forEach(b => b.onclick = () => {
    const key = b.dataset.e === "size" ? "sizeOn" : "loadOn";
    UI2[key] = !UI2[key]; b.classList.toggle("on", UI2[key]);
    updateElectrodes();
  });
  window.addEventListener("keydown", u2Keys);
  if (u2Phone()) { u2Fold(); void $("controls").offsetHeight; }   // committed before the reveal
  u2Sync();
  updateElectrodes();      // the landing draw is this layer's (boot drew the page's own: no pies, no bins)
  u2LoadShare().then(() => { if (UI2.on) u2Runs(); });   // the grey K in the run cells, once the file lands
  drawCentroid();          // sizes the canvas for the view and draws the ring if needed
  document.body.classList.add("u2ready");   // the panel, the run box and the hint appear
  // the tour, on a first visit, once the brain is up; the ? in the hint replays it
  const tb = $("u2tourBtn"); if (tb) tb.onclick = () => u2TourStart();
  let seen = false;
  try { seen = localStorage.getItem("u2tour") === "seen"; } catch (e) {}
  if (!seen) setTimeout(() => { if (!UI2.busy && !TOUR.on) u2TourStart(); }, 1500);
}
'''


# ---------------------------------------------------------------------------
# the html
# ---------------------------------------------------------------------------
_REPORT_EXTRAS_JS = r'''
// ── report extras: cohort make-up and native anatomy ─────────────────────────
// Added 2026-09-28. contacts.json carries, from make_coverage_bundle.add_report_fields:
//   regions       a vocabulary of native anatomy labels
//   region[i]     index into it per contact, -1 where the BIDS tissueLabel gave none
//   patient_meta  {patient: {centre, lang}} from patient_meta.csv
// Every one is optional: a bundle built before this simply draws no extra bar.

// A stable colour per label, so a region keeps its colour between clusters and between
// reports. Hue from a string hash; fixed s/l so nothing comes out muddy or invisible.
function hueOf(str) {
  let h = 0;
  for (let i = 0; i < str.length; i++) h = (h * 31 + str.charCodeAt(i)) % 360;
  return h;
}
function labelColour(s, i, n) {
  return `hsl(${hueOf(s)} 52% ${n && i === n - 1 ? 78 : 56}%)`;
}

// Fixed, so a centre or a language keeps its colour between the cohort bars at the top
// and every cluster's own bars below - the hash colour would have given the same label
// one colour in one place and another elsewhere, which is exactly what stops the two
// being read against each other. Matches FIG C.0 on the status page.
const CEN_PAL_JS = { Bern: "#5b6bbf", Geneva: "#c77f2a" };
const LANG_PAL_JS = { GER: "#7d5ba6", FRE: "#3f9e8c", ENG: "#b5651d", ITA: "#8aa62f" };

// The patients of the run on screen, once each.
function runPatients() {
  const lab = labelsForK(), out = new Set();
  for (const i of (CONTACTS.cohorts[RUN.cohort_id] || [])) {
    const L = lab && lab[i];
    if (Array.isArray(L) && L.length) out.add(CONTACTS.patient[i]);
  }
  return out;
}

// Patients grouped by one field of patient_meta, as stackbar items + a caption.
function patientsBy(field) {
  const meta = CONTACTS.patient_meta;
  if (!meta) return null;
  const cnt = new Map();
  for (const p of runPatients()) {
    const v = (meta[p] || {})[field] || "unknown";
    cnt.set(v, (cnt.get(v) || 0) + 1);
  }
  if (!cnt.size) return null;
  // biggest first, but "unknown" always last so it never leads the bar
  const keys = [...cnt.keys()].sort((a, b) =>
    (a === "unknown") - (b === "unknown") || cnt.get(b) - cnt.get(a) || a.localeCompare(b));
  const tot = [...cnt.values()].reduce((a, b) => a + b, 0);
  const pal = field === "centre" ? CEN_PAL_JS : (field === "lang" ? LANG_PAL_JS : null);
  const nm = field === "centre" ? CENTRE_NAME : null;
  return {
    tot,
    items: keys.map(k => ({
      label: (nm && nm[k]) || k, value: cnt.get(k),
      color: k === "unknown" ? "#c8ccd2" : ((pal && pal[k]) || labelColour(k))
    })),
    cap: keys.map(k => `${esc((nm && nm[k]) || k)} ${cnt.get(k)}`).join(" · ")
  };
}

// One labelled bar with its caption.
function metaBar(title, hint, d) {
  if (!d) return "";
  return `<div><div class="sbcap" style="margin:0 0 3px"><b>${esc(title)}</b> — ${esc(hint)}</div>
    <div class="sbtrack">${stackbar(d.items, d.tot, 15)}</div>
    <div class="sbcap">${d.cap}</div></div>`;
}

function cohortBarsHTML() {
  const c = patientsBy("centre"), l = patientsBy("lang");
  if (!c && !l) return "";
  return `<div class="two" style="margin-top:10px">
    ${metaBar("Recording centre", `${c ? c.tot : 0} patients`, c)}
    ${metaBar("Task language", "from the behavioural filename, or read off the stimuli", l)}
  </div>`;
}

// Native anatomy of one cluster: the top regions, the rest folded into "other".
// Counted over the contacts the run gave that cluster, which is fewer than the
// cluster's samples wherever a contact has no native label.
function regionItemsFor(cid, topN) {
  if (!CONTACTS.regions || !CONTACTS.region) return null;
  const lab = labelsForK(), cnt = new Map();
  let n = 0, unl = 0;
  for (const i of (CONTACTS.cohorts[RUN.cohort_id] || [])) {
    const L = lab && lab[i];
    if (!Array.isArray(L) || L.indexOf(cid) < 0) continue;
    n++;
    const ri = CONTACTS.region[i];
    if (ri == null || ri < 0) { unl++; continue; }
    const r = CONTACTS.regions[ri];
    cnt.set(r, (cnt.get(r) || 0) + 1);
  }
  if (!cnt.size) return null;
  const sorted = [...cnt.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const keep = sorted.slice(0, topN || 6);
  const rest = sorted.slice(topN || 6).reduce((a, e) => a + e[1], 0);
  const items = keep.map(([r, v]) => ({ label: r, value: v, color: labelColour(r) }));
  if (rest) items.push({ label: `other (${sorted.length - keep.length} regions)`, value: rest, color: "#aeb4bc" });
  const tot = n - unl;
  return {
    items, tot, unl,
    cap: keep.slice(0, 3).map(([r, v]) => `${esc(r)} ${(100 * v / tot).toFixed(0)}%`).join(" · ")
         + (unl ? ` · ${unl} unlabelled` : "")
  };
}

// A cluster's electrodes split by one patient_meta field. Counted over ELECTRODES, not
// patients, so it reads against the patient composition bar directly above it: the
// question is how much of THIS cluster came from one centre or one language, and a
// cluster carried by a single centre is the confound worth seeing.
function clusterSplitBy(cid, field) {
  const meta = CONTACTS.patient_meta;
  if (!meta) return null;
  const lab = labelsForK(), cnt = new Map();
  let n = 0;
  for (const i of (CONTACTS.cohorts[RUN.cohort_id] || [])) {
    const L = lab && lab[i];
    if (!Array.isArray(L) || L.indexOf(cid) < 0) continue;
    const v = (meta[CONTACTS.patient[i]] || {})[field] || "unknown";
    cnt.set(v, (cnt.get(v) || 0) + 1);
    n++;
  }
  if (!n) return null;
  const keys = [...cnt.keys()].sort((a, b) =>
    (a === "unknown") - (b === "unknown") || cnt.get(b) - cnt.get(a) || a.localeCompare(b));
  return { tot: n, keys, cnt };
}

// The recording centres by the names Lora uses for them.
const CENTRE_NAME = { Bern: "InselSpital", Geneva: "HUG" };

function miniSplit(cid, field, pal, rename) {
  const d = clusterSplitBy(cid, field);
  if (!d) return "";
  const items = d.keys.map(k => ({
    label: (rename && rename[k]) || k, value: d.cnt.get(k),
    color: k === "unknown" ? "#c8ccd2" : pal(k)
  }));
  const cap = items.map(it => `${esc(it.label)} ${(100 * it.value / d.tot).toFixed(0)}%`).join(" · ");
  return `<div style="flex:1 1 0;min-width:0">
      <div class="sbtrack">${stackbar(items, d.tot, 7)}</div>
      <div class="sbcap" style="opacity:.8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${cap}</div>
    </div>`;
}

// The native anatomy (top 3 plus the rest), under the cluster's patient composition and
// in the same cell. Centre and language used to sit here too, squeezed in beside it;
// they are a column of their own now (centreLangCell), because who recorded a cluster
// and in what language is read across clusters, and a reader cannot compare values that
// are buried at three different widths inside another column.
function regionTrack(cid) {
  const d = regionItemsFor(cid, 3);
  if (!d) return "";
  return `<div class="sbtrack" style="margin-top:3px">${stackbar(d.items, d.tot, 9)}</div>
     <div class="sbcap" style="opacity:.85">${d.cap}</div>`;
}

// The condensed centre / language column of a cluster card. Stacked, not side by side:
// the column is narrow, and two full-width bars read better than two half-width ones.
function centreLangCell(cid) {
  const cen = miniSplit(cid, "centre", k => CEN_PAL_JS[k] || "#9aa3ad", CENTRE_NAME);
  const lan = miniSplit(cid, "lang", k => LANG_PAL_JS[k] || "#9aa3ad", null);
  if (!cen && !lan) return "<div></div>";
  return `<div style="display:flex;flex-direction:column;gap:4px;min-width:0">${cen}${lan}</div>`;
}
'''


def build_html(order):
    s = SRC.read_text(encoding="utf-8")
    n_patch = 0

    def sub(old, new, what):
        nonlocal s, n_patch
        c = s.count(old)
        if c != 1:
            raise SystemExit(f"anchor for {what!r} matches {c} times, not once:\n{old[:120]}")
        s = s.replace(old, new)
        n_patch += 1

    ids = list(order["runs"].keys())
    js_ids = ",\n  ".join(f'"{i}"' for i in ids)

    # ---- names -------------------------------------------------------------------
    sub("<title>Clustering Visualizer — sampling &amp; cluster probability</title>",
        "<title>Cluster Visualizer — the paper's runs, in figure order</title>", "title")
    sub('<h2 id="ctlHead">Clustering Visualizer<span',
        '<h2 id="ctlHead">Cluster Visualizer<span', "heading")
    sub('        <select id="runSel"></select>',
        '        <select id="runSel"></select>\n'
        '        <div style="font-size:11px;color:#9aa3ad;margin:5px 0 0;line-height:1.4">'
        'Paper runs only, standard first &middot; clusters in <b>figure order</b> '
        '(#1 = leftmost block in FIG&nbsp;1; FIG&nbsp;2 row order for the other '
        'algorithms) &middot; opens at K&nbsp;=&nbsp;8</div>', "run note")
    sub("Generated from <code>clustering_visualizer.html</code>",
        "Generated from <code>cluster_visualizer.html</code>", "footer")

    # ---- the run list and the figure order -----------------------------------------
    sub('const CLUST  = REPO + "02_FBM_Clustering/outputs/clustering/";',
        'const CLUST  = REPO + "02_FBM_Clustering/outputs/clustering/";\n'
        '\n'
        '// cluster_visualizer.html: the paper\'s runs only, standard first, and every\n'
        '// cluster list passed through figureOrder() - see make_cluster_visualizer.py.\n'
        'const PAPER_K = ' + str(PAPER_K) + ';\n'
        'const PAPER_RUNS = [\n  ' + js_ids + '\n];\n'
        'let ORDER = { runs: {} };\n'
        'function figureOrder(runId, k, ids) {\n'
        '  const o = ORDER.runs[runId] && ORDER.runs[runId][String(k)];\n'
        '  if (!o || !ids || !ids.length) return ids;\n'
        '  const asStr = typeof ids[0] === "string";\n'
        '  const have = new Set(ids.map(Number));\n'
        '  const out = o.map(Number).filter(c => have.has(c));\n'
        '  for (const c of ids.map(Number)) if (!out.includes(c)) out.push(c);\n'
        '  return asStr ? out.map(String) : out;\n'
        '}', "figureOrder")
    sub('  M = await (await fetch(BUNDLE + "manifest.json", fresh)).json();',
        '  M = await (await fetch(BUNDLE + "manifest.json", fresh)).json();\n'
        '  try { ORDER = await (await fetch("cluster_visualizer_order.json", fresh)).json(); }\n'
        '  catch (e) { console.warn("figure order not loaded; natural order", e); }\n'
        '  {\n'
        '    const keep = PAPER_RUNS.map(id => M.runs.find(r => r.id === id)).filter(Boolean);\n'
        '    if (keep.length) M.runs = keep;\n'
        '    else console.warn("none of the paper runs is in the manifest; showing all");\n'
        '  }', "run filter")

    # ---- open at the paper's K -------------------------------------------------------
    # TYPICALITY (2026-12-03): fetched with the sweep, kept on SWEEP.typ = {rows, data}; the size of
    # every contact reads it through typForK() in u2Mesh
    sub('''    SWEEP = { ks: r.sweep.ks.map(Number), labels, stats, loadings };
''',
        '''    SWEEP = { ks: r.sweep.ks.map(Number), labels, stats, loadings, typ: null };
    if (r.sweep.typicality) {
      try {
        const buf = await (await fetch(base + r.sweep.typicality, { cache: "no-store" })).arrayBuffer();
        SWEEP.typ = { rows: r.sweep.typicality_rows || [], scale: r.sweep.typicality_scale || 200, data: new Uint8Array(buf) };
      } catch (e) { console.warn("typicality: not loaded", e); }
    }
    SWEEP.rows = null;                       // contact -> the run's row: the key to its full loadings (2026-12-03)
    if (r.sweep.rows) {
      try { SWEEP.rows = new Uint16Array(await (await fetch(base + r.sweep.rows, { cache: "no-store" })).arrayBuffer()); }
      catch (e) { console.warn("rows: not loaded", e); }
    }
''', "sweep: typicality")
    sub("  let wantK = Number(r.k);\n",
        "  let wantK = Number(r.k);\n"
        "  // the paper's cut, where the sweep has it\n"
        "  if (!keepK && r.sweep && r.sweep.ks.map(Number).includes(PAPER_K)) wantK = PAPER_K;\n",
        "default K")

    # ---- clusters in figure order, everywhere a cut is listed ------------------------
    # the anchor moved 2026-11-27 with the published cut's fallback to the sweep labels
    # (patch_visualizer_k7_mark.py): `RUN = RUN0;` now closes the `if (!CLU) {...}` block
    sub("    }\n    RUN = RUN0;\n  } else {\n",
        "    }\n"
        "    RUN = Object.assign({}, RUN0, { clusters: figureOrder(RUN0.id, KSEL, RUN0.clusters) });\n"
        "  } else {\n",
        "applyK published cut")
    sub("      k: KSEL, clusters: st.clusters,\n",
        "      k: KSEL, clusters: figureOrder(RUN0.id, KSEL, st.clusters),\n",
        "applyK re-cut")
    sub("          const ids = (SWEEP.stats[String(kk)] || {}).clusters || [];",
        "          const ids = figureOrder(RUN0.id, kk, (SWEEP.stats[String(kk)] || {}).clusters || []);",
        "chips 1")
    sub("        const st = SWEEP.stats[String(k)] || {};\n        const ids = st.clusters || [];",
        "        const st = SWEEP.stats[String(k)] || {};\n"
        "        const ids = figureOrder(RUN0.id, k, st.clusters || []);", "chips 2")
    sub("    const B = KP.byK[k], st = B.stats || {}, ids = st.clusters || [];",
        "    const B = KP.byK[k], st = B.stats || {}, ids = figureOrder(RUN0.id, k, st.clusters || []);",
        "chips 3")
    sub("      label: `Cluster ${k} — P(cluster ${k} | electrode here)  ·  n=${size}`,",
        "      label: `#${i + 1} · Cluster ${k} — P(cluster ${k} | electrode here)  ·  n=${size}`,",
        "cluster label")

    # ---- no readout box ---------------------------------------------------------------
    # The bottom-left panel that explained the selected map. Hidden, not removed: the
    # render path writes its title, definition and note into it on every redraw, and a
    # missing element would throw there.
    sub("  #readout { bottom:16px; left:14px; width:352px; font-size:11.5px; line-height:1.45; }",
        "  #readout { bottom:16px; left:14px; width:352px; font-size:11.5px; line-height:1.45;\n"
        "             display:none !important; }   /* cluster_visualizer: no readout box */",
        "hide readout")

    # ---- the live centroid panel, where the readout was --------------------------------
    # Ingredients from make_centroid_bundle.py; the arithmetic happens here. Weighted
    # mean and weighted SD over every electrode whose loading on the selected cluster is
    # at or above the minimum-loading slider (graded runs), or the plain member mean
    # (hard runs, and the "paper definition" toggle, which is FIG 1's centroid).
    sub('  <div class="panel" id="readout">\n'
        '    <h3 id="roTitle">—</h3>\n'
        '    <div class="def" id="roDef">—</div>\n'
        '    <div class="note" id="roNote">—</div>\n'
        '  </div>',
        '  <div class="panel" id="readout">\n'
        '    <h3 id="roTitle">—</h3>\n'
        '    <div class="def" id="roDef">—</div>\n'
        '    <div class="note" id="roNote">—</div>\n'
        '  </div>\n'
        '  <div class="panel hidden" id="centroidPanel">\n'
        '    <div id="cpTitle">centroid</div>\n'
        '    <canvas id="cpCanvas" width="380" height="170"></canvas>\n'
        '    <div id="cpNote">—</div>\n'
        '    <label id="cpRepRow">shown on <select id="cpRep"></select> '
        '<span class="hint">— the same clusters, averaged over another representation '
        'of the same electrodes</span></label>\n'
        '    <button type="button" id="cpSamp">the electrodes behind this cluster '
        '<span class="hint">(v)</span></button>\n'
        '    <label id="cpPaperRow"><input type="checkbox" id="cpPaper"> paper definition '
        '<span class="hint">(FIG 1: argmax members, unweighted)</span></label>\n'
        '  </div>', "centroid panel markup")
    sub("  #readout b { color:#e8e8ec; }",
        "  #readout b { color:#e8e8ec; }\n"
        "  /* bottom-right, to the left of the colour bar (right:16px, 70px wide), above the hint */\n"
        "  #centroidPanel { bottom:28px; right:100px; left:auto; width:408px; font-size:11.5px; line-height:1.45; }\n"
        "  #centroidPanel #cpTitle { font-size:12px; font-weight:600; color:var(--fg); margin:0 0 6px; }\n"
        "  #centroidPanel canvas { display:block; width:380px; height:170px; border-radius:6px; background:#ffffff; }\n"
        "  #centroidPanel #cpNote { color:var(--muted); margin:6px 0 0; }\n"
        "  #centroidPanel #cpHover { color:var(--fg,#1b232c); font-size:11px; line-height:13px; height:26px; overflow:hidden; margin:4px 0 0; }\n"   # a fixed two-line box: the panel must not grow under the pointer
        "  #centroidPanel label { display:block; color:var(--muted); margin:6px 0 0; cursor:pointer; }\n"
        "  #centroidPanel select { width:auto; display:inline-block; padding:2px 6px; font-size:11px; margin:0 4px; }\n"
        "  #centroidPanel .hint { color:var(--muted); opacity:.8; }",
        "centroid panel css")
    sub("function figureOrder(runId, k, ids) {", r"""// ---- the live centroid (cluster_visualizer) ---------------------------------------
// The selected cluster's centroid, recomputed here from what make_centroid_bundle.py
// writes: a loading-weighted mean over every electrode whose loading on the cluster is
// at or above the minimum-loading slider. The DATA it is averaged over can be any of
// the four feature sets - the bundle proves every run lists the same electrodes in the
// same order - so a clustering found on high gamma can be looked at on the 5-band
// representation of the same electrodes. Dispersion (+/-1 SD, weighted) is drawn for
// the single-band HFA line only; the band heatmaps show the mean. Every scale is GLOBAL
// - the same for every cluster of a run at a K - and labelled with its unit.
const CENTROIDS = REPO + "02_FBM_Clustering/outputs/clustering/paper_web/centroids/";
// The 2026-10-13 family and the sets that came before it. A name here is what the
// "shown on" selector and every grid caption say, so the two 15-band sets and the two
// HFA sets have to be distinguishable on sight.
// ONE colour limit for every feature set, run and K, so any two heatmaps on the page
// are comparable by eye. It used to be the 99th percentile of |cluster mean|, which
// drifted per run and per set (+/-1.4, +/-1.8 ...) and, being a limit of MEANS, was far
// too tight for single electrodes - the samples strip saturated almost everywhere.
// +/-3 dB is the chosen limit; p99 of |single electrode| is 2.52-3.54 on the four sets
// (p99.9 = 4.03 / 4.54 / 5.52 / 4.09 for bands2 / bands5 / bands15 / hfa), so the top
// per cent or so of an electrode's range clips while a cluster MEAN, which peaks near
// 1.8, still keeps real contrast. All four sets are in dB, which is what makes one
// shared scale meaningful at all.
const CEN_VLIM = 3;
// and the LINE axis, which cannot share that number: it draws mean +/- SD, and measured
// over every run drawn as lines (hfa and bands2, three algorithms, K 5-12) the extreme of
// mean +/- SD is +3.70 dB (Ward on 2 bands; the rest sit between -2.46 and +3.18). A fixed
// +/-3 would cut the top off that band, and a flat-topped band reads as data rather than as
// a clipped axis. +/-4 clears it and is still the same on every panel - two line plots with
// different y axes cannot be compared, which is the whole reason 2 bands is drawn as lines.
const CEN_YLIM = 4;
const REP_LABEL = { concat_bands2: "2 bands (30-50, 70-150 Hz)",
                    concat_bands5: "5 bands (1-170 Hz in 5 bands)",
                    concat_bands15: "15 bands (1-170 Hz in 15 bands)",
                    concat_hfa: "HFA only (70-150 Hz)",
                    concat_bands15z: "15 bands, each band z-scored across the cohort",
                    concat_bands15s: "15 bands, per-band shape within each electrode",
                    concat_bands15t: "15 bands, ternary map (-1 / 0 / +1 on the z-scored bands)",
                    concat_bands15n: "15 bands, each band divided by its split-half noise SD",
                    concat_bands15nu: "15 bands, noise-normalised then unit length per electrode",
                    concat_bands5s: "5 bands, per-band shape within each electrode",
                    concat_bands5n: "5 bands, each band divided by its split-half noise SD",
                    concat_bands5nu: "5 bands, noise-normalised then unit length per electrode",
                    concat_hfas: "HFA only, shape within each electrode",
                    concat_bands15dct: "15 bands, 2D DCT low block of the noise-normalised image (6 x 10 per condition)",
                    concat_bands15grad: "15 bands, smoothed noise-normalised image + d/dt + d/df",
                    concat_bands15mom: "15 bands, moments of the activity per phase and sign (mass, centre, spread, tilt)",
                    concat_bands15momw: "15 bands, moments of the activity per sign over the whole window, no stimulus / response split",
                    concat_bands15mom3: "15 bands, moments of the activity per sign in three time windows (bins 1-10 / 11-20 / 21-30)",
                    concat_bands15mom6: "15 bands, moments of the activity per sign in six windows of 5 bins",
                    concat_bands15thr: "15 bands, the smoothed noise-normalised map clipped to its excess over 1 noise sd, signed" };
let CEN = null;                 // {meta, W: Uint16Array|null} for RUN0
let CEN_INDEX = null;           // index.json: geometry per feature set, the alignment proof
let CEN_REP = null;             // the feature set the centroid is drawn ON
let CEN_FEAT = true;            // a run with a feature view opens on it; clicking another representation turns this off
function repLabel(f) {
  if (String(f).startsWith("feat:")) return "features: " + (REP_LABEL[f.slice(5)] || f.slice(5));
  return REP_LABEL[f] || f;
}
const _cenX = new Map();        // feature set -> Int16Array, shared by every run
const _cenLim = new Map();      // FIG 1's colour limits per run, representation and K
async function cenIndex() {
  if (!CEN_INDEX) CEN_INDEX = await (await fetch(CENTROIDS + "index.json", { cache: "no-store" })).json();
  return CEN_INDEX;
}
async function cenX(fset) {
  let X = _cenX.get(fset);
  if (!X) {
    // THE ONLY BUNDLE FILE WHOSE NAME DOES NOT CHANGE WHEN ITS CONTENTS DO. index.json
    // and every run JSON are fetched no-store; the loadings and the sweep files carry a
    // run stamp. This matrix does neither, so after a cohort rebuild a browser can serve
    // it from cache and draw today's labels against last month's electrode rows - the
    // right clusters on the wrong brains, with no symptom at all. Keying the URL on the
    // matrix's own sha makes a rebuilt matrix a different URL, so there is no check to
    // forget. make_centroid_bundle.py publishes that sha for exactly this.
    const m = CEN_INDEX && CEN_INDEX.feature_sets && CEN_INDEX.feature_sets[fset];
    const v = m && m.sha ? "?v=" + encodeURIComponent(m.sha) : "";
    X = new Int16Array(await (await fetch(CENTROIDS + (m && m.file ? m.file : "x_" + fset + ".bin") + v)).arrayBuffer());
    _cenX.set(fset, X);
  }
  return X;
}
async function loadCentroids(runId) {
  CEN = null;
  try {
    const idx = await cenIndex();
    const meta = await (await fetch(CENTROIDS + runId + ".json", { cache: "no-store" })).json();
    const W = meta.w_file ? new Uint16Array(await (await fetch(CENTROIDS + meta.w_file)).arrayBuffer()) : null;
    CEN = { meta, W };
    // the full loadings have landed: the graded membership can be drawn and counted now (2026-12-03)
    if (UI2.on && RUN0 && RUN0.id === runId) { u2TallyCache.clear(); updateElectrodes(); u2Chips(); u2SyncColour(); }
    // reachable from the console, so the report's image path can be checked without
    // running a whole export: cvDebug.centroidImage(8, 3, "concat_bands15", 0.4, 640, 300)
    window.cvDebug = { centroidImage: (...a) => centroidImage(...a), cenMean: (...a) => cenMean(...a),
                       cenX: (...a) => cenX(...a), reps: KROW_REPS };
    // "shown on": the run's own representation, plus every other one the bundle proved
    // row-aligned with it. The choice is kept across runs.
    const own = meta.feature_set, fv = "feat:" + own;
    // the feature views of OTHER sets are not offered: they are another run's features, not a representation
    const fsets = Object.keys(idx.feature_sets).filter(f => (f === own || idx.rows_aligned) && (!f.startsWith("feat:") || f === fv));
    const sel = $("cpRep");
    sel.innerHTML = fsets.map(f => `<option value="${f}">${repLabel(f)}</option>`).join("");
    // a run whose own set has no matrix in the bundle (grad, mom) is drawn on the first available
    // representation instead of hiding the panel (2026-11-23)
    // 2026-12-14: a set with a feature view (moments, gradient, DCT) opens on it - the centroid in the
    // features the run was fitted to - unless "features" was switched off for the session (CEN_FEAT)
    if (fsets.includes(fv) && CEN_FEAT) CEN_REP = fv;
    else if (!fsets.includes(CEN_REP) || String(CEN_REP).startsWith("feat:"))
      CEN_REP = fsets.includes(own) ? own : (fsets.find(f => !f.startsWith("feat:")) || own);
    sel.value = CEN_REP;
    $("cpRepRow").style.display = fsets.length > 1 ? "" : "none";
    await cenX(CEN_REP);
    // the run note carries the bundle build date, and the index it reads that from has
    // only just arrived - the note was first drawn before any of this existed.
    u2RunNote();       // NOT u2Build: that rebuilds the panel and drops cpPaper
  } catch (e) { console.warn("no live centroid for", runId, e); }
  drawCentroid();
}
// the representations a report's K rows show, in this order
// the representations the report draws a centroid cell for, per K row. The report's
// grid widths and its axis spacers are derived from this length, so adding one here is
// enough - it used to be three while the page showed four sets, and 2 bands was simply
// missing from every exported report.
const KROW_REPS = ["concat_bands2", "concat_bands5", "concat_bands15", "concat_hfa", "concat_bands15z", "concat_bands15s",
                   "concat_bands15t", "concat_bands15n", "concat_bands15nu", "concat_bands5s", "concat_bands5n", "concat_bands5nu", "concat_hfas",
                   "concat_bands15dct", "concat_bands15thr"];
function cenGeom(rep) {
  const r = rep || CEN_REP, g = CEN_INDEX.feature_sets[r];
  if (!g) return null;
  return { rep: r, n: g.n, nc: g.conds.length, nb: g.bands.length, nt: g.nt, conds: g.conds,
           bands: g.bands,
           F: g.conds.length * g.bands.length * g.nt,
           unit: g.unit || "dB", unitLong: g.unit_long || "", view: g.view || null };
}
// weights per electrode for cluster j at K: the loading (graded) or membership (hard).
// `min` is the minimum loading applied - the slider's, or the copy a report froze.
function cenWeights(k, j, min, paper) {
  const m = CEN.meta, n = m.n, w = new Float32Array(n), lab = m.labels[String(k)];
  let nMembers = 0, nPass = 0;
  if (paper || !CEN.W || m.w_offsets[String(k)] === undefined) {
    if (!lab) return null;
    for (let i = 0; i < n; i++) if (lab[i] === j) { w[i] = 1; nMembers++; nPass++; }
    return { w, nMembers, nPass, weighted: false };
  }
  const off = m.w_offsets[String(k)];
  for (let i = 0; i < n; i++) {
    const v = CEN.W[off + i * k + j] * m.w_scale;
    if (lab && lab[i] === j) nMembers++;
    if (v > 0 && v >= (min || 0)) { w[i] = v; nPass++; }
  }
  return { w, nMembers, nPass, weighted: true };
}
// the weighted mean of representation `rep` over the electrodes cenWeights picks; the
// weighted SD too, for the sets drawn as lines (<= 2 bands), where it is shaded
function cenMean(k, j, min, paper, rep) {
  const g = cenGeom(rep); if (!g) return null;
  const X = _cenX.get(g.rep);
  if (!X || X.length !== g.n * g.F || g.n !== CEN.meta.n) return null;
  const r = cenWeights(k, j, min, paper); if (!r) return null;
  const mean = new Float32Array(g.F), sd = g.nb <= 2 ? new Float32Array(g.F) : null;
  let sw = 0; for (let i = 0; i < g.n; i++) sw += r.w[i];
  if (sw <= 0) return Object.assign(r, { mean, sd, empty: true, g });
  const s = CEN_INDEX.x_scale;
  for (let i = 0; i < g.n; i++) { const wi = r.w[i]; if (!wi) continue; const b = i * g.F; for (let f = 0; f < g.F; f++) mean[f] += wi * X[b + f]; }
  for (let f = 0; f < g.F; f++) mean[f] = mean[f] * s / sw;
  if (sd) {
    for (let i = 0; i < g.n; i++) { const wi = r.w[i]; if (!wi) continue; const b = i * g.F; for (let f = 0; f < g.F; f++) { const d = X[b + f] * s - mean[f]; sd[f] += wi * d * d; } }
    for (let f = 0; f < g.F; f++) sd[f] = Math.sqrt(sd[f] / sw);
  }
  return Object.assign(r, { mean, sd, empty: false, g });
}
// GLOBAL scales, the same for every cluster of a run at this K on this representation,
// so clusters are comparable. Heatmap: symmetric colour limit at the 99th percentile
// of |argmax mean| over all clusters (FIG 1's rule). Line: the range of every cluster's
// mean +/- SD (FIG 1's rule), so the band never clips.
// Both numbers are now fixed for every run, feature set and K - see CEN_VLIM / CEN_YLIM,
// which were measured over the cohort rather than guessed. k and rep are kept so callers
// do not change, and so a future per-set exception has somewhere to go. This used to call
// cenMean() once per cluster on every lookup, purely to derive limits that are constants.
// per-UNIT exception (2026-11-20): a ternary map's centroid is the share of members up minus
// the share down, bounded by +/-1 - at +/-3 it is a pale panel, so its limit is 1.
const CEN_VLIM_BY_UNIT = { ternary: 1 };
function cenLimits(k, rep) {
  const g = cenGeom(rep), vlim = (g && CEN_VLIM_BY_UNIT[g.unit]) || CEN_VLIM;
  return { vlim, ylo: -CEN_YLIM, yhi: CEN_YLIM };
}
// matplotlib RdBu, red to blue; the figures use RdBu_r, so t is flipped
const RDBU = [[103,0,31],[178,24,43],[214,96,77],[244,165,130],[253,219,199],[247,247,247],[209,229,240],[146,197,222],[67,147,195],[33,102,172],[5,48,97]];
function rdbu_r(t) {
  t = Math.max(0, Math.min(1, 1 - t));
  const x = t * (RDBU.length - 1), i = Math.min(RDBU.length - 2, Math.floor(x)), f = x - i, a = RDBU[i], b = RDBU[i + 1];
  return [a[0] + (b[0]-a[0])*f, a[1] + (b[1]-a[1])*f, a[2] + (b[2]-a[2])*f];
}
// DRAWS cluster j at K on representation `rep` into any 2-D context, at any size:
// the panel calls it on its canvas, the report on offscreen canvases. `min` is the
// minimum loading applied, `paper` selects FIG 1's argmax-member mean, `scale` sizes
// text and line widths (1 at the panel's 380 px). Returns the stats drawn, or null.
// `stIn` draws a stats object the caller already built - cenRow()'s single electrode
// for the samples strip - instead of the weighted mean, and its `lim` overrides the
// global colour limits, which are the limits of MEANS and saturate on one electrode.
function renderCentroid(ctx, Wd, Hd, k, j, rep, min, paper, scale, stIn) {
  const st = stIn || cenMean(k, j, min, paper, rep); if (!st) return null;
  const g = st.g, lim = st.lim || cenLimits(k, g.rep), nc = g.nc, nb = g.nb, nt = g.nt, ncol = nc * nt, col = clusterCSS(j);
  const S = scale || 1, font = px => `${Math.round(px * S)}px sans-serif`;
  // everything on white, as the figures are: a dark ground around a heatmap read as a
  // black frame on the report's white page. The heatmap gets a thin grey frame instead,
  // so its edge still shows where RdBu's white zero meets the page.
  const line = nb <= 2;        // HFA, and 2 bands as two traces rather than two rows
  const T = { bg: "#ffffff", fg: "#1b232c", muted: "#68727d", grid: "#c9ced4", sep: "#1b232c", cue: "#68727d" };
  ctx.setLineDash([]); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, Wd, Hd);
  // a right gutter carries the GLOBAL scale: a colour bar for the heatmap, a y axis for
  // the line, both labelled with the unit - the same for every cluster at this K
  const padL = (line ? 40 : 6) * S, padR = (line ? 8 : 46) * S, padT = 8 * S, padB = 16 * S, w = Wd - padL - padR, h = Hd - padT - padB;
  const unit = g.unit;
  ctx.font = font(9); ctx.fillStyle = T.muted;
  if (st.empty) { ctx.font = font(11); ctx.textAlign = "left"; ctx.fillText("no electrode passes the minimum", padL + 8 * S, Hd / 2); return st; }
  // the run's own features (moments / gradient / DCT, 2026-12-14): cluster_featview.js draws them
  if (g.view && window.CFV) { window.CFV.draw(ctx, Wd, Hd, st.mean, g, { scale: S }); st.cfvGeom = g; return st; }
  // the plain band x time map through the same drawer: every band and the time in % of the trial on the
  // axes, the colour bar, and the value under the pointer (Lora, 2026-12-21: "I want to see the values")
  if (!line && window.CFV) {
    const gm = { conds: g.conds, unit: g.unit, bands: g.bands, view: { kind: "map", nb_img: nb, nt_img: nt, band_labels: g.bands, vlim: lim.vlim } };
    if (window.CFV.draw(ctx, Wd, Hd, st.mean, gm, { scale: S })) { st.cfvGeom = gm; return st; }
  }
  if (!line) {
    const img = ctx.createImageData(ncol, nb);
    for (let b = 0; b < nb; b++) for (let c = 0; c < nc; c++) for (let t = 0; t < nt; t++) {
      const f = (c * nb + b) * nt + t, rgb = rdbu_r((st.mean[f] + lim.vlim) / (2 * lim.vlim));
      const o = ((nb - 1 - b) * ncol + c * nt + t) * 4;           // origin lower, as imshow
      img.data[o] = rgb[0]; img.data[o+1] = rgb[1]; img.data[o+2] = rgb[2]; img.data[o+3] = 255;
    }
    const off = document.createElement("canvas"); off.width = ncol; off.height = nb;
    off.getContext("2d").putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false; ctx.drawImage(off, padL, padT, w, h);
    ctx.strokeStyle = T.grid; ctx.lineWidth = 1; ctx.strokeRect(padL + 0.5, padT + 0.5, w - 1, h - 1);   // the plot's edge, on white
    // colour bar: -vlim (blue) at the bottom to +vlim (red) at the top
    const bx = Wd - padR + 8 * S, bw = 9 * S;
    for (let y = 0; y < h; y++) { const rgb = rdbu_r(1 - y / (h - 1)); ctx.fillStyle = `rgb(${rgb[0]|0},${rgb[1]|0},${rgb[2]|0})`; ctx.fillRect(bx, padT + y, bw, 1); }
    ctx.strokeStyle = T.grid; ctx.lineWidth = 1; ctx.strokeRect(bx + 0.5, padT + 0.5, bw - 1, h - 1);
    ctx.fillStyle = T.muted; ctx.textAlign = "left";
    ctx.fillText(`+${lim.vlim.toFixed(1)}`, bx + bw + 3 * S, padT + 8 * S);
    ctx.fillText("0", bx + bw + 3 * S, padT + h / 2 + 3 * S);
    ctx.fillText(`−${lim.vlim.toFixed(1)}`, bx + bw + 3 * S, padT + h - 1);
    ctx.save(); ctx.translate(Wd - 3 * S, padT + h / 2); ctx.rotate(Math.PI / 2); ctx.textAlign = "center"; ctx.fillText(unit, 0, 0); ctx.restore();
  } else {
    const lo = lim.ylo, hi = lim.yhi, sy = v => padT + h * (1 - (v - lo) / (hi - lo));
    // y axis with the global range and the unit
    ctx.strokeStyle = T.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(padL - 0.5, padT); ctx.lineTo(padL - 0.5, padT + h); ctx.stroke();
    ctx.fillStyle = T.muted; ctx.textAlign = "right";
    for (const v of [hi, 0, lo]) { const y = sy(v); ctx.beginPath(); ctx.moveTo(padL - 4 * S, y + 0.5); ctx.lineTo(padL - 0.5, y + 0.5); ctx.stroke(); ctx.fillText(v.toFixed(1), padL - 6 * S, y + 3 * S); }
    ctx.save(); ctx.translate(9 * S, padT + h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText(unit, 0, 0); ctx.restore();
    ctx.strokeStyle = T.grid; ctx.beginPath(); ctx.moveTo(padL, sy(0) + 0.5); ctx.lineTo(padL + w, sy(0) + 0.5); ctx.stroke();
    // ONE TRACE PER BAND. The highest band carries the cluster colour - it is the one
    // that matches the dots on the brain - and any band below it is grey, so it reads as
    // the second trace rather than as another cluster. With nb === 1 (HFA) this is
    // exactly what it always was: one cluster-coloured line and its band.
    const LOW = "#8d969e", LOW_FILL = "#b9c0c6";
    const bandCol = b => (b === nb - 1 ? col : LOW);
    for (let c = 0; c < nc; c++) {
      const x0 = padL + w * c / nc, xw = w / nc, xt = t => x0 + xw * t / (nt - 1);
      // every SD band first, then every line, so no fill is drawn over a line
      if (st.sd) for (let b = 0; b < nb; b++) {
        const f0 = (c * nb + b) * nt;
        ctx.fillStyle = b === nb - 1 ? col : LOW_FILL;
        ctx.globalAlpha = b === nb - 1 ? 0.22 : 0.3; ctx.beginPath();
        for (let t = 0; t < nt; t++) { const f = f0 + t; if (!t) ctx.moveTo(xt(t), sy(st.mean[f] + st.sd[f])); else ctx.lineTo(xt(t), sy(st.mean[f] + st.sd[f])); }
        for (let t = nt - 1; t >= 0; t--) { const f = f0 + t; ctx.lineTo(xt(t), sy(st.mean[f] - st.sd[f])); }
        ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
      }
      for (let b = 0; b < nb; b++) {
        const f0 = (c * nb + b) * nt;
        ctx.strokeStyle = bandCol(b); ctx.lineWidth = (b === nb - 1 ? 1.4 : 1.1) * S;
        ctx.beginPath();
        for (let t = 0; t < nt; t++) { const f = f0 + t; if (!t) ctx.moveTo(xt(t), sy(st.mean[f])); else ctx.lineTo(xt(t), sy(st.mean[f])); }
        ctx.stroke();
      }
    }
    // which line is which. Only with more than one band - the single HFA line needs no
    // legend, and the panel is small enough that an unnecessary one costs real space.
    if (nb > 1) {
      const labs = g.bands || [], lh = (nb * 10 + 5) * S;
      const lx = padL + 5 * S, ly = padT + 4 * S, lw = 52 * S;
      ctx.fillStyle = "rgba(255,255,255,.8)"; ctx.fillRect(lx, ly, lw, lh);
      ctx.textAlign = "left"; ctx.font = font(8);
      for (let b = nb - 1, q = 0; b >= 0; b--, q++) {
        const yy = ly + 4 * S + q * 10 * S;
        ctx.fillStyle = bandCol(b); ctx.fillRect(lx + 4 * S, yy + 2 * S, 8 * S, 3 * S);
        ctx.fillStyle = T.muted;
        ctx.fillText(labs[b] || `band ${b + 1}`, lx + 15 * S, yy + 6 * S);
      }
    }
  }
  for (let c = 0; c < nc; c++) {                                  // blocks and the GO cue at 50%
    const x0 = padL + w * c / nc, xm = x0 + w / nc / 2;
    if (c) { ctx.strokeStyle = T.sep; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0 + 0.5, padT); ctx.lineTo(x0 + 0.5, padT + h); ctx.stroke(); }
    ctx.strokeStyle = T.cue; ctx.setLineDash([4 * S, 3 * S]); ctx.beginPath(); ctx.moveTo(xm + 0.5, padT); ctx.lineTo(xm + 0.5, padT + h); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = T.muted; ctx.font = font(10); ctx.textAlign = "center"; ctx.fillText(g.conds[c], xm, Hd - 4 * S);
  }
  return st;
}
// a centroid as an image the report can embed - {data, w, h}, the shape tryImage
// returns, plus the counts the caption needs. Always the weighted definition.
function centroidImage(k, j, rep, min, w, h) {
  if (!CEN || !CEN_INDEX) return { data: "", w: 0, h: 0 };
  const c = document.createElement("canvas"); c.width = w || 760; c.height = h || 340;
  const st = renderCentroid(c.getContext("2d"), c.width, c.height, k, j, rep, min, false, c.width / 380);
  if (!st) return { data: "", w: 0, h: 0 };
  return { data: c.toDataURL("image/png"), w: c.width, h: c.height,
           n: st.nPass, members: st.nMembers, weighted: st.weighted, rep };
}
// the K rows: one cell per representation in KROW_REPS, or the single published chip
// when the live centroids were not available
function centroidCells(three, fallback) {
  if (three && three.some(x => x && x.data))
    return three.map((im, q) => cellImg(im, REP_LABEL[KROW_REPS[q]] || KROW_REPS[q])).join("");
  return cellImg(fallback, "centroid") + "<div></div>".repeat(KROW_REPS.length - 1);
}
// the value under the pointer on the centroid panel's canvas, written under the canvas (2026-12-21)
let CP_HOVER = null;
function cpHover(cv, st, scale) {
  CP_HOVER = st && st.cfvGeom ? { mean: st.mean, g: st.cfvGeom, scale } : null;
  let out = $("cpHover");
  if (!out) {
    out = document.createElement("div"); out.id = "cpHover";
    const n = $("cpNote"); if (n && n.parentNode) n.parentNode.insertBefore(out, n.nextSibling); else cv.parentNode.appendChild(out);
  }
  const idle = () => CP_HOVER ? "hover the centroid: the value of the cell under the pointer" : "";
  out.textContent = idle();
  if (cv.dataset.hover) return;
  cv.dataset.hover = "1";
  cv.addEventListener("mousemove", e => {
    if (!CP_HOVER || !window.CFV) return;
    const r = cv.getBoundingClientRect(), x = (e.clientX - r.left) * cv.width / r.width, y = (e.clientY - r.top) * cv.height / r.height;
    const p = window.CFV.probe(x, y, cv.width, cv.height, CP_HOVER.mean, CP_HOVER.g, { scale: CP_HOVER.scale });
    out.textContent = p ? p.text : idle();
  });
  cv.addEventListener("mouseleave", () => { out.textContent = idle(); });
}
function drawCentroid() {
  const P = $("centroidPanel"); if (!P) return;
  const d = curDef();
  if (!CEN || !CEN_INDEX || !d || d.cluster === undefined) { P.classList.add("hidden"); return; }
  const m = CEN.meta, k = Number(KSEL), j = Number(d.cluster);
  if (!m.ks.includes(k)) { P.classList.add("hidden"); return; }
  const paper = !!$("cpPaper").checked, cv = $("cpCanvas");
  // scale from the canvas, not 1: the compare UI resizes this canvas per view
  const st = renderCentroid(cv.getContext("2d"), cv.width, cv.height, k, j, CEN_REP,
                            state.minLoad, paper, cv.width / 380);
  if (!st) { P.classList.add("hidden"); return; }
  cpHover(cv, st, cv.width / 380);
  P.classList.remove("hidden");
  const g = st.g, own = m.feature_set, cross = CEN_REP !== own;
  const pos = (RUN && RUN.clusters) ? RUN.clusters.map(Number).indexOf(j) + 1 : 0;
  $("cpTitle").textContent = `#${pos || "?"} · Cluster ${j} · ` + (st.weighted
    ? `${st.nPass} contacts at loading ≥ ${state.minLoad.toFixed(2)} · ${st.nMembers} argmax members`
    : `n = ${st.nMembers} members`) + (cross && !g.view ? ` · on ${REP_LABEL[CEN_REP]}` : "");
  const sdTxt = (g.view && window.CFV) ? " · " + window.CFV.describe(g)
              : g.nb <= 2 ? " · band = ±1 SD" + (paper ? "" : " (weighted)") : "";
  $("cpNote").textContent = (paper
    ? "paper definition: mean over argmax members, unweighted — FIG 1's centroid"
    : CEN.W ? "loading-weighted mean over every electrode with loading ≥ the minimum"
            : "hard partition: mean over members; the minimum does not apply")
    + sdTxt + ` · scale global across clusters at K=${k}`
    + (cross ? ` · clusters from ${REP_LABEL[own]}, data from ${REP_LABEL[CEN_REP]}` : "");
  $("cpPaperRow").style.display = CEN.W ? "" : "none";
}
// NOTHING RUNS HERE AT LOAD: this block sits above the line that defines $, and a call
// at module evaluation threw before boot() could start. The controls are wired in wireUI.

function figureOrder(runId, k, ids) {""", "centroid panel js")
    # The overlay is hidden through hideStatus() now, so it fades instead of snapping;
    # this anchor moved with it. It failing loudly when the source changed is the point
    # of anchoring, and is how the change was caught.
    sub('  autoScale(); render(); updateElectrodes();\n  hideStatus();\n}',
        '  autoScale(); render(); updateElectrodes();\n  hideStatus();\n'
        '  loadCentroids(r.id);                 // the panel follows; it draws when its data lands\n}',
        "centroid: on run select")
    sub("        refreshMapList();\n        autoScale(); render(); updateElectrodes();\n      } finally",
        "        refreshMapList();\n        autoScale(); render(); updateElectrodes(); drawCentroid();\n"
        "        // AND THE GRID, through u2GridSoon rather than u2Grid: u2Grid is\n"
        "        // REFUSED while a capture is in flight, which silently drops the\n"
        "        // refresh and leaves the panels, and the strip under them, at the\n"
        "        // old cut. u2GridSoon retries until the lock clears, and it is a\n"
        "        // no-op when the grid is shut.\n"
        "        if (UI2.on) u2GridSoon();\n      } finally",
        "centroid: on K")
    sub('  $("mapSel").onchange = e => { state.map = e.target.value; autoScale(); render(); updateElectrodes(); };',
        '  $("mapSel").onchange = e => { state.map = e.target.value; autoScale(); render(); updateElectrodes(); drawCentroid(); };\n'
        '  $("cpPaper").onchange = drawCentroid;   // the centroid panel\'s "paper definition" toggle\n'
        '  $("cpSamp").onclick = () => {   // the same path as the v key, grid and all\n'
        '    const d = curDef(); if (!d || d.cluster === undefined) return;\n'
        '    if (!UI2.gridOpen) { u2SetMode("grid"); if (!UI2.gridOpen) return; }\n'
        '    u2SampToggle(d.cluster, RUN0.id);\n'
        '  };\n'
        '  $("cpRep").onchange = async e => { CEN_REP = e.target.value; await cenX(CEN_REP);\n'
        '    drawCentroid(); if (UI2.samp) u2Samples(); };   // the strip is drawn ON this too',
        "centroid: on map")
    sub('    $("minLoadVal").textContent = state.minLoad.toFixed(2);\n    updateElectrodes();\n  };',
        '    $("minLoadVal").textContent = state.minLoad.toFixed(2);\n'
        '    updateElectrodes(); drawCentroid();\n'
        '    if (typeof u2MinLoad === "function") u2MinLoad();   // counts follow the gate\n  };',
        "centroid: on minimum loading")

    # ---- the selected cluster follows its POSITION across runs ------------------------
    # Positions are matched to the paper's reference (convex NMF on bands5) for every
    # run, so #1 on the HFA run and #1 on the 5-band run are the Hungarian-matched pair.
    # Switching runs used to keep the cluster ID, which is arbitrary across runs; it now
    # keeps the position, so the matched cluster stays on screen.
    sub("  RUN0 = r; RUN = r; SWEEP = null; RUNCOV = null;\n",
        "  const keepPos = (RUN && RUN.clusters && /^c\\d+$/.test(state.map))\n"
        "    ? RUN.clusters.map(Number).indexOf(Number(state.map.slice(1))) : -1;\n"
        "  RUN0 = r; RUN = r; SWEEP = null; RUNCOV = null;\n", "position: remember")
    sub("  await applyK(wantK);\n  location.hash = r.id;\n",
        "  await applyK(wantK);\n"
        "  if (keepPos >= 0 && RUN.clusters && RUN.clusters[keepPos] !== undefined)\n"
        "    state.map = \"c\" + RUN.clusters[keepPos];       // same block position, new run\n"
        "  location.hash = r.id;\n", "position: restore")

    # ---- the report uses the LIVE centroids, at the minimum loading frozen at save ----
    # Every centroid in the saved report is the loading-weighted mean over electrodes at
    # or above the min-loading slider as it stood when Save was pressed (HFA with its
    # +/-1 SD band), drawn by the same renderer as the panel. The per-cluster card keeps
    # ONE centroid - the run's own representation. The K rows carry three: HFA, 5 bands
    # z-scored, 15 bands (KROW_REPS). The published PNGs are used only if the bundle is
    # not loaded, so a report can never come out empty.
    sub("    surf: state.surf, map: state.map, glass: state.glass,\n  };",
        "    surf: state.surf, map: state.map, glass: state.glass,\n"
        "    minLoad: state.minLoad,             // every centroid below is computed at this\n"
        "  };", "frozen minLoad")
    sub('    <span class="chip">gamma <b>${frozen.gamma.toFixed(2)}</b></span>',
        '    <span class="chip">gamma <b>${frozen.gamma.toFixed(2)}</b></span>\n'
        '    <span class="chip">min loading <b>${frozen.minLoad.toFixed(2)}</b></span>',
        "header chip: min loading")
    sub("  radius ${frozen.radius} mm · gate n ≥ ${frozen.minN} · ${esc(frozen.surf)} surface ·",
        "  radius ${frozen.radius} mm · gate n ≥ ${frozen.minN} · min loading "
        "${frozen.minLoad.toFixed(2)} (centroids: loading-weighted mean over electrodes at or "
        "above it; HFA with ±1 SD) · ${esc(frozen.surf)} surface ·", "footer: min loading")
    sub(r"""      const centroid = kDir
        ? await tryImage(`${runBase}cluster_centroids/${kDir}cluster_${cc}.png`, FIGW, false)
        : (fig.centroid ? await tryImage(runBase + fig.centroid, FIGW, false)
                        : { data: "", w: 0, h: 0 });""",
        r"""      // THE LIVE CENTROID at the minimum loading frozen when Save was pressed, on the
      // run's own representation; the published PNG only if the bundle is not loaded
      const live = (CEN && CEN_INDEX)
        ? centroidImage(KSEL, Number(d.cluster), CEN.meta.feature_set, frozen.minLoad, FIGW, Math.round(FIGW * 0.45))
        : null;
      const centroid = (live && live.data) ? live : (kDir
        ? await tryImage(`${runBase}cluster_centroids/${kDir}cluster_${cc}.png`, FIGW, false)
        : (fig.centroid ? await tryImage(runBase + fig.centroid, FIGW, false)
                        : { data: "", w: 0, h: 0 }));
      // the same cluster on the three representations the K rows show
      const centroids3 = (CEN && CEN_INDEX)
        ? KROW_REPS.map(rep => centroidImage(KSEL, Number(d.cluster), rep, frozen.minLoad, 640, 300))
        : null;""", "card centroid: live")
    sub("      blocks.push({ d, st, shots, centroid, raster, spinFrames,",
        "      blocks.push({ d, st, shots, centroid, centroids3, raster, spinFrames,",
        "card block carries centroids3")
    sub(r"""      <div>${img(centroid, "cluster centroid — the mean response this cluster is defined by", "wide lite")}</div>""",
        r"""      <div>${img(centroid, centroid.members !== undefined
        ? `cluster centroid — loading-weighted mean of ${centroid.n} electrodes with loading ≥ ${frozen.minLoad.toFixed(2)} (of ${centroid.members} members), on ${REP_LABEL[centroid.rep] || centroid.rep}${centroid.rep === "concat_hg" ? ", band = ±1 SD" : ""}`
        : "cluster centroid — the mean response this cluster is defined by", "wide lite")}${
        (centroids3 || []).filter(im => im && im.data && im.rep !== centroid.rep).length
          ? `<div class="cluesub">${(centroids3 || []).filter(im => im && im.data && im.rep !== centroid.rep).slice(0, 2)
              .map(im => img(im, `the same cluster on ${REP_LABEL[im.rep] || im.rep}`, "lite")).join("")}</div>`
          : ""}</div>""",
        "card caption")
    sub("    const clusterHTML = blocks.map(({ d, st, shots, glassShots, centroid,\n"
        "                                 raster, spinFrames, glassSpin, climMax }, i) => {",
        "    const clusterHTML = blocks.map(({ d, st, shots, glassShots, centroid, centroids3,\n"
        "                                 raster, spinFrames, glassSpin, climMax }, i) => {",
        "card: destructure centroids3")
    # the two other representations, small, right under the main centroid
    sub(".cluepair{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start;margin-top:16px}",
        ".cluepair{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start;margin-top:16px}\n"
        ".cluesub{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px}\n"
        ".cluesub figure{margin:0} .cluesub figcaption{font-size:10.5px}",
        "card: sub-centroid css")
    sub(r"""      for (const k of KP.ks) {
        btn.textContent = `Report: K panel ${k}…`;""",
        r"""      if (CEN && CEN_INDEX) {                     // the three matrices the K rows draw on
        btn.textContent = "Report: centroid data…";
        try { await Promise.all(KROW_REPS.map(cenX)); } catch (e) { console.warn("centroid matrices", e); }
      }
      for (const k of KP.ks) {
        btn.textContent = `Report: K panel ${k}…`;""", "K rows: preload the matrices")
    sub(r"""        const chips = await Promise.all(ids.map(c =>
          tryImage(`${runBase}cluster_centroids/k_${k}/`
                   + `cluster_${String(c).padStart(2, "0")}.png`, 320, false)));""",
        r"""        // LIVE centroids on the three representations, at the frozen minimum loading;
        // the published chip only if the bundle is not loaded
        const chips = (CEN && CEN_INDEX)
          ? ids.map(c => KROW_REPS.map(rep => centroidImage(k, Number(c), rep, frozen.minLoad, 640, 300)))
          : await Promise.all(ids.map(c =>
              tryImage(`${runBase}cluster_centroids/k_${k}/`
                       + `cluster_${String(c).padStart(2, "0")}.png`, 320, false)));""",
        "K rows: chips")
    sub("    const cardsRows = blocks.map(({ d, shots, glassShots, centroid }, i) => {",
        "    const cardsRows = blocks.map(({ d, shots, glassShots, centroid, centroids3 }, i) => {",
        "current-K row: destructure")
    sub(r"""        ${cellImg(centroid, "centroid")}
        ${cells}""",
        r"""        ${centroidCells(centroids3, centroid)}
        ${cells}""", "current-K row: cells")
    sub(r"""            ${cellImg(B.chips[i], "centroid")}""",
        r"""            ${centroidCells(Array.isArray(B.chips[i]) ? B.chips[i] : null, B.chips[i])}""",
        "other-K row: cells")
    sub(r"""        <div class="cardhead"><div></div><div>centroid</div>""",
        r"""        <div class="cardhead"><div></div>${KROW_REPS.map(r => `<div>${REP_LABEL[r] || r}</div>`).join("")}""",
        "K rows: header")
    sub(".cardhead,.cardrow,.cardaxis{display:grid;grid-template-columns:30px .95fr 1.6fr 1.6fr 1.05fr 1.15fr;gap:9px;align-items:center}",
        ".cardhead,.cardrow,.cardaxis{display:grid;grid-template-columns:30px 1fr 1fr 1fr 1.25fr 1.25fr .85fr 1.05fr;gap:8px;align-items:center}",
        "K rows: eight columns")
    sub(r"""        <div class="cardaxis"><div></div><div></div><div></div><div></div><div></div>""",
        r"""        <div class="cardaxis"><div></div><div></div><div></div><div></div><div></div><div></div><div></div>""",
        "K rows: axis row")

    # ---- coverage: hidden in the dropdown, gone from the report ----------------------
    sub('    id: "coverage", group: "Sampling", label: "Coverage — P(patient sampled here)",',
        '    id: "coverage", hidden: true, group: "Sampling", label: "Coverage — P(patient sampled here)",',
        "hide coverage")
    sub('    id: "density", group: "Sampling", label: "Coverage — contact density", raw: true,',
        '    id: "density", hidden: true, group: "Sampling", label: "Coverage — contact density", raw: true,',
        "hide density")
    sub("  for (const d of DEFS) {\n    if (d.group !== g)",
        "  for (const d of DEFS) {\n    if (d.hidden) continue;\n    if (d.group !== g)",
        "dropdown skips hidden")
    sub('  if (!DEFS.some(d => d.id === keep)) state.map = "coverage";',
        '  const visible = DEFS.filter(d => !d.hidden);\n'
        '  if (!visible.some(d => d.id === keep)) state.map = visible.length ? visible[0].id : "coverage";',
        "dropdown fallback")

    # the report: no coverage or density captures ...
    i = s.index("    // ── coverage\n    btn.textContent = \"Report: coverage…\";")
    j = s.index("    const covMax = frozen.climMax;\n") + len("    const covMax = frozen.climMax;\n")
    s = s[:i] + ("    // coverage and contact density are not part of this report\n"
                 "    state.climMax = frozen.climMax;\n") + s[j:]
    n_patch += 1
    # ... and no sampling section; the glass-by-cluster turn stays
    i = s.index('<section class="card">\n  <h2 class="sec">How well was this cohort sampled?</h2>')
    j = s.index('    <div>\n      <h2 class="sec">The same cohort, glass</h2>')
    s = s[:i] + '<section class="card">\n  <div class="three">\n' + s[j:]
    n_patch += 1
    sub('        framed in the same box as every other turn in this report. The two panels to the\n'
        '        left answer "how much of cortex is estimable" and "where are the electrodes";\n'
        '        this one answers "which cluster is where", on one brain rather than ${K} apart.</p>',
        '        framed in the same box as every other turn in this report. It answers "which\n'
        '        cluster is where", on one brain rather than ${K} apart.</p>', "glass hint")

    # ---- the compare UI ---------------------------------------------------------------
    # The two dropdowns hid what there was to compare. The runs become a feature-set x
    # algorithm matrix and the clusters a strip, both permanent; overlay and grid views
    # do the comparing. Glass is the only surface, so the controls that only ever drove
    # the vertex map are hidden - see UI2_JS for why they were dead.
    sub("  option { color:var(--fg); }", "  option { color:var(--fg); }\n" + UI2_CSS.rstrip("\n"),
        "compare UI: css")
    sub('    <div id="ctlBody">', '    <div id="ctlBody">\n      <div id="ui2"></div>',
        "compare UI: container")
    sub("  <div id=\"hint\">drag rotate · scroll zoom · <b>h</b> panels · <b>c</b> controls</div>",
        "  <div id=\"hint\">drag rotate · scroll zoom · <b>←&nbsp;→</b> cluster · "
        "<b>↑&nbsp;↓</b> feature set · <b>1 2 3</b> algorithm · <b>g</b> grid · "
        "<b>o</b> three views · <b>r</b> hold to rotate · <b>v</b> electrodes · <b>h</b> panels · "
        "<b>c</b> controls · <b class=\"tourbtn\" id=\"u2tourBtn\" title=\"the tour: what the numbers mean\">?</b> tour</div>",
        "compare UI: hint")
    # THE FIRST SECONDS, REWRITTEN AS ONE BLOCK (the template's tail from `await meshReady`
    # to the closing brace). Glass from the first frame: the template boots on the opaque
    # pial mesh and ui2Init used to click the glass button afterwards - a grey brain under
    # the template's own panel, then a second mesh load; the state is set before the mesh
    # is asked for, so selectRun's render / updateElectrodes already draw glass and
    # by-cluster contacts. The run load starts as soon as the mesh is in and runs UNDER
    # the splash, which holds U2_MIN_LOAD_MS from the start of boot (U2_HOLD keeps
    # showStatus from dropping to the staged line and defers hideStatus); then the brain
    # comes up, whatever is left of the run load shows as the staged line, and the
    # compare UI is built.
    sub("  const meshReady = loadSurface(state.surf);\n",
        "  U2_HOLD = true;\n"
        "  const held = new Promise(res => setTimeout(res, U2_MIN_LOAD_MS));\n"
        "  state.glass = true; state.surf = \"pial\"; state.showElec = true; state.elecByCluster = true;\n"
        "  const meshReady = loadSurface(\"pial\", GLASS_RGBA);   // glass: uniform rgba, or the alpha is ignored\n",
        "compare UI: boot glass")
    sub("  await meshReady;\n"
        "  $(\"brain\").classList.add(\"up\");\n"
        "  stageStatus(\"Loading coverage\u2026\");\n"
        "\n"
        "  wireUI();\n"
        "  PROGRESS = (got, total) =>\n"
        "    setStatus(`Loading coverage\u2026 ${(got / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`);\n"
        "  try { await selectRun(pick.id); } finally { PROGRESS = null; }\n"
        "  hideStatus();\n"
        "}\n",
        "  await meshReady;\n"
        "  applyOpacity();                    // white backdrop, 0.18 alpha\n"
        "  wireUI();\n"
        "  $(\"showElec\").checked = true;      // glass forces the contacts on; the (hidden) box says so\n"
        "  PROGRESS = (got, total) =>\n"
        "    setStatus(`Loading coverage\u2026 ${(got / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`);\n"
        "  const runLoad = selectRun(pick.id).finally(() => { PROGRESS = null; });\n"
        "  runLoad.catch(() => {});           // awaited below; this only keeps the rejection handled meanwhile\n"
        "  await held;\n"
        "  U2_HOLD = false;\n"
        "  $(\"brain\").classList.add(\"up\");\n"
        "  if (U2_HIDE_PENDING) hideStatus(); else $(\"status\").classList.add(\"staged\");\n"
        "  await runLoad;\n"
        "  await ui2Init();\n"
        "  hideStatus();\n"
        "}\n",
        "compare UI: boot tail")
    # the loading row (caption, slider enabled) is set before render()'s glass early
    # return: with glass from the first frame it was never set, and on a run switch in
    # glass mode it had always been stale
    sub("  if (state.glass) { nv.drawScene(); return; }\n  const d = curDef(), hi = d.raw ? MAXC * state.climMax : state.climMax;",
        "  syncLoadRow();                       // before the glass return, or never in glass mode\n"
        "  if (state.glass) { nv.drawScene(); return; }\n  const d = curDef(), hi = d.raw ? MAXC * state.climMax : state.climMax;",
        "compare UI: loading row before glass")
    sub("  const hasLoad = !!loadingsForK();\n  const lr = $(\"loadRow\");\n"
        "  lr.style.opacity = hasLoad ? \"1\" : \".35\";\n  $(\"minLoad\").disabled = !hasLoad;\n"
        "  $(\"loadNote\").textContent = hasLoad\n"
        "    ? `graded: ${RUN.k} components, contacts sized and faded by their top weight`\n"
        "    : \"graded loading \u2014 convex-NMF runs only; this run is a hard partition\";\n\n",
        "", "compare UI: loading row once")
    # a failure keeps its message and shows the wired template panel; a module that
    # never runs says so
    sub("function showStatus(t, staged) {\n  const e = $(\"status\"); if (!e) return;\n  e.style.display = \"grid\";",
        "let HIDE_T = 0;   // hideStatus's pending display:none, cancelled by the next showStatus\n"
        "function showStatus(t, staged) {\n  const e = $(\"status\"); if (!e) return;\n"
        "  clearTimeout(HIDE_T);\n  e.style.display = \"grid\";",
        "compare UI: showStatus cancels the hide")
    sub("  setTimeout(() => { e.style.display = \"none\"; }, 500);   // after the fade, not instead of it",
        "  HIDE_T = setTimeout(() => { e.style.display = \"none\"; }, 500);   // after the fade, not instead of it",
        "compare UI: hideStatus timer")
    sub("boot().catch(e => { showStatus(\"Failed to load: \" + e.message, false); console.error(e); });",
        "boot().catch(e => {\n"
        "  U2_HOLD = false;\n"
        "  showStatus(\"Failed to load: \" + e.message + \" \u2014 reload the page\", false);\n"
        "  $(\"status\").classList.add(\"failed\");\n"
        "  document.body.classList.add(\"u2ready\");   // whatever chrome is wired is at least visible\n"
        "  console.error(e);\n});",
        "compare UI: boot failure")
    sub("<script type=\"module\">",
        "<script src=\"cluster_featview.js\"></script>\n"   # the centroid in the run's own features (2026-12-14)
        "<script type=\"module\" onerror=\"document.getElementById('statusText').textContent="
        "'The viewer library did not load (unpkg.com unreachable?) \u2014 reload, or check the network'\">",
        "compare UI: module load failure")
    sub("    if (e.key === \"h\") document.querySelectorAll(\".panel\").forEach(p => p.classList.toggle(\"hidden\"));",
        "    if (!document.body.classList.contains(\"u2ready\")) return;   // nothing to hide or fold yet\n"
        "    if (e.key === \"h\") document.querySelectorAll(\".panel\").forEach(p => p.classList.toggle(\"hidden\"));",
        "compare UI: h/c after the reveal")
    sub("function showStatus(t, staged) {\n  const e = $(\"status\"); if (!e) return;\n"
        "  clearTimeout(HIDE_T);\n  e.style.display = \"grid\";\n"
        "  e.classList.remove(\"gone\");\n"
        "  e.classList.toggle(\"staged\", staged !== false);",
        "function showStatus(t, staged) {\n  const e = $(\"status\"); if (!e) return;\n"
        "  clearTimeout(HIDE_T);\n  e.style.display = \"grid\";\n"
        "  e.classList.remove(\"gone\");\n"
        "  e.classList.toggle(\"staged\", staged !== false && !U2_HOLD);   // the splash holds",
        "compare UI: showStatus under the hold")
    sub("function hideStatus() {\n  const e = $(\"status\"); if (!e) return;\n",
        "function hideStatus() {\n  const e = $(\"status\"); if (!e) return;\n"
        "  if (U2_HOLD) { U2_HIDE_PENDING = true; return; }   // after the splash, not under it\n",
        "compare UI: hideStatus under the hold")
    sub("boot().catch(e => {", UI2_JS + "\nboot().catch(e => {", "compare UI: module")

    # ---- the report's brain captures ---------------------------------------------------
    # REPORT_3D=False removes every render the viewer captures - the three stills and the
    # 360 turn per cluster, the whole-cohort turns - and the sections built from them.
    # The centroids, rasters, composition bars, K panel and published figures are
    # untouched, so a report is still one file per run and takes seconds rather than
    # minutes. True restores all of it; nothing else in this file changes with the flag.
    sub("const PAPER_K = " + str(PAPER_K) + ";\n",
        "const PAPER_K = " + str(PAPER_K) + ";\n"
        "// the viewer's brain captures in the saved report; REPORT_3D in "
        "make_cluster_visualizer.py\n"
        "const REPORT_3D = " + ("true" if REPORT_3D else "false") + ";\n"
        "// turns and the every-K brains only in the full mode (REPORT_3D = True in the generator)\n"
        "const REPORT_FULL = " + ("true" if REPORT_3D is True else "false") + ";\n", "report: the flag")
    sub("      const st = render(); await sleep(80);\n"
        "      const shots = [];\n"
        "      for (const [az, el] of VIEWS) shots.push(await captureView(az, el, CAPW, true));\n"
        "      const spinFrames = await captureSpin(0, SPIN_N, SPIN_W, true);\n",
        "      const st = render();          // the stats are read either way\n"
        "      const shots = [];\n"
        "      let spinFrames = [];\n"
        "      if (REPORT_FULL) {\n"
        "        // the probability stills and turn: painted-surface captures, which the glass-only\n"
        "        // page cannot make (render() paints no vertex in glass mode) - full mode only\n"
        "        await sleep(80);\n"
        "        for (const [az, el] of VIEWS) shots.push(await captureView(az, el, CAPW, true));\n"
        "        spinFrames = await captureSpin(0, SPIN_N, SPIN_W, true);\n"
        "      }\n", "report: per-cluster captures")

    # A LATERAL STILL IS ONE HEMISPHERE (2026-10-13, Lora: "remove the hemisphere behind when
    # screenshotting"; both laterals, surface and dots). contactsHemi() dropped only the far
    # side's dots, and only in the every-K pass: the glass stills of the report kept both
    # hemispheres and both sides' dots, which through the glass read as if they were all on
    # the near side. farHemi() hides the far hemisphere's mesh as well (Niivue skips a mesh
    # whose .visible is false); the stills loops in the glass pass call it per view, and the
    # dorsal view keeps both.
    sub('const HEMI_FOR_VIEW = ["lh", "rh", "both"];   // matches VIEWS\n',
        'const HEMI_FOR_VIEW = ["lh", "rh", "both"];   // matches VIEWS\n'
        '// The far hemisphere itself, not only its dots, for the lateral stills of the report: the\n'
        '// near side is drawn alone (Niivue skips a mesh whose .visible is false), its contacts\n'
        '// filtered by contactsHemi. "both" restores the scene.\n'
        'function farHemi(near) {\n'
        '  for (const h of ["lh", "rh"]) {\n'
        '    const m = hemis[h] && hemis[h].mesh;\n'
        '    if (m) m.visible = (near === "both" || h === near);\n'
        '  }\n'
        '  contactsHemi(near);          // re-emits the dots and redraws\n'
        '}\n', "report: farHemi")

    # the glass pass - stills, turns and every cluster at every K - skipped whole, so the
    # surface is never swapped and nothing needs restoring
    i = s.index("    const glassWas = { glass: state.glass, byCluster: state.elecByCluster,")
    j = s.index("    // ── whole-run figures", i)
    seg = s[i:j]
    # inside the pass, the turns and the every-K brains are the full mode's; the glass stills
    # of the clusters on screen are what "stills" keeps
    for old, new in (
        ("      glassCovSpin = await captureSpin(0, SPIN_N, SPIN_W, true, gSpinBox);\n",
         "      if (REPORT_FULL) glassCovSpin = await captureSpin(0, SPIN_N, SPIN_W, true, gSpinBox);\n"),
        ("        blocks[i].glassSpin = await captureSpin(0, SPIN_N, SPIN_W, true, gSpinBox);\n",
         "        blocks[i].glassSpin = REPORT_FULL ? await captureSpin(0, SPIN_N, SPIN_W, true, gSpinBox) : [];\n"),
        ("      if (SWEEP && SWEEP.ks && SWEEP.ks.length > 1) {\n",
         "      if (REPORT_FULL && SWEEP && SWEEP.ks && SWEEP.ks.length > 1) {\n"),
        # stills mode: the K on screen gets its table brains from the stills just captured,
        # so the per-K cluster table (chip, centroids, three views, composition) is drawn
        # at the exported cut without the every-K pass
        ("        blocks[i].glassSpin = REPORT_FULL ? await captureSpin(0, SPIN_N, SPIN_W, true, gSpinBox) : [];\n      }\n",
         "        blocks[i].glassSpin = REPORT_FULL ? await captureSpin(0, SPIN_N, SPIN_W, true, gSpinBox) : [];\n      }\n"
         "      { // table brains for the exported cut, keyed by the row's cluster id (the sweep column's).\n"
         "        // At the published K of a convex-NMF run the fit on screen (run_decomposition, 300\n"
         "        // iterations) and the sweep's fit at that K (1000) are different clusterings, so a\n"
         "        // sweep cluster takes the stills of the published cluster it overlaps most; for\n"
         "        // k-means, Ward and every re-cut K the two are the same partition and the id matches.\n"
         "        const kNow = String(KSEL), pubK = Number(RUN0.k);\n"
         "        const rowIds = ((SWEEP && SWEEP.stats && SWEEP.stats[kNow]) || {}).clusters || [];\n"
         "        if (rowIds.length) {\n"
         "          let match = (s) => Number(s);\n"
         "          const sw = SWEEP.labels && SWEEP.labels[kNow], pb = CONTACTS.runs && CONTACTS.runs[RUN0.id];\n"
         "          if (Number(KSEL) === pubK && sw && pb) {\n"
         "            const ov = {};\n"
         "            for (let i = 0; i < sw.length; i++) {\n"
         "              const a = sw[i], b = pb[i];\n"
         "              if (!Array.isArray(a) || !Array.isArray(b)) continue;\n"
         "              for (const s of a) { const row = ov[s] || (ov[s] = {}); for (const p of b) row[p] = (row[p] || 0) + 1; }\n"
         "            }\n"
         "            match = (s) => { const row = ov[s] || {}; const best = Object.keys(row).sort((x, y) => row[y] - row[x])[0];\n"
         "                             return best == null ? Number(s) : Number(best); };\n"
         "          }\n"
         "          const byId = {};\n"
         "          for (const s of rowIds) { const b = blocks.find(x => Number(x.d.cluster) === match(s)); byId[String(s)] = b ? b.glassShots : null; }\n"
         "          KBRAINS[KSEL] = byId;\n"
         "        } }\n"),
        # a lateral still is one hemisphere (farHemi above): set per view, restored after;
        # the same in the full mode's every-K pass and in the finally
        ("        for (let v = 0; v < VIEWS.length; v++) {\n"
         "          const [az, el] = VIEWS[v];\n"
         "          gs.push(gBox[v] ? await captureRaw(az, el, CAPW, gBox[v], true)\n"
         "                          : await captureView(az, el, CAPW, true));\n"
         "        }\n"
         "        blocks[i].glassShots = gs;\n",
         "        for (let v = 0; v < VIEWS.length; v++) {\n"
         "          const [az, el] = VIEWS[v];\n"
         "          farHemi(HEMI_FOR_VIEW[v]);   // a lateral still is one hemisphere; dorsal keeps both\n"
         "          await sleep(40);\n"
         "          gs.push(gBox[v] ? await captureRaw(az, el, CAPW, gBox[v], true)\n"
         "                          : await captureView(az, el, CAPW, true));\n"
         "        }\n"
         "        farHemi(\"both\");\n"
         "        blocks[i].glassShots = gs;\n"),
        ("              contactsHemi(HEMI_FOR_VIEW[v]);\n",
         "              farHemi(HEMI_FOR_VIEW[v]);\n"),
        ("            contactsHemi(\"both\");\n",
         "            farHemi(\"both\");\n"),
        ("      contactsHemi(\"both\");  // a pass that failed mid-view must not leave dots missing\n",
         "      farHemi(\"both\");  // a pass that failed mid-view must not leave dots or a hemisphere missing\n"),
    ):
        if seg.count(old) != 1:
            raise SystemExit(f"anchor inside the glass pass matches {seg.count(old)} times:\n{old}")
        seg = seg.replace(old, new)
    s = s[:i] + "    if (REPORT_3D) {\n" + seg.rstrip() + "\n    }\n\n" + s[j:]
    n_patch += 1

    # the per-cluster probability stills (full mode only: painted-surface captures the
    # glass-only page cannot make), then the glass stills with a caption that no longer
    # points at "the probability maps above" when there are none
    i = s.index('  <p class="sechint">P(cluster ${k} | labelled electrode within')
    m = s.index('  <div class="brains glass">', i)
    j = s.index('  <div style="margin-top:16px">\n    <div class="${raster', m)
    glass = s[m:j]
    c0 = glass.index('  <p class="sechint">The contacts themselves on a glass brain, captured from the viewer at')
    c1 = glass.index("</p>", c0) + len("</p>")
    cap_full = glass[c0:c1]
    cap_stills = ('  <p class="sechint">The contacts themselves on a glass brain, captured from the viewer at three '
                  'angles, with no ${frozen.radius}&nbsp;mm smoothing &mdash; this is where the electrodes are.</p>')
    glass = glass[:c0] + "${REPORT_FULL ? `" + cap_full + "` : `" + cap_stills + "`}" + glass[c1:]
    s = (s[:i] + '  ${!REPORT_FULL ? "" : `' + s[i:m].rstrip() + '`}\n'
         + '  ${!REPORT_3D ? "" : `' + glass.rstrip() + '`}\n' + s[j:])
    n_patch += 1

    # THE PER-K CLUSTER TABLE DOES NOT WAIT FOR BRAINS (2026-10-13, Lora: "the main cluster
    # card ... the first big figure that shows comparisons of all clusters like a table" was
    # missing). The K panel drew its rows - chip, centroids, three views, composition,
    # centre / language - only when the every-K brain captures existed, and those left with
    # the 3D flag on 2026-09-07, so the table had been gone since. It is drawn whenever the
    # cut has clusters; a view cell without a capture is simply empty.
    sub("      ${(B.brains && B.brains.some(Boolean)) ? `",
        "      ${(B.ids && B.ids.length) ? `",
        "K panel: the table does not wait for brains")

    # THE EXPORTED CUT'S ROWS ARE THE CLUSTERS ON SCREEN (2026-10-13, Lora: "c1 c2 c3 ...
    # need to match the glass brain screenshot"). The table took every K's ids from the
    # sweep column, but at the PUBLISHED K of a convex-NMF run the published fit and the
    # sweep's fit at that K are two different clusterings (run_decomposition at 300
    # iterations vs sweep_decomposition at 1000): the stills, the sections and the flat
    # chips are the published one's, so a sweep id of the same number sat next to another
    # cluster's brain. The exported cut now takes RUN's clusters, sizes and composition -
    # the published fit at the published K, the sweep cut elsewhere, exactly what the
    # sections use - and the published cut's chips are the flat cluster_NN.png.
    # The table's rows are the sweep column's ids in FIGURE ORDER (figureOrder above), and the
    # brains were a positional array in id order - row i took brain i, so after the first
    # reordered cluster every row showed another cluster's brain. Brains are keyed by the
    # row's cluster id now, in both passes.
    sub("          const g = (B.brains || [])[i];\n",
        "          const g = (B.brains || {})[String(c)] || null;   // keyed by the row's cluster id\n",
        "K panel: brains looked up by cluster id")
    sub("          KBRAINS[kk] = shots;\n",
        "          KBRAINS[kk] = Object.fromEntries(ids.map((c, j) => [String(c), shots[j]]));\n",
        "glass pass: every-K brains keyed by cluster id")

    # ... the per-cluster pair of turns ...
    a = '    <div style="margin-top:14px">\n      <h2 class="sec">Seen from every angle</h2>'
    b = '${spin(glassSpin, `Cluster ${k} contacts`)}\n      </div>\n    </div>'
    i = s.index(a)
    j = s.index(b, i) + len(b)
    s = s[:i] + '    ${!REPORT_FULL ? "" : `' + s[i:j].lstrip() + '`}\n' + s[j:]
    n_patch += 1

    # ... and the two whole-cohort turn sections
    a = '<section class="card">\n  <div class="three">\n'
    if s.count(a) != 1:
        raise SystemExit(f"anchor for the glass turn sections matches {s.count(a)} times")
    i = s.index(a)
    j = s.index("${resultsHTML}", i)
    s = s[:i] + '${!REPORT_FULL ? "" : `' + s[i:j].rstrip() + '`}\n\n' + s[j:]
    n_patch += 1

    # ---- report images: de-duplicate on the FINISHED document, not at build time ------
    # srcAttr() registered an image the first time any fragment was built and emitted a
    # data-mirror for every later identical one. The K panel builds the current cut's
    # cells early and that HTML is rebuilt later, so the first registration never
    # reached the file and 40 mirrors in a real report pointed at nothing - every
    # centroid, every contacts still, some dorsals. Emitting full srcs and de-duplicating
    # the assembled document in document order makes a dangling mirror impossible: the
    # source is, by construction, the first occurrence in the file.
    sub("function srcAttr(data) {\n"
        "  const prev = _srcSeen.get(data);\n"
        "  if (prev) return `data-mirror=\"${prev}\"`;\n"
        "  const id = \"i\" + (++_srcN);\n"
        "  _srcSeen.set(data, id);\n"
        "  return `src=\"${data}\" data-src-id=\"${id}\"`;\n"
        "}",
        "function srcAttr(data) {\n"
        "  // full src always; dedupeImages() turns later duplicates into mirrors once the\n"
        "  // whole document exists, so a mirror can only ever point at an earlier tag\n"
        "  return `src=\"${data}\"`;\n"
        "}\n"
        "function dedupeImages(doc) {\n"
        "  const seen = new Map(); let n = 0;\n"
        "  return doc.replace(/<img\\b([^>]*?)\\ssrc=\"(data:[^\"]+)\"([^>]*)>/g, (m, pre, data, post) => {\n"
        "    const id = seen.get(data);\n"
        "    if (id) return `<img${pre} data-mirror=\"${id}\"${post}>`;\n"
        "    const nid = \"i\" + (++n); seen.set(data, nid);\n"
        "    return `<img${pre} src=\"${data}\" data-src-id=\"${nid}\"${post}>`;\n"
        "  });\n"
        "}", "srcAttr -> post-pass dedupe")
    sub("    const blob = new Blob([html], { type: \"text/html;charset=utf-8\" });",
        "    const blob = new Blob([dedupeImages(html)], { type: \"text/html;charset=utf-8\" });",
        "dedupe before save")

    # ---- cohort make-up and native anatomy ---------------------------------------
    # Three bars the report did not have: the patients by recording centre, the patients
    # by task language, and each cluster's native anatomy. The first two are counted over
    # PATIENTS, so they do not depend on the coordinate file - EL051 and EL052 have no
    # rows in it and are absent from the rest of the report, but they still count here.
    # The regions come from contacts.json's vocabulary + per-contact index, written by
    # make_coverage_bundle.add_report_fields; a bundle without them simply draws nothing.
    sub("function stackbar(items, total, h, scaleMax) {",
        _REPORT_EXTRAS_JS + "\nfunction stackbar(items, total, h, scaleMax) {",
        "report extras: helpers")

    # the two cohort bars, under the donut row they belong with
    sub('  ${summary}\n  ${note("overview")}',
        '  ${cohortBarsHTML()}\n  ${summary}\n  ${note("overview")}',
        "report extras: centre and language bars")

    # Centre and language get a column of their own on both card grids. These run AFTER
    # the "K rows" patches above, so every anchor here is the already-patched text: the
    # grid is eight columns by now, not the six in the source file, and the K panel's
    # header already lists KROW_REPS rather than a single "centroid".
    sub("grid-template-columns:30px 1fr 1fr 1fr 1.25fr 1.25fr .85fr 1.05fr;gap:8px",
        "grid-template-columns:30px ${'1fr '.repeat(KROW_REPS.length)}"
        "1.25fr 1.25fr .85fr 1.05fr .72fr;gap:8px",
        "report extras: card grid gains a column")

    # The current-K header still names one centroid where its row draws three, so it was
    # already two cells short of its own grid and everything after the chip sat a column
    # to the left of what it labelled. It gets the K panel's KROW_REPS labels, and then
    # both headers get the new one.
    D = "·"
    tail_h = (f'${{VIEWS.map(v => `<div>${{esc(v[2])}}</div>`).join("")}}'
              f'<div>who is in it {D} samples</div></div>')
    reps = '${KROW_REPS.map(r => `<div>${REP_LABEL[r] || r}</div>`).join("")}'
    for ind, old_head, tag in (
        ("  ", "<div></div><div>centroid</div>", "cards"),
        ("        ", "<div></div>" + reps, "K panel"),
    ):
        sub(f'{ind}<div class="cardhead">{old_head}\n{ind}  {tail_h}',
            f'{ind}<div class="cardhead"><div></div>{reps}\n{ind}  '
            + tail_h[:-len("</div>")] + f'<div>centre {D} language</div></div>',
            f"report extras: centre/language header ({tag})")

    # The axis row under each grid is spacers plus one bar scale, so it needs as many
    # cells as the grid has columns: the current-K row carried five spacers against eight
    # columns, the K panel seven. Both go to eight, for nine columns.
    # The leading newline pins the indentation - without it the two-space form is a
    # substring of the eight-space one and the anchor matches both grids.
    cell = "<div></div>"
    for ind, n_old, tag in (("  ", 5, "cards"), ("        ", 7, "K panel")):
        sub(f'\n{ind}<div class="cardaxis">{cell * n_old}',
            # derived, like the grid width above: the axis row is spacers plus one bar
            # scale, and the columns are 1 index + KROW_REPS + 3 views + 2. A hardcoded 8
            # was right for three representations and silently wrong for four.
            f'\n{ind}<div class="cardaxis">${{"<div></div>".repeat(KROW_REPS.length + 5)}}',
            f"report extras: centre/language axis spacer ({tag})")
    for tail, cid, ind, tag in (
        ('${RUN.cluster_patients[String(k)]} patients${\n'
         '            top ? " · " + esc(top[0]) + " " + (100 * top[1] / (tot || 1)).toFixed(0)'
         ' + "%" : ""}</div>\n        </div>', "k", "        ", "cards"),
        ('${(st.cluster_patients || {})[String(c)] || 0} patients${\n'
         '                top ? " · " + esc(top[0]) + " " + (100 * top[1] / (tot || 1)).toFixed(0)'
         ' + "%" : ""}</div>\n            </div>', "c", "            ", "K panel"),
    ):
        sub(tail, tail + f"\n{ind}${{centreLangCell({cid})}}",
            f"report extras: centre/language column ({tag})")

    # the anatomy track stays under each cluster's patient composition, in that cell
    # the two row builders name the cluster differently - `k` in the cards, `c` in the
    # K panel - so each patch passes its own variable rather than binding a shared name
    for anchor, cid, tag in (
        (("        <div><div class=\"sbtrack\">${stackbar(items, tot, 15, barMax)}</div>\n"
          "          <div class=\"sbcap\">${tot} samples"), "k", "cards"),
        (("            <div><div class=\"sbtrack\">${stackbar(items, tot, 15, kBarMax)}</div>\n"
          "              <div class=\"sbcap\">${tot} samples"), "c", "K panel"),
    ):
        head, cap = anchor.split("\n")
        pad = " " * (len(cap) - len(cap.lstrip()))
        sub(anchor,
            head + "\n" + pad + "${regionTrack(" + cid + ")}\n" + cap,
            f"report extras: region track ({tag})")

    left = re.findall(r"\b(covShots|covSpin|densSpin|covStats|covMax)\b", s)
    if left:
        raise SystemExit(f"coverage report variables still referenced: {sorted(set(left))}")
    s, n_roi = add_roi_blocks(s)          # the ROI balloons (2026-12-08)
    n_patch += n_roi
    return s, n_patch


# ── ROI BALLOONS (2026-12-08, Lora: "shapes that hover in the air like balloons but have higher transparency as
# you go away from the center"; the shape = the ROI's own surface patch; "build the balloons on the live
# three-view page"). The blocks below go into every visualizer page (the cohort pages are this page with another
# bundle, patched the same way); add_roi_blocks() places them. Data: outputs/250_recon/fsaverage/activity_viz/
# rois.json + roi_fill_{lh,rh}_u8.bin + roi_layer_{lh,rh}_u8.bin, written by make_roi_fill.py from
# functions/lf_anatomy.ROI_LABELS (her 13 ROIs, the grouping of the Desikan-Killiany labels).
ROI_CSS = r"""  /* the ROI balloons' chips (2026-12-08) */
  #ui2 .roichips { display:grid; grid-template-columns:repeat(2, 1fr); gap:3px; margin-top:4px; }
  #ui2 .roichips button { display:flex; align-items:center; gap:6px; padding:3px 6px; font:inherit; font-size:11px;
    text-align:left; background:#15161b; color:var(--muted); border:1px solid #2a2d35; border-radius:6px; cursor:pointer; }
  #ui2 .roichips button .sw { width:10px; height:10px; border-radius:3px; flex:none; }
  #ui2 .roichips button.off { opacity:.38; }
"""
ROI_HTML = r"""    <div class="u2g" id="u2roiwrap"><div class="u2t">ROI balloons <span class="u2sub">key b</span></div>
      <div class="segs"><button type="button" id="u2roiBtn" title="the 13 ROIs as translucent patches lifted off the cortex, strongest at each ROI's centre (key b)">ROIs</button></div>
      <div class="roichips" id="u2roichips"></div>
      <div class="cohort" id="u2roinote">off; the 13 ROIs of the region figure, lifted off the cortex (key b)</div>
    </div>
"""
ROI_JS = r"""// ── ROI BALLOONS (2026-12-08, Lora: "shapes that hover in the air like balloons but have higher transparency
// as you go away from the center"; the shape = the ROI's own surface patch). Her 13 ROIs - the grouping of the
// Desikan-Killiany labels in functions/lf_anatomy.ROI_LABELS, written per fsaverage vertex by make_roi_fill.py -
// as translucent patches lifted ROI_LIFT mm off the cortex. The fade: each vertex carries its ring (0 inner, 1
// middle, 2 outer, by Mahalanobis distance from its ROI's centre) and the three rings are three meshes per
// hemisphere at falling opacity, since Niivue's alpha is per mesh. The lateral views show one hemisphere's
// patches, the top view both, as the contacts; the single view both. The contacts are re-added after the
// patches, so they stay on top. Key b.
const ROI = { on:false, data:null, off:new Set(), meshes:{ lh:[], rh:[] } };
const ROI_LIFT = 1.5, ROI_ALPHA = [0.55, 0.32, 0.14];
async function roiLoad() {
  if (ROI.data) return true;
  try {
    const u8 = async u => new Uint8Array(await (await fetch(u, { cache: "no-store" })).arrayBuffer());
    const rois = await (await fetch(FSAVG + "activity_viz/rois.json", { cache: "no-store" })).json();
    const fill = {}, layer = {};
    for (const h of ["lh", "rh"]) {
      fill[h] = await u8(FSAVG + `activity_viz/roi_fill_${h}_u8.bin`);
      layer[h] = await u8(FSAVG + `activity_viz/roi_layer_${h}_u8.bin`);
    }
    ROI.data = { rois: Object.values(rois.regions).sort((a, b) => a.id - b.id), fill, layer };
    return true;
  } catch (e) { console.error("ROI balloons:", e); return false; }
}
function roiDrop() {
  for (const h of ["lh", "rh"]) {
    for (const m of ROI.meshes[h]) if (nv.meshes.includes(m)) { try { nv.removeMesh(m); } catch (e) {} }
    ROI.meshes[h] = [];
  }
}
// one hemisphere's three rings as three meshes. A triangle is in a ROI when its three vertices are, and in the
// ring of its outermost vertex, so the rings tile the patch without gaps; vertices are shared within a ring.
function roiBuild(h) {
  const hm = hemis[h] && hemis[h].mesh;
  if (!hm || !ROI.data) return [];
  const pts = hm.pts, tris = hm.tris, fill = ROI.data.fill[h], layer = ROI.data.layer[h], n = pts.length / 3;
  if (fill.length !== n) { console.warn(`ROI balloons: ${fill.length} ids for ${n} vertices`); return []; }
  const col = {};
  for (const r of ROI.data.rois) if (!ROI.off.has(r.id)) col[r.id] = r.colour;
  let cx = 0, cy = 0, cz = 0;                 // lifted away from the hemisphere's centroid, as region_overlays.js does
  for (let k = 0; k < pts.length; k += 3) { cx += pts[k]; cy += pts[k + 1]; cz += pts[k + 2]; }
  cx /= n; cy /= n; cz /= n;
  const sets = ROI_ALPHA.map(() => ({ p: [], t: [], c: [], at: new Int32Array(n).fill(-1) }));
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t], b = tris[t + 1], c = tris[t + 2], id = fill[a];
    if (!id || fill[b] !== id || fill[c] !== id || !col[id]) continue;
    const S = sets[Math.max(layer[a], layer[b], layer[c])], rgb = col[id];
    for (const i of [a, b, c]) {
      if (S.at[i] < 0) {
        const o = i * 3, x = pts[o], y = pts[o + 1], z = pts[o + 2];
        const dx = x - cx, dy = y - cy, dz = z - cz, s = ROI_LIFT / (Math.hypot(dx, dy, dz) || 1);
        S.at[i] = S.p.length / 3;
        S.p.push(x + dx * s, y + dy * s, z + dz * s); S.c.push(rgb[0], rgb[1], rgb[2], 255);
      }
      S.t.push(S.at[i]);
    }
  }
  const out = [];
  sets.forEach((S, k) => {
    if (S.p.length) out.push(new NVMesh(new Float32Array(S.p), new Uint32Array(S.t), `roi_${h}_${k}`,
                                        new Uint8Array(S.c), ROI_ALPHA[k], true, nv.gl));
  });
  return out;
}
function roiApply() {
  roiDrop();
  if (ROI.on && ROI.data)
    for (const h of ["lh", "rh"]) { ROI.meshes[h] = roiBuild(h); for (const m of ROI.meshes[h]) nv.addMesh(m); }
  const bt = $("u2roiBtn"); if (bt) bt.classList.toggle("on", ROI.on);
  roiChips();
  try { updateElectrodes(); } catch (e) { try { nv.drawScene(); } catch (e2) {} }   // the contacts back on top
}
function roiChips() {
  const box = $("u2roichips"), note = $("u2roinote");
  if (!box || !ROI.data) return;
  box.innerHTML = ROI.data.rois.map(r =>
    `<button type="button" data-roi="${r.id}" class="${ROI.off.has(r.id) ? "off" : ""}" title="click: this ROI on or off">` +
    `<span class="sw" style="background:${u2CSS(r.colour)}"></span>${r.id} ${u2esc(r.name)}</button>`).join("");
  box.querySelectorAll("button").forEach(b => b.onclick = () => {
    const id = Number(b.dataset.roi);
    if (ROI.off.has(id)) ROI.off.delete(id); else ROI.off.add(id);
    if (ROI.on) roiApply(); else roiToggle();
  });
  if (note) note.textContent = ROI.on
    ? `${ROI.data.rois.length - ROI.off.size} of ${ROI.data.rois.length} ROIs drawn: three rings per ROI, strongest at its centre; the lateral views show their own side`
    : "off; the 13 ROIs of the region figure, lifted off the cortex (key b)";
}
async function roiToggle() {
  if (!ROI.on && !(await roiLoad())) return;
  ROI.on = !ROI.on;
  roiApply();
}
// a surface swap (pial / inflated, glass) empties the scene: the patches go back onto the new meshes
const roiLoadSurface = loadSurface;
loadSurface = async function (...args) { const r = await roiLoadSurface(...args); if (ROI.on) roiApply(); return r; };

"""
ROI_WIRE = r"""  const roiBtn = $("u2roiBtn"); if (roiBtn) roiBtn.onclick = roiToggle;   // the ROI balloons (2026-12-08)
  roiLoad().then(ok => { if (ok) roiChips(); });                            // the chips, once the table is fetched
"""
ROI_KEY = r"""  } else if (e.key === "b") {
    roiToggle();
"""
ROI_VIEW = r"""    for (const h of ["lh", "rh"]) for (const m of ROI.meshes[h]) m.visible = (v.hemi === "both" || h === v.hemi);   // the ROI balloons follow the side
"""
ROI_CLOSE = r"""  for (const h of ["lh", "rh"]) for (const m of ROI.meshes[h]) m.visible = true;
"""
ROI_ANCHORS = [   # (anchor, block, where): the block goes before or after the anchor, which must occur once
    ("  #u2views { position:fixed;", ROI_CSS, "before"),
    ('    <div class="u2g" id="u2btns"></div>`;', ROI_HTML, "before"),
    ("// ── THE TOUR (2026-12-03", ROI_JS, "before"),
    ("  u2vBuild();                                 // the three live views' canvases\n", ROI_WIRE, "after"),
    ('  } else if (e.key === "r") {', ROI_KEY, "before"),
    ("    for (const [h, ms] of Object.entries(U2V.meshes)) for (const m of ms) m.visible = (h === v.hemi);\n", ROI_VIEW, "after"),
    ('  for (const h of ["lh", "rh"]) { const m = hemis[h] && hemis[h].mesh; if (m) m.visible = true; }\n', ROI_CLOSE, "after"),
]


def add_roi_blocks(s: str):
    """The ROI balloon blocks into a visualizer page (this one or a cohort page); returns (html, n_patches)."""
    nl = "\r\n" if "\r\n" in s else "\n"
    assert "const ROI = {" not in s, "the ROI blocks are already in this page"
    for anchor, block, where in ROI_ANCHORS:
        a, b = anchor.replace("\n", nl), block.replace("\n", nl)
        c = s.count(a)
        if c != 1:
            raise SystemExit(f"ROI anchor matches {c} times, not once:\n{anchor[:100]}")
        s = s.replace(a, b + a if where == "before" else a + b)
    return s, len(ROI_ANCHORS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html-only", action="store_true")
    ap.add_argument("--json-only", action="store_true")
    a = ap.parse_args()
    if not SRC.exists():
        raise SystemExit(f"no {SRC}")
    if not MANIFEST.exists():
        raise SystemExit(f"no {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    if not a.html_only:
        order = compute_order(manifest)
        ORDER_JSON.write_text(json.dumps(order, indent=1), encoding="utf-8")
        n_cuts = sum(len(v) for v in order["runs"].values())
        print(f"  {len(order['runs'])} runs, {n_cuts} cuts ordered -> {ORDER_JSON.name}")
        for x in order["skipped"]:
            print(f"  skipped  {x}")
    else:
        order = json.loads(ORDER_JSON.read_text(encoding="utf-8"))

    if not a.json_only:
        html, n = build_html(order)
        DST.write_text(html, encoding="utf-8")
        back = DST.read_text(encoding="utf-8")
        if back != html:
            raise SystemExit("read-back differs from what was written")
        print(f"  {n} patches -> {DST.name}  ({len(SRC.read_text(encoding='utf-8')):,} -> "
              f"{len(html):,} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
