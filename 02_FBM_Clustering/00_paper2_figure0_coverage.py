#!/usr/bin/env python3
"""
00_paper2_figure0_coverage.py - FIG 0, the task and the cohort, in two figures.

    python 00_paper2_figure0_coverage.py                      both figures
    python 00_paper2_figure0_coverage.py --k 8 --feature-set concat_hg

THE PAPER'S FIG 0 (FIG0_cohort.png), the paper's Figure 1 (redrawn 2026-10-30)
    ONE panel. Over each condition's block, its trial: the stimulus screen over the
    stimulus half and the "?" response cue over the response half. Under it one row
    per exemplar - where it sits on its own hemisphere, and its three conditions
    concatenated on the warped time axis every later figure uses, framed in its
    type's colour - with nothing written beside the rows. The exemplars are named in
    EXEMPLARS below; the caption records each one's coordinates, gate margins and
    whether it is in the analysed cohort. The bottom cube carries the % of trial axis.
    Under the rows (2026-11-01), the electrodes the gate kept, on the brain, each in its
    patient's colour; the ones it rejected are only in the supplement's panel B.

THE SUPPLEMENT (FIG0_cohort_supplement.png)
    A   electrodes per patient: the total the gate SAW (hatched) and the number that
        came THROUGH it (solid), each patient in the colour FIG 1 draws it in
    B   the same electrodes on the brain, kept in the patient's colour, rejected grey
    C   of the kept electrodes, the ones with a LanA value (solid) against all kept
    D   the same on the brain: with a LanA value in orange, without one in grey
    E   an electrode that JUST passed the gate, and F one that JUST failed - on the
        same shaft where such a pair exists - with the counted bins outlined and the
        count that decided it
    The paper version (--paper) is A and B only: C and D went on 2026-10-27 (every kept
    electrode has a LanA value), E and F on 2026-11-01 (Lora).

WHAT 'TOTAL' MEANS. The electrodes the gate actually saw: the ungated table for the
cohort's patients, minus what lf_concat removes BEFORE the gate - non-neural channels,
grid and microelectrode contacts, excluded patients - and minus electrodes missing a
condition. Those filters are IMPORTED from the pipeline, and the result is checked: the
total must split exactly into the cohort and the gate's rejects, or the figure stops.

THE GATE, read from the cache's own params.json rather than retyped. For each
electrode-condition ERSP (n_freq x n_time bins, dB re the pre-stimulus baseline), the
fraction of bins above thr_pos must reach min_prop_pos, OR the fraction below thr_neg
must reach min_prop_neg. An electrode is kept if ANY of its three conditions passes.

NO CAPTION IS DRAWN ON EITHER FIGURE - each gets <name>_caption.txt, plus
_exemplars.csv (paper) and _patients.csv / _examples.csv (supplement).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import json
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "functions"))


def _load(name, fname):
    """A module whose file name starts with a digit, loaded by path."""
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# The cohort, its patient colours, the brain scenes, the trial strip and the writers come
# from FIG 1; the atlas join from FIG 3. Nothing is reimplemented, so this figure cannot
# describe a different cohort, colour a patient differently, or draw a different brain
# from the figures that follow it.
P2 = _load("p2fig1", "00_Paper2_Figures.py")
F3 = _load("p2fig3", "00_paper2_figure3_lana.py")

import lf_concat as CC                                          # noqa: E402

CLUST, OUT = P2.CLUST, P2.OUT


def cohort_tag() -> str:
    """v6 from concat_source_v6 - which cohort this drawing of the cohort is."""
    m = re.search(r"_v(\d+)$", str(CC.DEFAULT_CONCAT_CACHE.name))
    return f"v{m.group(1)}" if m else str(CC.DEFAULT_CONCAT_CACHE.name)
INK, MUTED, GREY = P2.INK, P2.MUTED, P2.GREY
RED, GREEN, BLUE = P2.RED, P2.GREEN, P2.BLUE
ORANGE, PURPLE = "#e08214", "#5b2c83"
# the cohort cache lf_concat currently points at - the newest one built, not a
# literal version, so FIG 0 cannot go on describing the previous cohort after a
# rebuild (it is the figure whose whole subject is who the cohort is)
CACHE_DIR = CC.DEFAULT_CONCAT_CACHE
VLIM = 7.0          # the project's own ERSP colour scale, dB
FMAX = 400.0        # Hz, the top of the cube the gate counts over
FATES = ("kept", "failed the gate", "grid contact", "microelectrode",
         "non-neural channel", "missing a condition", "patient not in the cohort")

# THE ELECTRODES OF THE PAPER'S FIGURE 1 (Lora, 2026-10-30), top to bottom. One per type she
# kept - the type's most representative electrode in the main solution (15 bands, convex NMF,
# K = 7): the highest correlation with the type's mean among electrodes with a loading of at
# least 0.5 on it, PAT_3455 left out for its broadband burst - and two chosen by hand:
# PAT_5533 IPD3 for the audio-stimulus type (her choice; the clustering gives it no loading on
# that type: beta decrease 0.37, low-frequency rise 0.36, production 0.27) and a visual
# electrode, EL043 IOG7, which stands for no type and is framed grey. The response-period fall,
# low-frequency rise and sentence-stimulus types have no row (her decision). The frame colour is
# the type's colour in FIG 1 at K = 7; nothing is written beside the rows, the legend names them.
# The readings are descriptions of each cube (Claude, 2026-10-30), except the visual one (hers).
# A row whose patient is None is skipped with a note, so the figure still builds.
#   kind, patient, electrode, region, what it shows, frame colour
K_TYPES = 7
NOTYPE = "#7d848c"           # the frame of an electrode that stands for no type
EXEMPLARS = [
    ("c5 production", "EL033", "PHG_R12", "right middle temporal",
     "high gamma after the response cue in every condition, nothing to the stimulus",
     P2.cluster_col(5, K_TYPES)),
    ("c0 beta decrease", "PAT_1327", "CPG13", "left postcentral",
     "beta down through the trial, high gamma up after the response cue",
     P2.cluster_col(0, K_TYPES)),
    ("c2 broadband decrease", "PAT_3965", "had6", "right inferior temporal",
     "broadband power down during the stimulus and the response, most in sentences",
     P2.cluster_col(2, K_TYPES)),
    ("c1 audio-stimulus low-frequency", "PAT_5533", "IPD3", "right insula",
     "high gamma to the spoken stimulus, and after the cue in picture and sentences",
     P2.cluster_col(1, K_TYPES)),
    ("visual (no type)", "EL043", "IOG7", "inferior occipital gyrus",
     "responds to the picture and the written sentence, not to the sound", NOTYPE),
]


# ---- the gate ------------------------------------------------------------------
def gate_params():
    """The gate as the cache that applied it recorded it."""
    p = json.loads((CACHE_DIR / "params.json").read_text())
    return dict(thr_pos=float(p["thr_pos"]), min_pos=float(p["min_prop_pos"]),
                thr_neg=float(p["thr_neg"]), min_neg=float(p["min_prop_neg"]),
                noise_k=float(p.get("noise_k", 0.0)),          # 0 = fixed thresholds (schema 1 / 2)
                n_freq=int(p["n_freq"]), n_time=int(p["n_time"]),
                conds=list(p["conditions"]))


def shaft_of(e):
    """AHL10 -> AHL: the physical electrode, which is the unit a 'pair' lives on."""
    return re.sub(r"\d+$", "", P2.norm(e))


def load_gate(gp):
    """The UNGATED table, one row per electrode-condition, with the gate re-derived.

    margin = max(prop_pos / min_pos, prop_neg / min_neg), so margin >= 1 IS the pass
    rule and the two criteria become one number. It must reproduce the stored flag on
    every row, or the table and the rule have drifted apart and nothing below is safe.
    """
    t = pd.read_parquet(CACHE_DIR / "df_meta.parquet")
    t["margin"] = np.maximum(t.prop_above_pos / gp["min_pos"],
                             t.prop_below_neg / gp["min_neg"])
    if not ((t.margin >= 1.0) == t.high_activity.astype(bool)).all():
        raise SystemExit("the margin rule does not reproduce the stored high_activity "
                         "flag - the gate in params.json is not the one in the table")
    t["key"] = [f"{p}|{P2.norm(e)}" for p, e in zip(t.patient_id, t.electrode)]
    t["shaft"] = [f"{p}|{shaft_of(e)}" for p, e in zip(t.patient_id, t.electrode)]
    return t


def per_electrode(t):
    """One row per electrode: how many conditions it has, how many pass, and the best."""
    return (t.groupby(["patient_id", "electrode", "key", "shaft"])
             .agg(n_high=("high_activity", "sum"), ncond=("condition", "nunique"),
                  best=("margin", "max"))
             .reset_index())


def cohort_keys(d):
    return {f"{p}|{P2.norm(e)}" for p, e in zip(d["meta"].patient_id, d["meta"].electrode)}


def fate(g, d, gp):
    """Every electrode of the table, by what happened to it - the pipeline's own
    filters, applied in the order lf_concat applies them, then the gate."""
    from lf_concat import DEFAULT_EXCLUDE_PATIENTS
    from lf_dataset import is_grid_electrode, is_micro_electrode, is_non_neural_electrode
    keys = cohort_keys(d)
    pats = set(d["patient"])
    kept = g.key.isin(keys)
    grid = np.array([bool(is_grid_electrode(e, p)) for e, p in zip(g.electrode, g.patient_id)])
    micro = np.array([bool(is_micro_electrode(e, p)) for e, p in zip(g.electrode, g.patient_id)])
    nonn = np.array([bool(is_non_neural_electrode(e)) for e in g.electrode])
    excluded = g.patient_id.isin(set(DEFAULT_EXCLUDE_PATIENTS)) | ~g.patient_id.isin(pats)
    why = np.select(
        [kept, excluded, g.ncond < len(gp["conds"]), nonn, grid, micro, g.n_high == 0],
        ["kept", "patient not in the cohort", "missing a condition", "non-neural channel",
         "grid contact", "microelectrode", "failed the gate"], "UNEXPLAINED")
    g = g.copy()
    g["fate"] = why
    g["kept"] = kept
    if (why == "UNEXPLAINED").any():
        bad = g[why == "UNEXPLAINED"][["patient_id", "electrode"]].head(5)
        raise SystemExit("electrodes pass the gate, are not in the cohort, and no "
                         f"pipeline filter explains it:\n{bad.to_string(index=False)}")
    return g


def universe(g):
    """What the gate SAW: kept plus rejected-by-the-gate, nothing else."""
    u = g[g.fate.isin(["kept", "failed the gate"])].copy()
    if not (u[u.kept].n_high >= 1).all() or (u[~u.kept].n_high >= 1).any():
        raise SystemExit("the electrodes the gate saw do not split into the cohort and "
                         "the gate's rejects - the cohort was not gated this way")
    return u


def coords(keys):
    """fsaverage positions for any electrode keys, from the table FIG 1 uses."""
    co = pd.read_csv(P2.COORDS)
    co["key"] = [f"{p}|{P2.norm(n_)}" for p, n_ in zip(co["patient"], co["name"])]
    j = (pd.DataFrame({"key": list(keys)})
         .merge(co[["key", "x", "y", "z", "hemi"]].drop_duplicates("key"), on="key",
                how="left"))
    xyz = j[["x", "y", "z"]].to_numpy(float)
    hemi = j["hemi"].astype(object).to_numpy()
    miss = pd.isna(hemi) & np.isfinite(xyz[:, 0])
    hemi = np.where(miss, np.where(xyz[:, 0] < 0, "L", "R"), hemi)
    return xyz, hemi


def pick_examples(u):
    """The electrode just inside the gate and the one just outside it.

    Both come from what the gate saw with every condition present, so the gate is the
    only thing that separates them from their neighbours. Where the two can be found on
    the SAME shaft they are, closest pair first, because then nothing but the count
    differs between them.
    """
    inside, outside = u[u.kept], u[~u.kept]
    if outside.empty:
        raise SystemExit("no electrode failed the gate - nothing to show on the far side")
    ins, out = inside.nsmallest(60, "best"), outside.nlargest(60, "best")
    pairs = ins.merge(out, on="shaft", suffixes=("_in", "_out"))
    if len(pairs):
        pairs["gap"] = pairs.best_in - pairs.best_out
        p = pairs.sort_values(["gap", "best_in"]).iloc[0]
        a = inside[inside.key == p.key_in].iloc[0]
        b = outside[outside.key == p.key_out].iloc[0]
        how = "same shaft"
    else:
        a = inside.nsmallest(1, "best").iloc[0]
        b = outside.nlargest(1, "best").iloc[0]
        how = "different shafts - no pair straddles the line on one shaft"
    return a, b, how


# ---- rendering -----------------------------------------------------------------
def _fresh_scenes():
    """The scene cache keeps the electrode mask of the FIRST set it saw per view, so it
    is emptied whenever the electrode set changes."""
    for pl, _ in P2._PLOTTER.values():
        pl.close()
    P2._PLOTTER.clear()


def render_set(side, xyz, hemi, rgba, radius):
    """One view of one electrode set on FIG 1's brain scene."""
    pl, ok = P2._scene(side, dict(xyz=xyz, hemi=hemi), 1.30)
    actor = None
    if ok.sum():
        cloud = P2.pv.PolyData(xyz[ok])
        cloud["rgba"] = rgba[ok]
        cloud["r"] = radius[ok]
        g_ = cloud.glyph(orient=False, scale="r",
                         geom=P2.pv.Sphere(radius=1.0, theta_resolution=12,
                                           phi_resolution=12))
        actor = pl.add_mesh(g_, scalars="rgba", rgba=True)
    img = pl.screenshot(return_img=True, transparent_background=True)
    if actor is not None:
        pl.remove_actor(actor)
    return P2._crop_alpha(np.asarray(img)), int(ok.sum())


def _show(ax, img):
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


def panel_brains(axes, xyz, hemi, rgba, radius):
    """Left, from above, right; the count drawn under each. The colour key goes on the
    panel's label line, not on the image, where the frontal pole's spheres clip it."""
    _fresh_scenes()
    n = {}
    for ax, side, tag in zip(axes, ("L", "T", "R"), ("left", "from above", "right")):
        img, n[side] = render_set(side, xyz, hemi, rgba, radius)
        _show(ax, img)
        # the top view fills its axes to the bottom edge, so its count goes to the
        # top-left corner, which the brain's outline leaves free (2026-10-26)
        # on paper the top view's count hangs under its axes: the view fills the axes
        # top to bottom, and the larger label met the poles in either corner (2026-10-27)
        if side == "T" and P2.paper():
            y_, va_ = -0.015, "top"
        else:
            y_, va_ = (0.98, "top") if side == "T" else (0.02, "bottom")
        ax.text(0.02, y_, f"{tag}  {n[side]}", transform=ax.transAxes, ha="left",
                va=va_, fontsize=P2.fs(7.0), color=MUTED)
    return n


def rgba_of(colour, alpha=255):
    c = np.clip(255 * np.array(to_rgba(colour)[:3]), 0, 255).astype(np.uint8)
    return np.array([*c, alpha], np.uint8)


# ---- the concatenated ERSP ---------------------------------------------------------
def cube_of(t, patient, electrode, conds):
    """The three conditions of one electrode, side by side, plus the rows behind them."""
    rows = {c: t[(t.patient_id == patient) & (t.electrode == electrode)
                 & (t.condition == c)] for c in conds}
    for c, r in rows.items():
        if r.empty:
            raise SystemExit(f"{patient} {electrode}: no ERSP for '{c}'")
    rows = {c: r.iloc[0] for c, r in rows.items()}
    arrs = [np.load(rows[c].file_path) for c in conds]
    nf, nt = arrs[0].shape
    if any(a.shape != (nf, nt) for a in arrs):
        raise SystemExit(f"{patient} {electrode}: conditions differ in shape")
    return np.concatenate(arrs, axis=1), arrs, rows, nf, nt


def draw_cube(ax, A, conds, nf, yticks=None, ylabel=True):
    """The concatenated ERSP with the block boundaries and the GO cue dashed. `yticks` and
    `ylabel` let FIG 0 draw the bare rows of the paper's Figure 1 (2026-10-30)."""
    x = np.linspace(0, len(conds), A.shape[1])
    f = np.linspace(0, FMAX, nf)
    ax.pcolormesh(x, f, A, cmap=P2.ERSP_CMAP, vmin=-VLIM, vmax=VLIM, shading="auto",
                  rasterized=True)
    for b in range(len(conds)):
        ax.axvline(b + 0.5, color=INK, lw=P2.pw(0.8), ls=(0, (4, 3)))
        if b:
            ax.axvline(b, color=INK, lw=P2.pw(1.2))
    ax.set_xlim(0, len(conds)); ax.set_ylim(0, FMAX)
    ax.set_xticks([])
    if yticks is not None:
        ax.set_yticks(list(yticks))
    if ylabel:
        ax.set_ylabel("Hz", fontsize=P2.fs(7.6))
    ax.tick_params(labelsize=P2.fs(7), colors=MUTED, length=2)
    return x


# ---- panels: the paper -----------------------------------------------------------
# THE PAPER'S FIGURE 1 (Lora, 2026-10-30): ONE panel. Over each condition's block, that
# condition's trial - the stimulus screen over the stimulus half, the "?" response cue over
# the response half - and under it one row per exemplar: where it sits on its own hemisphere
# and its three conditions concatenated, the cube framed in its type's colour. Nothing is
# written beside the rows: the legend names them. The bottom cube has the % of trial axis;
# under the rows, the kept electrodes on the brain, coloured as in FIG S0 B (2026-11-01).
SENTENCE_EXAMPLE = "After every meal\nit's good to\nbrush your ..."   # the paradigm figure's example


def _SCREEN():
    """Type on the site's version (a 12.3-in canvas at screen size) is drawn 1.45 x larger;
    on paper fs() already scales it to the printed size."""
    return 1.0 if P2.paper() else 1.45


def _icon(ax, xc, w, y0, h):
    """A square icon area centred on xc, in the data units of a header drawn in blocks."""
    ia = ax.inset_axes([xc - w / 2, y0, w, h], transform=ax.transData)
    ia.set_xlim(0, 1); ia.set_ylim(0, 1)
    ia.set_aspect("equal", adjustable="box")
    ia.axis("off")
    return ia


def header_0(ax, conds):
    """Each condition's trial over its own block (x in blocks, the same x as the cubes):
    the stimulus screen over the stimulus half - the speaker with the fixation cross that
    stays on screen while the definition is spoken, the picture, the written sentence - and
    the "?" response cue over the response half; the condition's name above the screens,
    "stimulus" / "response" under them."""
    from matplotlib.patches import FancyBboxPatch
    n = len(conds)
    ax.set_xlim(0, n); ax.set_ylim(0, 1)
    ax.axis("off")
    for b, cond in enumerate(conds):
        ax.text(b + 0.5, 0.98, P2.COND_LABEL[cond], ha="center", va="top",
                fontsize=P2.fs(8.6 * _SCREEN()), color=INK)
        for k_, (x0, x1) in enumerate(((b + 0.05, b + 0.45), (b + 0.55, b + 0.95))):
            ax.add_patch(FancyBboxPatch((x0, 0.24), x1 - x0, 0.48,
                                        boxstyle="round,pad=0,rounding_size=0.025",
                                        fc="white", ec=GREY, lw=P2.pw(0.8)))
            xc = (x0 + x1) / 2
            if k_ == 1:
                ax.text(xc, 0.48, "?", ha="center", va="center", fontsize=P2.fs(11 * _SCREEN()),
                        color=INK, fontweight="bold")
            elif cond == "audio":
                P2.icon_audio(_icon(ax, xc - 0.04, 0.15, 0.31, 0.34))
                ax.text(xc + 0.09, 0.48, "+", ha="center", va="center",
                        fontsize=P2.fs(8.5 * _SCREEN()), color=INK)
            elif cond == "picture":
                P2.icon_picture(_icon(ax, xc, 0.34, 0.25, 0.47))
            else:
                ax.text(xc, 0.48, SENTENCE_EXAMPLE, ha="center", va="center",
                        fontsize=P2.fs(5.0 * _SCREEN()), color=INK, linespacing=1.1)
        for k_, word in enumerate(("stimulus", "response")):
            ax.text(b + 0.25 + 0.5 * k_, 0.10, word, ha="center", va="center",
                    fontsize=P2.fs(6.4 * _SCREEN()), color=MUTED)


def panel_exemplar(axB, axC, t, ex, gp, keys, first, last=False):
    """One electrode: alone on the lateral view of its own hemisphere in its colour, and its
    three conditions concatenated, the cube framed in the same colour. Nothing is written
    beside it; `first` puts the one "Hz" over the top row, `last` the % of trial axis under
    the bottom one (FIG 2's ticks: 0 and 50 per condition, 100 at the end)."""
    kind, patient, electrode, region, reading, col = ex
    conds = gp["conds"]
    A, arrs, rows, nf, nt = cube_of(t, patient, electrode, conds)
    key = f"{patient}|{P2.norm(electrode)}"
    xyz, hemi = coords([key])
    if not np.isfinite(xyz[0, 0]):
        raise SystemExit(f"{patient} {electrode}: no fsaverage coordinate, cannot place it")
    side = str(hemi[0])
    _fresh_scenes()
    img, _ = render_set(side, xyz, hemi, rgba_of(col)[None, :],
                        np.array([P2.BG_RADIUS * 3.2]))
    _show(axB, img)
    draw_cube(axC, A, conds, nf, yticks=[0, FMAX], ylabel=False)
    if first:
        axC.text(-0.01, 1.03, "Hz", transform=axC.transAxes, ha="right", va="bottom",
                 fontsize=P2.fs(6.6 * _SCREEN()), color=MUTED)
    if last:
        nb = len(conds)
        axC.set_xticks([b + f for b in range(nb) for f in (0.0, 0.5)] + [nb])
        axC.set_xticklabels(["0", "50"] * nb + ["100"], fontsize=P2.fs(6.4 * _SCREEN()))
        axC.set_xlabel("% of trial", fontsize=P2.fs(6.6 * _SCREEN()), color=MUTED,
                       labelpad=P2.pw(1.5))
    for s_ in axC.spines.values():
        s_.set_color(col); s_.set_linewidth(P2.pw(1.4))
    return dict(kind=kind, patient=patient, electrode=electrode, region=region,
                reading=reading, hemi=side, x=float(xyz[0, 0]), y=float(xyz[0, 1]),
                z=float(xyz[0, 2]), in_cohort=key in keys,
                **{f"margin_{c}": round(float(rows[c].margin), 3) for c in conds},
                peak_dB=round(float(np.nanmax(A)), 2))


def figure_0_paper(t, u, d, gp):
    t0 = time.time()
    keys = cohort_keys(d)
    exs = [e for e in EXEMPLARS if e[1] is not None]
    for e in EXEMPLARS:
        if e[1] is None:
            print(f"    NOTE no electrode chosen yet for the {e[0]} exemplar - skipped")
    n_ex = max(len(exs), 1)
    pap = P2.paper()
    W = P2.canvas(12.3)
    # inches, top to bottom (Lora, 2026-11-01): the title strip, the header and exemplar
    # rows - each row 1.15 in, the cubes ending at 0.86 of the width, so they are narrower
    # and taller than the 10-30 draft's (they were "too stretched out") - the bottom cube's
    # % of trial axis, the key line and the brain row with the top view's count under it
    top_in = 0.15 if pap else 0.75
    row_in, axis_in, key_in, brain_in, foot_in = 1.15, 0.62, 0.34, 2.25, 0.28
    rows_in = row_in * (1.25 + n_ex) / (1 + n_ex) * ((1 + n_ex) + 0.22 * n_ex)
    H = top_in + rows_in + axis_in + key_in + brain_in + foot_in
    fig = plt.figure(figsize=(W, H), dpi=190)
    gs = GridSpec(1 + n_ex, 2, figure=fig, height_ratios=[1.25] + [1.0] * n_ex,
                  width_ratios=[0.205, 1.0], hspace=0.22, wspace=0.03,
                  left=0.035, right=0.86, top=1.0 - top_in / H,
                  bottom=1.0 - (top_in + rows_in) / H)
    gb = GridSpec(1, 3, figure=fig, wspace=0.03, left=0.035, right=0.965,
                  top=(brain_in + foot_in) / H, bottom=foot_in / H)
    if not pap:
        fig.suptitle(f"FIG 0   ·   the task, through one electrode per type   ·   the gate kept "
                     f"{int(u.kept.sum())} of {len(u)} electrodes in {d['n_patients']} patients",
                     x=0.035, y=1.0 - 0.25 / H, ha="left", fontsize=P2.fs(15.5), color=INK)
    header_0(fig.add_subplot(gs[0, 1]), gp["conds"])
    rows_out, cubes = [], []
    for i, ex in enumerate(exs):
        axB, axC = fig.add_subplot(gs[1 + i, 0]), fig.add_subplot(gs[1 + i, 1])
        rows_out.append(panel_exemplar(axB, axC, t, ex, gp, keys, i == 0, i == len(exs) - 1))
        cubes.append(axC)
        print(f"    {ex[0]:<34} {ex[1]} {ex[2]}  "
              f"{'in cohort' if rows_out[-1]['in_cohort'] else 'NOT in cohort'}")

    # one colour bar for the cubes, in the right margin, over the lower rows
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    if cubes:
        p0, p1 = cubes[0].get_position(), cubes[-1].get_position()
        cax = fig.add_axes([p1.x1 + 0.012, p1.y0, 0.009, (p0.y1 - p1.y0) * 0.45])
        cb = fig.colorbar(ScalarMappable(norm=Normalize(-VLIM, VLIM), cmap=P2.ERSP_CMAP),
                          cax=cax, ticks=[-VLIM, 0, VLIM])
        cb.set_label("dB", fontsize=P2.fs(7.0), color=MUTED, labelpad=P2.pw(1))
        cb.ax.tick_params(labelsize=P2.fs(6.4), colors=MUTED, length=2)
        cb.outline.set_visible(False)

    # the kept electrodes on the brain (Lora, 2026-11-01), each in its patient's colour as
    # FIG S0 B draws them; the rejected ones are left to S0 B ("remove entirely the
    # ungated (gray) electrodes from the figure 1")
    pcol = P2.patient_colours(d)
    k_ = u[u.kept]
    uxyz, uhemi = coords(k_.key.to_list())
    rgba_u = np.array([rgba_of(pcol[p]) for p in k_.patient_id], np.uint8)
    rad_u = np.full(len(k_), P2.BG_RADIUS * 1.25)
    axG = [fig.add_subplot(gb[0, i]) for i in range(3)]
    nG = panel_brains(axG, uxyz, uhemi, rgba_u, rad_u)
    fig.text(0.5, (brain_in + foot_in + key_in * 0.45) / H,
             f"the {len(k_)} electrodes that passed the gate, each patient its colour",
             ha="center", va="center", fontsize=P2.fs(7.4 * _SCREEN()), color=INK)
    n_noxyz = int((~np.isfinite(uxyz[:, 0])).sum())

    od = P2.paper_dir(OUT)
    od.mkdir(parents=True, exist_ok=True)
    # FIG 0 is the COHORT, not a run: it is drawn from the concat cache and is the
    # same at every K and for every algorithm. So it carries the cache version.
    p = od / f"FIG0_cohort_{cohort_tag()}.png"
    P2.stamp(fig, extra=f"{len(d['X'])} electrodes, {d['n_patients']} patients")
    P2.save_png(fig, p, dpi=P2.out_dpi(190), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    ex_df = pd.DataFrame(rows_out)
    P2.save_text(ex_df.to_csv(index=False), p.with_name(p.stem + "_exemplars.csv"))
    caption_paper(p.with_name(p.stem + "_caption.txt"), d, gp, u, ex_df, nG, n_noxyz)
    print(f"  {time.time()-t0:.0f}s  -> {p.name}")
    return p


# ---- panels: the supplement -------------------------------------------------------
def panel_bars(ax, order, total, part, pcol, ylabel):
    """Hatched = the total, solid = the part, labelled part/total in the patient's
    colour - the reference style. Same x for every bars panel of the figure."""
    x = np.arange(len(order))
    top = float(max(total)) * 1.18
    for i, p in enumerate(order):
        col = pcol[p]
        ax.bar(i, total[i], width=0.78, facecolor=to_rgba(col, 0.18), edgecolor=col,
               hatch="///", lw=P2.pw(0.9))
        ax.bar(i, part[i], width=0.78, color=col, lw=P2.pw(0))
        if part[i] == 0:
            ax.text(i, total[i] + top * 0.012, f"0/{total[i]}", ha="center", va="bottom",
                    fontsize=P2.fs(5.0) if P2.paper() else P2.fs(6.6), color=RED, fontweight="bold")
        else:
            ax.text(i, total[i] + top * 0.012, f"{part[i]}/{total[i]}", ha="center",
                    va="bottom", fontsize=P2.fs(5.0) if P2.paper() else P2.fs(6.6), color=col)
    ax.set_ylabel(ylabel, fontsize=P2.fs(8.6))
    ax.set_ylim(0, top)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=P2.fs(7.0))
    ax.tick_params(labelsize=P2.fs(7.4), colors=MUTED, length=2)
    ax.spines[["top", "right"]].set_visible(False)


def panel_example(axS, ax, t, row, gp, passed):
    """One electrode at the gate's line: its conditions side by side, the bins the
    criterion counts OUTLINED (solid above thr_pos, dotted below thr_neg), and under
    each block the count against the count it needed."""
    conds = gp["conds"]
    A, arrs, rows, nf, nt = cube_of(t, row.patient_id, row.electrode, conds)
    x = draw_cube(ax, A, conds, nf)
    f = np.linspace(0, FMAX, nf)
    need_p, need_n = round(gp["min_pos"] * nf * nt), round(gp["min_neg"] * nf * nt)
    detail = []
    for b, c in enumerate(conds):
        xs, a = x[b * nt:(b + 1) * nt], arrs[b]
        r = rows[c]
        # the thresholds the cache applied to THIS row: since schema 3 (2026-09-23) they
        # scale with the row's split-half noise (thr_pos_used / thr_neg_used); older caches
        # carry no such column and used the fixed values
        thr_p = float(getattr(r, "thr_pos_used", gp["thr_pos"]))
        thr_n = float(getattr(r, "thr_neg_used", gp["thr_neg"]))
        ax.contour(xs, f, (a > thr_p).astype(float), levels=[0.5],
                   colors=[INK], linewidths=P2.pw(0.5))
        if (a < thr_n).any():
            ax.contour(xs, f, (a < thr_n).astype(float), levels=[0.5],
                       colors=[INK], linewidths=P2.pw(0.5), linestyles="dotted")
        n_pos = round(float(r.prop_above_pos) * nf * nt)
        n_neg = round(float(r.prop_below_neg) * nf * nt)
        ok = bool(r.high_activity)
        txt_ = (f"{n_pos} above, {n_neg} below" if P2.paper() else
                f"above {thr_p:+.1f} dB   {n_pos} of {need_p} bins\n"
                f"below {thr_n:+.1f} dB   {n_neg} of {need_n}")
        ax.text(b + 0.5, -0.04, txt_,
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=P2.fs(6.9), color=GREEN if ok else MUTED, linespacing=1.4,
                fontweight="bold" if ok else "normal")
        detail.append(dict(condition=c, bins_pos=n_pos, need_pos=need_p,
                           bins_neg=n_neg, need_neg=need_n, passes=ok,
                           margin=float(r.margin), thr_pos=thr_p, thr_neg=thr_n))
    col = GREEN if passed else RED
    for s_ in ax.spines.values():
        s_.set_color(col); s_.set_linewidth(1.6)
    P2.trial_strip(axS, dict(conds=conds))

    best = max(detail, key=lambda q: q["margin"])
    by_pos = best["bins_pos"] / need_p >= best["bins_neg"] / need_n
    n, need = (best["bins_pos"], need_p) if by_pos else (best["bins_neg"], need_n)
    thr = f"{best['thr_pos']:+.1f}" if by_pos else f"{best['thr_neg']:+.1f}"
    who = f"{row.patient_id} · {row.electrode}"
    if P2.paper():
        verdict = (f"{'KEPT' if passed else 'DISCARDED'}  ·  {who}  ·  {n} bins "
                   f"{'above' if by_pos else 'below'} {thr} dB, {need} needed")
    elif passed:
        over = n - need
        verdict = (f"KEPT  ·  {who}  ·  {best['condition']}: {n} bins "
                   f"{'above' if by_pos else 'below'} {thr} dB, "
                   + (f"exactly the {need} needed" if over == 0
                      else f"{over} over the {need} needed"))
    else:
        verdict = (f"DISCARDED  ·  {who}  ·  best is {best['condition']}: {n} bins "
                   f"{'above' if by_pos else 'below'} {thr} dB, {need - n} short of {need}")
    return dict(who=who, patient=row.patient_id, electrode=row.electrode,
                verdict=verdict, detail=detail, n_bins=nf * nt)


def figure_0_supplement(t, g, u, d, gp):
    t0 = time.time()
    pcol = P2.patient_colours(d)
    a, b, how = pick_examples(u)
    counts = g.fate.value_counts()
    print("  " + "   ".join(f"{f_} {int(counts.get(f_, 0))}" for f_ in FATES))
    print(f"  at the line: {a.patient_id} {a.electrode} (margin {a.best:.4f}) vs "
          f"{b.patient_id} {b.electrode} ({b.best:.4f}) - {how}")

    order = sorted(set(d["patient"]))
    tot = u.groupby("patient_id").size().reindex(order).fillna(0).astype(int).to_numpy()
    kep = u[u.kept].groupby("patient_id").size().reindex(order).fillna(0).astype(int).to_numpy()
    pats = pd.Series(d["patient"])
    lan = pats[np.asarray(d["has"])].value_counts().reindex(order).fillna(0).astype(int).to_numpy()
    if not (kep == pats.value_counts().reindex(order).fillna(0).to_numpy()).all():
        raise SystemExit("the kept count per patient differs from the cohort's")
    tab = pd.DataFrame(dict(patient=order, n_total=tot, n_gated=kep, n_lana=lan,
                            gate_rate=(kep / np.maximum(tot, 1)).round(4),
                            lana_coverage=(lan / np.maximum(kep, 1)).round(4)))

    uxyz, uhemi = coords(u.key.to_list())
    u_kept = u.kept.to_numpy()
    grey = rgba_of(P2.BG, 150)
    rgba_u = np.array([rgba_of(pcol[p]) if kp else grey
                       for p, kp in zip(u.patient_id, u_kept)], np.uint8)
    rad_u = np.where(u_kept, P2.BG_RADIUS * 1.25, P2.BG_RADIUS * 0.95)
    has = np.asarray(d["has"])
    rgba_c = np.where(has[:, None], rgba_of(ORANGE), grey).astype(np.uint8)
    rad_c = np.where(has, P2.BG_RADIUS * 1.25, P2.BG_RADIUS * 0.95)

    pap = P2.paper()
    if pap:
        # two rows, A and B (Lora, 2026-11-01): the screen version's C and D repeat A and
        # B now that every kept electrode has a LanA value (2026-10-27), and its E and F,
        # the two electrodes at the gate's line, stay on the screen version only
        fig = plt.figure(figsize=(P2.canvas(17.6), 6.7), dpi=190)
        gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.55],
                      hspace=0.59, left=0.055, right=0.945, top=0.921, bottom=0.069)
    else:
        fig = plt.figure(figsize=(17.6, 21.0), dpi=190)
        gs = GridSpec(6, 1, figure=fig, height_ratios=[1.0, 1.55, 0.95, 1.55, 1.15, 1.15],
                      hspace=0.60, left=0.055, right=0.945, top=0.940, bottom=0.028)
        fig.suptitle(f"FIG S0   ·   the cohort, per patient   ·   the gate saw {len(u)} "
                     f"electrodes in {len(order)} patients and kept {int(u_kept.sum())}   ·   "
                     f"{int(has.sum())} of those have a LanA value",
                     x=0.055, y=0.982, ha="left", fontsize=P2.fs(15.5), color=INK)
        fig.text(0.055, 0.964,
                 "What the responsiveness gate saw and what it kept, where those electrodes "
                 "are, how much of them the language atlas can see, and what the gate is "
                 "actually deciding at the line.  Each patient keeps the colour FIG 1 draws "
                 "it in.", fontsize=P2.fs(9.8), color=MUTED, va="top")

    axA = fig.add_subplot(gs[0])
    panel_bars(axA, order, tot, kep, pcol,
               "electrodes" if pap else "electrodes: seen (hatched), kept (solid)")
    cB = GridSpecFromSubplotSpec(1, 3, gs[1], wspace=0.03)
    axB = [fig.add_subplot(cB[0, i]) for i in range(3)]
    nB = panel_brains(axB, uxyz, uhemi, rgba_u, rad_u)
    keyB = "" if pap else "kept: the patient's colour   ·   rejected by the gate: grey"
    if pap:
        axC = axD = None
        nD, keyD, cells_ = None, "", ()
    else:
        axC = fig.add_subplot(gs[2])
        panel_bars(axC, order, kep, lan, pcol, "kept electrodes: all (hatched), with LanA")
        cD = GridSpecFromSubplotSpec(1, 3, gs[3], wspace=0.03)
        axD = [fig.add_subplot(cD[0, i]) for i in range(3)]
        nD = panel_brains(axD, d["xyz"], d["hemi"], rgba_c, rad_c)
        keyD = "kept, with a LanA value: orange   ·   without one: grey"
        cells_ = (("E", a, True, gs[4]), ("F", b, False, gs[5]))

    ex = {}
    for tag, row, ok, cell in cells_:
        # the strip's 'stimulus' / 'response' words hang below its axis: the gap under it
        # has to hold them, or they land on the ERSP's top edge (2026-10-26)
        c_ = GridSpecFromSubplotSpec(2, 1, cell, height_ratios=[0.26, 1.0], hspace=0.18)
        axS, axE = fig.add_subplot(c_[0]), fig.add_subplot(c_[1])
        ex[tag] = (axS, axE, panel_example(axS, axE, t, row, gp, ok))

    if ex:                                  # the examples' dB scale; none on paper
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        pE, pF = ex["E"][1].get_position(), ex["F"][1].get_position()
        cax = fig.add_axes([0.958, pF.y0, 0.010, pE.y1 - pF.y0])
        cb = fig.colorbar(ScalarMappable(norm=Normalize(-VLIM, VLIM), cmap=P2.ERSP_CMAP), cax=cax)
        cb.set_label("dB re baseline", fontsize=P2.fs(7.6), color=MUTED)
        cb.ax.tick_params(labelsize=P2.fs(6.8), colors=MUTED, length=2)
        cb.outline.set_visible(False)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    if pap:
        rows_lab = (
            (axA, "A   per patient: seen by the gate (hatched), kept (solid)", "", INK, False),
            (axB[0], "B   the same electrodes on the brain", keyB, MUTED, False))
    else:
        rows_lab = (
            (axA, "A  ·  electrodes the gate saw, and kept, per patient", "", INK, False),
            (axB[0], "B  ·  the same electrodes on the brain", keyB, MUTED, False),
            (axC, "C  ·  of the kept electrodes, those with a LanA value", "", INK, False),
            (axD[0], "D  ·  the same on the brain", keyD, MUTED, False),
            (ex["E"][0], "E  ·  just through the gate, and why", ex["E"][2]["verdict"],
             GREEN, True),
            (ex["F"][0], "F  ·  just not, and why", ex["F"][2]["verdict"], RED, True))
    for ax, label, right, col, bold in rows_lab:
        top = inv.transform((0, ax.get_tightbbox(r).y1))[1]
        fig.text(0.055, top + 0.004, label, fontsize=P2.fs(10.4), color=INK, va="bottom")
        if right:
            fig.text(0.945, top + 0.004, right, fontsize=P2.fs(9.2) if bold else P2.fs(8.8), color=col,
                     va="bottom", ha="right", fontweight="bold" if bold else "normal")

    od = P2.paper_dir(OUT)
    od.mkdir(parents=True, exist_ok=True)
    p = od / f"FIG0_cohort_supplement_{cohort_tag()}.png"
    P2.stamp(fig, extra=f"{len(d['X'])} electrodes, {d['n_patients']} patients")
    P2.save_png(fig, p, dpi=P2.out_dpi(190), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    P2.save_text(tab.to_csv(index=False), p.with_name(p.stem + "_patients.csv"))
    if ex:
        exrows = [dict(side=side, patient=e["patient"], electrode=e["electrode"], **q)
                  for side, e in (("kept", ex["E"][2]), ("discarded", ex["F"][2]))
                  for q in e["detail"]]
        P2.save_text(pd.DataFrame(exrows).to_csv(index=False),
                     p.with_name(p.stem + "_examples.csv"))
    n_noxyz = dict(kept=int((~np.isfinite(uxyz[:, 0]) & u_kept).sum()),
                   rejected=int((~np.isfinite(uxyz[:, 0]) & ~u_kept).sum()))
    caption_supplement(p.with_name(p.stem + "_caption.txt"), d, gp, tab, counts, u, nB,
                       nD, n_noxyz, ex["E"][2] if ex else None,
                       ex["F"][2] if ex else None, how)
    print(f"  {time.time()-t0:.0f}s  -> {p.name}")
    return p


# ---- the captions ------------------------------------------------------------------
def _gate_lines(A, gp, u, n_in):
    nb = gp["n_freq"] * gp["n_time"]
    A("THE GATE, as the cache that applied it recorded it")
    A("-" * 100)
    A(f"For each electrode-condition ERSP - {gp['n_freq']} frequencies x {gp['n_time']} "
      f"time-normalised bins = {nb} bins,")
    A(f"0-{FMAX:.0f} Hz, dB re the pre-stimulus baseline - the electrode-condition passes if")
    A(f"  at least {100*gp['min_pos']:g}% of bins are above {gp['thr_pos']:+.1f} dB "
      f"({round(gp['min_pos']*nb)} bins), OR")
    A(f"  at least {100*gp['min_neg']:g}% of bins are below {gp['thr_neg']:+.1f} dB "
      f"({round(gp['min_neg']*nb)} bins).")
    if gp.get("noise_k"):
        A(f"Since cache schema 3 (2026-09-23) a bin counts as above only beyond max({gp['thr_pos']:+.1f} dB, "
          f"{gp['noise_k']:g} x noise) and as below only beyond min({gp['thr_neg']:+.1f} dB, -{gp['noise_k']:g} x noise),")
        A("noise = sd(half1 - half2) / 2 of that electrode-condition (the trial average's own noise, ~1/sqrt(N)).")
        A("The per-row thresholds are the cache's thr_pos_used / thr_neg_used; the example panels draw those.")
    A("An electrode is KEPT if any of its three conditions passes. The rule counts bins")
    A("over a threshold across the whole cube: it is not a high-gamma measure and it is")
    A("not a test of whether the response repeats. Re-derived from the stored proportions,")
    A(f"it reproduces the stored flag on every row; all {n_in} cohort electrodes come out kept.")
    A("")


def caption_paper(path, d, gp, u, ex_df, nG, n_noxyz):
    L = []
    A = L.append
    A("FIG 0   ·   the task, through one electrode per type   (the paper's Figure 1)")
    A("=" * 100)
    A("")
    A("THE TASK")
    A("-" * 100)
    A("Three naming conditions: a spoken definition (audio), a picture, a written sentence to")
    A("complete (sentences). Each trial is fixation, stimulus, then a response cue (\"?\") and the")
    A("spoken answer. The time axis is WARPED, not clock time: stimulus and response each occupy")
    A("half a block (proportions 0, 0.5, 0.5), the response cue falls at mid-block (dashed), and")
    A("the fixation screen contributes no bins - the baseline every dB value is expressed against")
    A("comes from it. This is the axis every centroid and every cube in the paper is drawn on;")
    A("under the bottom cube it is labelled as FIG 2 labels it, % of trial per condition: 0 and")
    A("50 in each block, 100 at the end.")
    A("")
    A("THE HEADER - each condition's trial over its own block")
    A("-" * 100)
    A("Over each condition's block, its stimulus screen over the stimulus half and the \"?\"")
    A("response cue over the response half: the speaker with the fixation cross that stays on")
    A("screen while the definition is spoken, the picture, the written sentence. The fixation")
    A("screen before the stimulus has no bins on this axis and is not drawn. The picture is the")
    A(f"paradigm figure's own drawing ({P2.STIM_PICTURE_PNG.name} in paper_figures/assets/); the")
    A("sentence is the paradigm figure's example.")
    A("")
    A("THE ROWS - one electrode per type, and one visual electrode")
    A("-" * 100)
    A("Each type's row is its most representative electrode in the main solution (15 bands,")
    A("convex NMF, K = 7): the highest correlation with the type's mean among electrodes with a")
    A("loading of at least 0.5 on it, PAT_3455 left out for its broadband burst. Two are chosen")
    A("by hand: PAT_5533 IPD3 for the audio-stimulus type, which the clustering itself gives no")
    A("loading on that type (beta decrease 0.37, low-frequency increase 0.36, response broadband increase 0.27), and")
    A("a visual electrode, EL043 IOG7, which stands for no type and is framed grey. The")
    A("response-period decrease, low-frequency increase and sentence-stimulus types have no row.")
    A("Each row: the electrode alone on the lateral view of its own hemisphere, in its colour,")
    A("and its three conditions concatenated, 0-400 Hz, on the project's +-7 dB scale, framed")
    A("in the same colour. Nothing is written beside the rows; top to bottom they are:")
    A("")
    for r_ in ex_df.itertuples():
        A(f"  {r_.kind:<34} {r_.patient} {r_.electrode}  {r_.region}  "
          f"({r_.hemi}, x {r_.x:.0f}  y {r_.y:.0f}  z {r_.z:.0f})")
        A(f"  {'':<34} {r_.reading}")
        A(f"  {'':<34} gate margin  "
          + "  ".join(f"{c} {getattr(r_, 'margin_' + c):.2f}" for c in gp["conds"])
          + f"   (>= 1 passes)   peak {r_.peak_dB:+.1f} dB   "
          + ("in the analysed cohort" if r_.in_cohort else
             "NOT IN THE ANALYSED COHORT - removed before the gate"))
        A("")
    A("THE BRAINS UNDER THE ROWS - the electrodes the gate kept (2026-11-01)")
    A("-" * 100)
    A("Left, from above (anterior up, left on the left), right: every electrode that passed")
    A("the gate, in its patient's colour (FIG S0's colours). The electrodes it rejected are not")
    A("drawn here; FIG S0 B draws them, grey, beside these.")
    A(f"  gate passed {int(u.kept.sum())} of the {len(u)} it saw")
    A(f"  drawn   left {nG['L']}   from above {nG['T']}   right {nG['R']}")
    A(f"  without fsaverage coordinates, so not drawn: {n_noxyz}")
    A("")
    _gate_lines(A, gp, u, int(u.kept.sum()))
    A("PROVENANCE")
    A("-" * 100)
    A(f"  gate table      {CACHE_DIR.relative_to(ROOT).as_posix()}/df_meta.parquet")
    A(f"  gate params     {CACHE_DIR.relative_to(ROOT).as_posix()}/params.json")
    A(f"  coordinates     {P2.COORDS.relative_to(ROOT).as_posix()}")
    A("  exemplars       EXEMPLARS in 00_paper2_figure0_coverage.py")
    A(f"  built on        {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    A("")
    A("WHAT THIS FIGURE DOES NOT SHOW")
    A("-" * 100)
    A("  - Who the cohort is made of, patient by patient, and the electrodes the gate")
    A("    rejected: FIG S0 A and B.")
    A("  - Every type: three of the seven have no row.")
    A("  - Features below 30 Hz clearly: on a linear 0-400 Hz axis they are a thin strip at")
    A("    the bottom of each cube.")
    P2.save_text("\n".join(L) + "\n", path)


def caption_supplement(path, d, gp, tab, counts, u, nB, nD, n_noxyz, exE, exF, how):
    pap = P2.paper()                    # A and B only (2026-11-01): nD, exE, exF unused
    L = []
    A = L.append
    A("FIG S0   ·   the cohort, per patient")
    A("=" * 100)
    A("")
    _gate_lines(A, gp, u, int(u.kept.sum()))
    A("WHAT 'TOTAL' MEANS, AND WHAT HAPPENED TO EVERY ELECTRODE IN THE TABLE")
    A("-" * 100)
    A("The total in A is what the gate SAW: the ungated table for the cohort's patients,")
    A("minus what lf_concat removes before the gate - non-neural channels, grid and")
    A("microelectrode contacts, excluded patients - and minus electrodes missing a")
    A("condition, which the gate never sees whole. Those filters are the pipeline's own,")
    A("imported, and the total splits exactly into the cohort and the gate's rejects:")
    for f_ in FATES:
        A(f"  {f_:<28} {int(counts.get(f_, 0)):>5}")
    A(f"  {'seen by the gate (A)':<28} {len(u):>5}   = kept + failed the gate")
    A("")
    A("PANEL A - electrodes the gate saw, and kept, per patient")
    A("-" * 100)
    A(f"  {len(tab)} patients in id order. Hatched = seen, solid = kept, label kept/seen.")
    A(f"  seen {int(tab.n_total.sum())}   kept {int(tab.n_gated.sum())} "
      f"({100*tab.n_gated.sum()/tab.n_total.sum():.1f}%)")
    hi, lo = tab.loc[tab.gate_rate.idxmax()], tab.loc[tab.gate_rate.idxmin()]
    A(f"  highest pass rate   {hi.patient}  {int(hi.n_gated)}/{int(hi.n_total)} "
      f"({100*hi.gate_rate:.0f}%)")
    A(f"  lowest              {lo.patient}  {int(lo.n_gated)}/{int(lo.n_total)} "
      f"({100*lo.gate_rate:.0f}%)")
    A("")
    A("PANEL B - the same electrodes on the brain")
    A("-" * 100)
    A("Left, from above (anterior up, left on the left), right. Kept electrodes in the")
    A("patient's colour at full size; rejected ones smaller, grey, and lighter.")
    A(f"  drawn   left {nB['L']}   from above {nB['T']}   right {nB['R']}")
    A(f"  without fsaverage coordinates, so not drawn: {n_noxyz['kept']} kept, "
      f"{n_noxyz['rejected']} rejected")
    A("")
    if not pap:
        A("PANEL C - of the kept electrodes, those with a LanA value")
        A("-" * 100)
        A(f"  {int(tab.n_lana.sum())} of {int(tab.n_gated.sum())} "
          f"({100*tab.n_lana.sum()/tab.n_gated.sum():.1f}%). Hatched = kept, solid = with a "
          f"value, label with/kept.")
        none = tab[tab.n_lana == 0]
        if len(none):
            A(f"  no value at all   {', '.join(none.patient)} - the atlas run predates "
              f"{'them' if len(none) > 1 else 'it'}; FIG 3 excludes every one of "
              f"{'their' if len(none) > 1 else 'its'} electrodes.")
        thin = tab[(tab.n_lana > 0) & (tab.lana_coverage < 0.7)]
        if len(thin):
            A("  below 70%         " + ", ".join(f"{p} ({100*c:.0f}%)" for p, c in
                                                 zip(thin.patient, thin.lana_coverage)))
        A("")
        A("PANEL D - the same on the brain")
        A("-" * 100)
        A("Kept electrodes only: orange with a LanA value, grey without.")
        A(f"  drawn   left {nD['L']}   from above {nD['T']}   right {nD['R']}")
        A("")
    else:
        A("PER PATIENT - the numbers behind A, with each patient's LanA coverage (FIG 3)")
        A("-" * 100)
    A("  patient        seen   kept   with LanA   pass rate   LanA coverage")
    for r_ in tab.itertuples():
        A(f"  {r_.patient:<12} {r_.n_total:>5}  {r_.n_gated:>5}   {r_.n_lana:>9}   "
          f"{100*r_.gate_rate:>8.1f}%   {100*r_.lana_coverage:>10.1f}%")
    A("")
    if not pap:
        A("PANELS E and F - at the line")
        A("-" * 100)
        A("Three conditions side by side on the warped axis every later figure uses (GO cue")
        A("at the middle of each block, no fixation bins). Outlines are the bins the criterion")
        A("counts: solid above the positive threshold, dotted below the negative one. Under")
        A("each block, the count against the count it needed; the block that passes is bold.")
        A("")
        A(f"  E  {exE['verdict']}")
        A(f"  F  {exF['verdict']}")
        A(f"  chosen as: {how}. Of the {int((~u.kept).sum())} electrodes the gate rejected, F")
        A("  is the one that came closest.")
        for tag, e in (("E", exE), ("F", exF)):
            A(f"  {tag}  {e['who']}")
            for q in e["detail"]:
                A(f"     {q['condition']:<9} above: {q['bins_pos']:>5} of {q['need_pos']}   "
                  f"below: {q['bins_neg']:>5} of {q['need_neg']}   "
                  f"{'PASSES' if q['passes'] else 'no'}")
        A("")
    A("PROVENANCE")
    A("-" * 100)
    A(f"  cohort          the cnmf run's labels.csv - the electrode set is the same at every K")
    A(f"  gate table      {CACHE_DIR.relative_to(ROOT).as_posix()}/df_meta.parquet")
    A(f"  gate params     {CACHE_DIR.relative_to(ROOT).as_posix()}/params.json")
    A("  filters         lf_dataset.is_non_neural_electrode / is_grid_electrode /")
    A("                  is_micro_electrode, lf_concat.DEFAULT_EXCLUDE_PATIENTS")
    A(f"  coordinates     {P2.COORDS.relative_to(ROOT).as_posix()}")
    A(f"  atlas           {d['lana_src']}")
    A(f"  built on        {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    A("")
    A("WHAT THIS FIGURE DOES NOT SHOW")
    A("-" * 100)
    if pap:
        A("  - Whether the gate is the RIGHT gate, or what it decides at its line: the screen")
        A("    version's E and F draw the two electrodes either side of it.")
        A("  - Electrodes with no fsaverage coordinates are counted in A and absent from B.")
    else:
        A("  - Whether the gate is the RIGHT gate. E and F show that at the line the kept and")
        A("    the discarded look alike and one bin in tens of thousands decides it; whether a")
        A("    reliability criterion should replace it is a separate analysis.")
        A("  - Electrodes with no fsaverage coordinates are counted in A and C and absent from")
        A("    B and D.")
    P2.save_text("\n".join(L) + "\n", path)


# ---- main --------------------------------------------------------------------------
def prepare(fset, k):
    gp = gate_params()
    d = F3.load(fset, k)                       # the cohort, with P_lana joined
    t = load_gate(gp)
    g = fate(per_electrode(t), d, gp)
    u = universe(g)
    return gp, d, t, g, u


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-set", default="concat_hg")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--only", choices=["paper", "supplement"], default=None)
    ap.add_argument("--paper", action="store_true",
                    help="draw for the page (174 mm, printed font sizes, no prose or stamp; "
                         "PNG under paper_figures/paper/)")
    a = ap.parse_args()
    if a.paper:
        os.environ["PAPER2_PAPER"] = "1"
    print(f"=== FIGURE 0 ===  cohort of {a.feature_set} at K={a.k}")
    gp, d, t, g, u = prepare(a.feature_set, a.k)
    if a.only in (None, "paper"):
        print("  the paper's FIG 0 ...")
        figure_0_paper(t, u, d, gp)
    if a.only in (None, "supplement"):
        print("  the supplement, FIG S0 ...")
        figure_0_supplement(t, g, u, d, gp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
