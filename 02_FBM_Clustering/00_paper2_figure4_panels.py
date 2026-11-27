#!/usr/bin/env python3
"""
00_paper2_figure4_panels.py - FIG 4, drawn from the tables 00_paper2_figure4_correspondence.py
already wrote. No permutations, no fitting: two seconds, so the layout can be argued with.

    python 00_paper2_figure4_panels.py
    python 00_paper2_figure4_panels.py --k 8 --weighting weighted --raw-jaccard

THE NUMBER ON THE FIGURE IS CHANCE-CORRECTED, and that is what makes the six panels
comparable. A Jaccard's chance level depends on the two cluster sizes - two clusters of
340 electrodes overlap by 0.09 for nothing, two of 130 by 0.055 - so a raw 0.45 against
a raw 0.28 is partly a statement about sizes. Each pair already has its own permutation
mean J0, so the figure plots

    adjusted overlap = (J - J0) / (1 - J0)

which is 0 at chance and 1 at identity for every pair whatever its size, the same
construction the adjusted Rand index uses. Raw Jaccards stay in the CSV and in the
caption, and --raw-jaccard draws them instead.

FOUR PANELS, ONE CLAIM EACH.

    A   the six correspondence matrices, drawn identically so they can be read against
        each other. BOTH axes are reordered by match rank - rows in the order the greedy
        matching took the pairs, which is descending correlation, and columns following
        their partners - so the diagonal decays from top-left and a cell's position says
        how strong its pairing was. The cost, stated because the previous version bought
        the opposite: a row no longer means the same cluster across panels, so panels are
        compared by reading the printed ids rather than by position. Colour is the
        centroid correlation that made the match; the number is the adjusted overlap
        that tests it. The two are independent, which is the whole design.

        Each panel's title also carries the DIAGONAL SHARE: line the two solutions up by
        the matching, count the electrodes that land on the diagonal of the contingency
        table, and divide by all of them. This is the one-to-one matching accuracy of the
        two solutions - purity with the bijection enforced - and it is quoted against
        random bijections of the same two clusterings (1000 draws by default; the count
        is in the summary table), which land about 1/K
        of the mass on the diagonal. That null re-pairs but does not re-cluster, so it
        says how much of the diagonal the ALIGNMENT earned, not whether the two solutions
        agree more than arbitrary partitions would. The per-pair nulls answer the latter.

    B   adjusted overlap against match rank. The greedy order is meant to decay, and
        where it reaches 0 is where the two solutions stop agreeing.

    C   the headline: algorithms agree with each other more than representations do.

    D   which convex-NMF-on-HFA cluster survives which comparison. A dark row is a
        cluster everything else also found; a pale row is a cluster only this one found.

ONE-PATIENT CLUSTERS ARE MARKED, not silently dropped. A cluster held by a single
patient cannot be moved by the within-patient permutation, so its sd is zero and its z
undefined - the test working, not failing.

EVERY p IS THE NORMAL TAIL OF ITS z (Lora, 2026-10-30). The correspondence script writes
both the permutation p, (1 + draws >= J) / (1 + n), which cannot go below 1 / (n + 1),
and z = (J - J0) / sd0 against the same null. The boxes, the counts in C and the caption
use p = P(Z >= z) under a standard normal; the permutation p stays in the table as
p_plain_perm / p_within_perm, and the diagonal share's as diag_p_perm. A within-patient
null with sd 0 has no z, so that pair has no within-patient p (as before, it is not above
that null). At K = 7 this moves no box; at K = 8 and 10 it moves three borderline ones.

THE PAPER VERSION (--paper, Lora, 2026-10-30) keeps panels A and C only, and draws the two
kinds of comparison in grey - dark for algorithms, light for feature sets - so the figure
prints in one colour. B and D stay in the working figure.

WRITES  outputs/paper_figures/FIG4_K08.png and FIG4_K08_caption.txt
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "functions"))
import lf_runs as LR                     # noqa: E402
import importlib.util
# the labels and the algorithm set of the correspondence script, so the titles follow
# whatever it wrote (it moved to concat_bands15 / bands5 / bands2 / hfa on 2026-10-19)
_spec = importlib.util.spec_from_file_location("f4", ROOT / "00_paper2_figure4_correspondence.py")
F4 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(F4)

# the shared module, for paper mode (fs / pw / paper_dir / out_dpi; 2026-10-27)
_p2spec = importlib.util.spec_from_file_location("p2_shared", ROOT / "00_Paper2_Figures.py")
P2 = importlib.util.module_from_spec(_p2spec)
_p2spec.loader.exec_module(P2)

OUT = ROOT / "outputs" / "clustering" / "paper_figures"
INK, MUTED, GREY, PALE = "#1b1b1b", "#6b6b6b", "#b9b9b9", "#ededed"
ALGO_C, FEAT_C = "#1f5f8b", "#a4501f"     # axis A, axis B

# comparison name -> (label of side 1, label of side 2); filled by load() from the summary
# table, so a renamed or added feature set needs no edit here. Was a hardcoded map on
# the retired sets (concat_hg / bands5z / rawds) until 2026-10-21, which left the v17
# tables unmatched and the figure empty.
TITLE = {}
REF_FSET = [None]                        # the feature set axis A is run on (side 1 of every cnmf pair)


def pair_labels(s):
    """(a, b) for one summary row: method names on axis A, feature-set names on axis B."""
    if str(s.axis).startswith("A"):
        return (F4.METHOD_LABEL.get(s.method_1, s.method_1), F4.METHOD_LABEL.get(s.method_2, s.method_2))
    return (F4.FS_LABEL.get(s.feature_set_1, s.feature_set_1), F4.FS_LABEL.get(s.feature_set_2, s.feature_set_2))


def adjust(j, j0):
    """(J - J0) / (1 - J0): 0 at chance, 1 at identity, comparable across sizes."""
    return (j - j0) / np.maximum(1.0 - j0, 1e-9)


def patient_share(method, fset, k):
    """Largest share of any one patient in each cluster of a run's K = k partition."""
    try:
        rd = LR.newest_run(method, fset)
        lab = pd.read_csv(rd / "cluster_labels_by_k.csv")[f"k_{k}"].to_numpy()
        pid = pd.read_csv(rd / "labels.csv", usecols=["patient_id"]).patient_id.to_numpy()
    except Exception:
        return None
    out = np.zeros(k)
    for c in range(k):
        m = lab == c
        if m.any():
            out[c] = pd.Series(pid[m]).value_counts().iloc[0] / m.sum()
    return out


def load(k, weighting, raw):
    # the analysis writes its tables with the run id in the name, so this takes the
    # NEWEST set rather than a name it would have to be told
    cands = sorted(OUT.glob(f"FIG4_matched_K{k:02d}_run*.csv"))
    if not cands:
        cands = sorted(OUT.glob(f"FIG4_matched_K{k:02d}.csv"))
    if not cands:
        raise SystemExit(f"no FIG4_matched_K{k:02d}*.csv in {OUT} - run "
                         "00_paper2_figure4_correspondence.py first")
    tag = cands[-1].stem[len("FIG4_matched_"):]
    matched = pd.read_csv(OUT / f"FIG4_matched_{tag}.csv")
    matched = matched[matched.weighting == weighting].copy()
    matched["value"] = (matched.overlap if raw
                        else adjust(matched.overlap, matched.null_plain_mean))
    # p FROM z (2026-10-30, see the docstring): the permutation p is kept as *_perm
    for col in ("plain", "within"):
        matched[f"p_{col}_perm"] = matched[f"p_{col}"]
        matched[f"p_{col}"] = norm.sf(matched[f"z_{col}"].astype(float))
    summary = pd.read_csv(OUT / f"FIG4_summary_{tag}.csv")
    # axis A (algorithms) first, then axis B (feature sets), each in the order written
    is_a = summary.axis.astype(str).str.startswith("A")
    summary = pd.concat([summary[is_a], summary[~is_a]], ignore_index=True)
    # the counts the caption quotes, recounted from the same p as the boxes
    for i, s in summary.iterrows():
        g = matched[matched.comparison == s.comparison]
        summary.loc[i, f"n_sig_plain_{weighting}"] = int((g.p_plain < .05).sum())
        summary.loc[i, f"n_sig_within_{weighting}"] = int((g.p_within < .05).sum())
    if "diag_z" in summary.columns:
        summary["diag_p_perm"] = summary.diag_p
        summary["diag_p"] = norm.sf(summary.diag_z.astype(float))
    TITLE.clear()
    for _, s in summary.iterrows():
        TITLE[s.comparison] = pair_labels(s)
    REF_FSET[0] = str(summary[is_a].feature_set_1.iloc[0]) if is_a.any() else str(summary.feature_set_1.iloc[0])
    mats = {}
    for name in summary.comparison:
        d = pd.read_csv(OUT / f"FIG4_corr_{name}_{tag}.csv")
        M = np.full((d.cluster_1.max() + 1, d.cluster_2.max() + 1), np.nan)
        M[d.cluster_1, d.cluster_2] = d.r_centred
        mats[name] = M
    return matched, summary, mats, tag


# ---- panels -------------------------------------------------------------------
def panel_matrix(ax, M, rows, share1, share2, name, first_col, diag=None):
    k1, k2 = M.shape
    # BOTH axes follow the match rank: rows in the order the pairs were taken (which is
    # descending correlation), columns follow their partners. The diagonal then decays
    # from top-left, so a number's position says how strong its pairing was.
    rows = rows.sort_values("rank")
    r_ord = [int(r.cluster_1) for _, r in rows.iterrows()]
    c_ord = [int(r.cluster_2) for _, r in rows.iterrows()]
    r_ord += [i for i in range(k1) if i not in r_ord]
    cols = c_ord + [j for j in range(k2) if j not in c_ord]
    M = M[np.ix_(r_ord, cols)]
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")

    # THE BOX CARRIES SIGNIFICANCE, the number carries the size of the agreement.
    # Asterisks beside a two-decimal number do not fit in a cell this small, and a line
    # weight is read faster across six panels than a run of stars.
    for pos, (_, r) in enumerate(rows.iterrows()):
        i = pos                       # rows are now in match order, so the pair is (pos, pos)
        both = (r.p_plain < 0.05) and (r.p_within < 0.05)
        plain = (r.p_plain < 0.05) and not both
        st = (dict(lw=P2.pw(1.7), ls="-", edgecolor=INK) if both else
              dict(lw=P2.pw(1.2), ls=(0, (2.4, 1.4)), edgecolor=INK) if plain else
              dict(lw=P2.pw(0.8), ls="-", edgecolor=GREY))
        ax.add_patch(plt.Rectangle((pos - .5, i - .5), 1, 1, fill=False, **st))
        ax.text(pos, i, f"{r.value:.2f}".lstrip("0") or "0", ha="center", va="center",
                fontsize=P2.fs(6.0), color="white" if abs(M[pos, pos]) > .55 else INK)
    if len(cols) > len(c_ord):
        ax.axvline(len(c_ord) - .5, color=INK, lw=P2.pw(0.9), ls=(0, (3, 2)))

    a, b = TITLE[name]
    ttl = f"{a}  vs  {b}"
    if diag is not None and np.isfinite(diag[0]):
        ttl += (f"\ndiag {diag[0]:.2f}  ·  random {diag[1]:.2f}" if P2.paper() else
                f"\ndiagonal {diag[0]:.2f}   ·   random pairings {diag[1]:.2f}")
    ax.set_title(ttl, fontsize=P2.fs(9.0), color=INK, pad=P2.pw(4), linespacing=1.4)
    ax.set_xticks(range(k2)); ax.set_xticklabels([str(c) for c in cols], fontsize=P2.fs(5.8))
    ax.set_yticks(range(k1)); ax.set_yticklabels([str(i) for i in r_ord], fontsize=P2.fs(5.8))
    ax.tick_params(length=1.8, colors=MUTED, pad=P2.pw(1.5))
    ax.set_xlabel(f"{b} cluster", fontsize=P2.fs(7.2), color=MUTED, labelpad=P2.pw(1.5))
    if first_col:
        ax.set_ylabel(f"{a} cluster", fontsize=P2.fs(7.2), color=MUTED, labelpad=P2.pw(1.5))
    for sp in ax.spines.values():
        sp.set_color(GREY)
    for pos, i in enumerate(r_ord):
        if share1 is not None and share1[i] > 0.5:
            ax.plot(-0.78, pos, "o", ms=P2.pw(2.5), color=INK, clip_on=False)
    for pos, j in enumerate(cols):
        if share2 is not None and share2[j] > 0.5:
            ax.plot(pos, -0.78, "o", ms=P2.pw(2.5), color=INK, clip_on=False)
    return im


# one style per comparison inside each colour family, so the three blue and the three
# orange lines can be told apart: shade x line style x marker (2026-10-26; until then
# all six were "-o" in two colours and the legend showed six identical handles)
RANK_STYLES = [dict(ls="-", marker="o", shade=0.0),
               dict(ls=(0, (4, 1.6)), marker="s", shade=0.42),
               dict(ls=(0, (1.3, 1.3)), marker="^", shade=-0.32)]


def _shade(colour, f):
    """f > 0 lightens the colour towards white, f < 0 darkens it towards black."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(colour)
    if f >= 0:
        return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)
    return (r * (1 + f), g * (1 + f), b * (1 + f))


def panel_rank(ax, matched, summary, ylab):
    seen = {"A": 0, "B": 0}
    for name in summary.comparison:
        g = matched[matched.comparison == name].sort_values("rank")
        fam = "A" if g.axis.iloc[0].startswith("A") else "B"
        st = RANK_STYLES[seen[fam] % len(RANK_STYLES)]
        seen[fam] += 1
        a, b = TITLE[name]
        ax.plot(g["rank"], g.value, ls=st["ls"], marker=st["marker"], ms=P2.pw(3.8), lw=P2.pw(1.45),
                color=_shade(ALGO_C if fam == "A" else FEAT_C, st["shade"]), alpha=.95,
                markeredgecolor="white", markeredgewidth=0.5, label=f"{a} vs {b}")
    ax.axhline(0, color=GREY, lw=P2.pw(1.0), zorder=0)
    ax.text(1.0, 0.012, "chance", fontsize=P2.fs(6.8), color=MUTED, va="bottom", ha="left")
    ax.set_xlabel("match rank" if P2.paper() else
                  "match rank   (greedy, by centroid correlation)", fontsize=P2.fs(8), color=MUTED)
    ax.set_ylabel(ylab, fontsize=P2.fs(8), color=MUTED)
    ax.set_xticks(range(1, int(matched["rank"].max()) + 1))
    ax.tick_params(labelsize=P2.fs(7), colors=MUTED, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    # above the axes, right half: inside the axes the legend covered the rank-3 peak
    if P2.paper():
        # under the axes in two columns: inside, the entries crossed the curves
        # at ranks 4 and 5 (2026-10-27)
        ax.legend(fontsize=P2.fs(6.0), frameon=False, loc="upper left", ncol=2, labelcolor=INK,
                  handlelength=2.2, labelspacing=0.3, columnspacing=1.6, borderaxespad=0.0,
                  bbox_to_anchor=(0.0, -0.21))
    else:
        ax.legend(fontsize=P2.fs(6.3), frameon=False, loc="lower right", ncol=2, labelcolor=INK,
                  handlelength=2.4, columnspacing=1.2, borderaxespad=0.0,
                  bbox_to_anchor=(1.0, 1.0))


def panel_summary(ax, matched, summary):
    ys, vals, cols, labs, nsig = [], [], [], [], []
    for i, name in enumerate(summary.comparison[::-1]):
        g = matched[matched.comparison == name]
        s = summary[summary.comparison == name].iloc[0]
        ys.append(i)
        vals.append(float(g.value.mean()))
        cols.append(ALGO_C if g.axis.iloc[0].startswith("A") else FEAT_C)
        a, b = TITLE[name]
        labs.append(f"{a} vs {b}")
        nsig.append(int(((g.p_plain < .05) & (g.p_within < .05)).sum()))
    ax.barh(ys, vals, color=cols, height=.52, alpha=.9)
    for y, v, n, lb in zip(ys, vals, nsig, labs):
        ax.text(v + .008, y, f"{n}/{len(g)}", va="center", fontsize=P2.fs(6.6), color=MUTED)
        ax.text(0.004, y + .40, lb, va="bottom", ha="left",
                fontsize=P2.fs(6.0) if P2.paper() else P2.fs(7), color=INK)
    ax.set_yticks([]); ax.set_ylim(-0.7, len(ys) - 0.15)
    ax.set_xlabel("mean adjusted overlap", fontsize=P2.fs(8), color=MUTED)
    ax.tick_params(labelsize=P2.fs(7), colors=MUTED, length=2)
    ax.set_xlim(0, max(vals) * 1.22)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.set_title("agreement, all pairs", fontsize=P2.fs(8.8), color=INK, pad=P2.pw(5))
    if not P2.paper():
        ax.text(0.0, -0.62, "n/K = pairs clearing both nulls", fontsize=P2.fs(6.3),
                color=MUTED, ha="left", va="center")


def panel_left_out(ax, matched, summary, k):
    names = [s.comparison for _, s in summary.iterrows()
             if s.method_1 == "cnmf" and s.feature_set_1 == REF_FSET[0]]
    G = np.full((k, len(names)), np.nan)
    P = np.zeros((k, len(names)), bool)
    for c, name in enumerate(names):
        for _, r in matched[matched.comparison == name].iterrows():
            G[int(r.cluster_1), c] = r.value
            P[int(r.cluster_1), c] = (r.p_plain < .05) and (r.p_within < .05)
    im = ax.imshow(G, cmap="YlGnBu", vmin=0, vmax=np.nanmax(G), aspect="auto")
    for i in range(k):
        for c in range(len(names)):
            if np.isfinite(G[i, c]):
                ax.text(c, i, f"{G[i, c]:.2f}".lstrip("0"), ha="center", va="center",
                        fontsize=P2.fs(6.2),
                        color="white" if G[i, c] > .55 * np.nanmax(G) else INK)
            if P[i, c]:
                ax.plot(c + .37, i - .35, "o", ms=P2.pw(2.0), color=INK)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([TITLE[n][1] for n in names], fontsize=P2.fs(6.6), rotation=32, ha="right")
    ax.set_yticks(range(k)); ax.set_yticklabels([f"c{i}" for i in range(k)], fontsize=P2.fs(6.6))
    ax.tick_params(length=1.8, colors=MUTED, pad=P2.pw(1.5))
    for sp in ax.spines.values():
        sp.set_color(GREY)
    ax.set_title(f"every convex-NMF-on-{F4.FS_LABEL.get(REF_FSET[0], REF_FSET[0])} cluster,\nagainst everything else",
                 fontsize=P2.fs(8.8), color=INK, pad=P2.pw(5))
    return im


# ---- caption ------------------------------------------------------------------
def caption(matched, summary, k, weighting, onepat, raw, n_perm=None):
    # the per-pair nulls' draw count is not in the matched table: main() reads it from
    # the correspondence caption of the same run; failing that, the smallest p gives
    # it back (p = (c + 1) / (n + 1), so the smallest possible p is 1 / (n + 1))
    if n_perm is None:
        try:
            p_min = float(matched.get("p_plain_perm", matched.p_plain).min())
            n_perm = int(round(1.0 / p_min)) - 1 if p_min > 0 else None
        except Exception:
            n_perm = None
    draws = f"{n_perm} draws" if n_perm else "the recorded number of draws"
    n_bij = (int(summary.diag_n_draw.iloc[0]) if "diag_n_draw" in summary.columns
             else 1000)
    unit = ("raw Jaccard" if raw else
            "adjusted overlap (J - J0)/(1 - J0), 0 at chance and 1 at identity")
    L = [f"FIG 4  Cluster correspondence at K = {k} ({weighting} weighting).", "",
         "Clusters from two solutions are PAIRED by the correlation between their mean "
         f"{F4.FS_LABEL.get(F4.SPACE_FSET, F4.SPACE_FSET)} responses - each electrode z-scored across its own features "
         "first, and the mean across a solution's clusters removed - and the pairing is "
         "TESTED on the electrodes the paired clusters share. Nothing about a shape "
         "correlation forces two clusters to hold the same electrodes, so the overlap "
         "is evidence rather than a restatement of the matching.",
         "",
         "Every cluster is described in the same space whatever feature set produced "
         "it, so a clustering fitted on HFA and one fitted on 15 bands can be compared "
         "at all. The number on the figure is the " + unit + "; a Jaccard's chance "
         "level depends on the two cluster sizes, so raw Jaccards are not comparable "
         "between panels and adjusted ones are.",
         "",
         "A  Colour is the centroid correlation. BOTH axes follow the match rank - "
         "rows in the order the greedy matching took the pairs, columns following their "
         "partners - so the diagonal decays from top-left and a cell's position says "
         "how strong its pairing was; cluster ids are printed on both axes, because a "
         "row no longer means the same cluster across panels. The box says how that "
         "pair stands against the nulls: solid above both, dashed above the free null "
         f"only, grey not above chance ({draws}, cluster sizes kept, the matching "
         "redone in every draw; the second null permutes only within patient). Every p "
         "is the upper normal tail of z = (J - J0)/sd0, the pair's z-score against that "
         "null, rather than the permutation rank, which cannot go below 1/(n + 1). A dashed "
         "rule separates columns left unmatched.",
         "Each title also gives the DIAGONAL SHARE - the fraction of all electrodes "
         "lying on the matched diagonal of the contingency table of hard labels, which "
         "is the one-to-one matching accuracy of the two solutions - against random "
         f"bijections of the same two clusterings ({n_bij} draws, about 1/K by construction). "
         "That null re-pairs without re-clustering, so it measures how much of the "
         "diagonal the alignment earned; whether the two solutions agree more than "
         "arbitrary partitions would is what the per-pair nulls above test.",
         ("C  Mean adjusted overlap over all matched pairs of each comparison, with the "
          "number of pairs clearing both nulls; dark grey = two algorithms, light grey = "
          "two feature sets." if P2.paper() else
          "B  Adjusted overlap by match rank. C  Mean over all matched pairs, with the "
          f"number clearing both nulls. D  Each convex-NMF-on-{F4.FS_LABEL.get(REF_FSET[0], REF_FSET[0])} cluster against the "
          "comparisons it appears in; a dot marks a pair clearing both nulls."),
         ""]
    for _, s in summary.iterrows():
        a, b = TITLE[s.comparison]
        g = matched[matched.comparison == s.comparison]
        L.append(f"{a} vs {b}: matched r {s.r_matched_mean:+.2f} against "
                 f"{s.r_unmatched_mean:+.2f} for unmatched pairs; mean adjusted overlap "
                 f"{adjust(g.overlap, g.null_plain_mean).mean():.2f} (raw Jaccard "
                 f"{s[f'overlap_{weighting}_mean']:.2f}); "
                 f"{int(s[f'n_sig_plain_{weighting}'])} of {int(s.n_matched)} pairs "
                 f"above the free null, {int(s[f'n_sig_within_{weighting}'])} above the "
                 + (f"within-patient null; diagonal share {s.diag_share:.2f} of "
                    f"{int(s.n_electrodes)} electrodes against "
                    f"{s.diag_null_mean:.2f} +- {s.diag_null_sd:.2f} for random pairings "
                    f"(z {s.diag_z:.1f}, p {'< 0.001' if s.diag_p < 0.001 else '= ' + format(s.diag_p, '.3f')})"
                    if "diag_share" in summary.columns else "within-patient null")
                 + f". Runs {s.run_1} and {s.run_2}.")
    L.append("")
    if onepat:
        L.append("Dots mark clusters more than half held by one patient: "
                 + "; ".join(onepat) + ". The within-patient null cannot move a cluster "
                 "confined to a single patient, so its sd is zero and its z undefined; "
                 "such a pair is reported without a within-patient p rather than with a "
                 "p of 1.")
    L.append(f"Written {datetime.now():%Y-%m-%d %H:%M} from FIG4_matched_K{k:02d}.csv.")
    return "\n".join(L)


def main() -> int:
    global ALGO_C, FEAT_C
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--weighting", choices=["hard", "weighted"], default="hard")
    ap.add_argument("--raw-jaccard", action="store_true",
                    help="draw raw Jaccards instead of the chance-corrected ones")
    ap.add_argument("--paper", action="store_true",
                    help="draw for the page (174 mm, printed font sizes, no prose or stamp; "
                         "PNG under paper_figures/paper/)")
    a = ap.parse_args()
    if a.paper:
        os.environ["PAPER2_PAPER"] = "1"
    if P2.paper():
        # the paper version: algorithms dark grey, feature sets light grey (2026-10-30)
        ALGO_C, FEAT_C = "#3a3a3a", "#9a9a9a"

    matched, summary, mats, tag = load(a.k, a.weighting, a.raw_jaccard)
    ylab = "raw Jaccard" if a.raw_jaccard else "adjusted overlap"

    shares, onepat = {}, []
    for _, s in summary.iterrows():
        for side in (1, 2):
            key = (s[f"method_{side}"], s[f"feature_set_{side}"])
            shares.setdefault(key, patient_share(*key, a.k))
    for (meth, fset), sh in shares.items():
        for c in (np.flatnonzero(sh > 0.5) if sh is not None else []):
            onepat.append(f"{meth} on {fset} c{c} ({sh[c]:.0%})")

    fig = plt.figure(figsize=(P2.canvas(11.4), 10.4), facecolor="white")
    gs = GridSpec(3, 12, figure=fig, height_ratios=[1.0, 1.0, 1.02],
                  hspace=0.46, wspace=1.05, left=.085, right=.915 if P2.paper() else .940,
                  top=.935 if P2.paper() else .885, bottom=.105)

    im = None
    for idx, name in enumerate(summary.comparison):
        ax = fig.add_subplot(gs[idx // 3, 4 * (idx % 3):4 * (idx % 3) + 4])
        s = summary[summary.comparison == name].iloc[0]
        dg = ((float(s.diag_share), float(s.diag_null_mean))
              if "diag_share" in summary.columns else None)
        im = panel_matrix(ax, mats[name], matched[matched.comparison == name],
                          shares.get((s.method_1, s.feature_set_1)),
                          shares.get((s.method_2, s.feature_set_2)),
                          name, idx % 3 == 0, diag=dg)
    if P2.paper():
        # the paper version keeps A and C only (2026-10-30): C takes the middle of the row
        axC = fig.add_subplot(gs[2, 3:9])
        panel_summary(axC, matched, summary)
        imD = None
    else:
        panel_rank(fig.add_subplot(gs[2, 0:5]), matched, summary, ylab)
        panel_summary(fig.add_subplot(gs[2, 5:8]), matched, summary)
        imD = panel_left_out(fig.add_subplot(gs[2, 8:12]), matched, summary, a.k)

    if P2.paper():
        # beside the matrices in the right margin, vertical, where it serves them (2026-10-27);
        # moved in on 2026-10-30, its label ran past the canvas edge and was cut
        cax = fig.add_axes([0.928, 0.50, 0.0085, 0.30])
        cb = fig.colorbar(im, cax=cax, orientation="vertical", ticks=[-1, -.5, 0, .5, 1])
    else:
        # above the third matrix title, not on it (2026-10-26)
        cax = fig.add_axes([0.730, 0.9635, 0.190, 0.0085])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, -.5, 0, .5, 1])
    cb.set_label("centroid r" if P2.paper() else "centroid correlation  (what pairs the clusters)",
                 fontsize=P2.fs(6.8), color=MUTED, labelpad=P2.pw(2))
    cb.ax.tick_params(labelsize=P2.fs(6), colors=MUTED, length=2)
    cb.outline.set_edgecolor(GREY)

    if imD is not None:
        caxD = fig.add_axes([0.948 if P2.paper() else 0.955, 0.135, 0.0085, 0.155])
        cbD = fig.colorbar(imD, cax=caxD, orientation="vertical")
        cbD.set_label(ylab if P2.paper() else f"{ylab}  (what tests the pair)",
                      fontsize=P2.fs(6.8), color=MUTED, labelpad=P2.pw(3))
        cbD.ax.tick_params(labelsize=P2.fs(6), colors=MUTED, length=2)
        cbD.outline.set_edgecolor(GREY)

    fig.text(.085, .955, "A", fontsize=P2.fs(11), color=INK, weight="bold")
    if not P2.paper():
      fig.text(.106, .9565, "clusters paired by response shape, tested on shared "
             "electrodes.  Number in each matched cell: " + ylab + ".",
             fontsize=P2.fs(8.6), color=INK)
      fig.text(.106, .9345, "box:  solid = above both nulls     dashed = above the free "
             "null only     grey = at chance          dot = one patient holds over half "
             "the cluster", fontsize=P2.fs(7.0), color=MUTED)
    if a.weighting == "weighted" and not P2.paper():
        # A SOFT COLUMN AGAINST A 0/1 COLUMN CANNOT REACH 1. Read the weighted rows
        # down a block, never across the two: the top row pairs a graded solution
        # with a hard one and the bottom row pairs two graded ones.
        fig.text(.106, .9135, "weighted: each electrode counts as P(belonging), and the "
                 "overlap is the weighted Jaccard.\nk-means and Ward have no P, so the "
                 "top row pairs a graded solution with a hard one - read down a block, "
                 "not across.",
                 fontsize=P2.fs(7.0), color=FEAT_C, linespacing=1.5, va="top")
    fig.text(.030, .755, "same features,\ndifferent algorithms", fontsize=P2.fs(8.2),
             color=ALGO_C, rotation=90, ha="center", va="center", linespacing=1.5)
    fig.text(.030, .490, "same algorithm,\ndifferent features", fontsize=P2.fs(8.2),
             color=FEAT_C, rotation=90, ha="center", va="center", linespacing=1.5)
    if P2.paper():
        fig.text(axC.get_position().x0 - .04, .327, "C", fontsize=P2.fs(11), color=INK, weight="bold")
    else:
        fig.text(.085, .327, "B", fontsize=P2.fs(11), color=INK, weight="bold")
        fig.text(.455, .327, "C", fontsize=P2.fs(11), color=INK, weight="bold")
        fig.text(.680, .327, "D", fontsize=P2.fs(11), color=INK, weight="bold")

    # THE FILENAME CARRIES THE VARIANT. Without this the weighted render overwrites
    # the hard one at the same path and the figure on disk stops saying which it is.
    sfx = ("" if a.weighting == "hard" else "_weighted") + ("_rawJ" if a.raw_jaccard else "")
    # the six runs are in the caption; the figure carries the one it is anchored to
    s0 = summary.iloc[0]
    if not P2.paper():
      fig.text(0.004, 0.004,
             f"side 1 run {s0.run_1}   \u00b7   K = {a.k}   \u00b7   "
             f"{a.weighting} weighting   \u00b7   drawn "
             f"{datetime.now():%Y-%m-%d %H:%M}",
             fontsize=P2.fs(6.0), color=MUTED, ha="left", va="bottom")
    od = P2.paper_dir(OUT)
    od.mkdir(parents=True, exist_ok=True)
    png = od / f"FIG4_{tag}{sfx}.png"
    fig.savefig(png, dpi=P2.out_dpi(300), facecolor="white")
    plt.close(fig)
    # beside its PNG: a paper run no longer overwrites the working caption (2026-10-30)
    txt = od / f"FIG4_{tag}{sfx}_caption.txt"
    # the per-pair draw count, as the correspondence step of this run recorded it
    n_perm = None
    try:
        import re as _re
        ctxt = (OUT / f"FIG4_correspondence_{tag}_caption.txt").read_text(encoding="utf-8")
        m_ = _re.search(r"\((\d+) draws, cluster sizes kept", ctxt)
        n_perm = int(m_.group(1)) if m_ else None
    except Exception:
        n_perm = None
    body = caption(matched, summary, a.k, a.weighting, onepat, a.raw_jaccard, n_perm=n_perm)
    txt.write_text(body, encoding="utf-8")
    if txt.read_text(encoding="utf-8") != body:
        raise SystemExit(f"{txt} did not survive the write")
    print(f"  {png}\n  {txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
