#!/usr/bin/env python3
"""147_keep_all_channels.py - 140, but nothing is dropped for being bad-listed.

    python 147_keep_all_channels.py --patients PAT_3455 PAT_3965 PAT_3975
    python 147_keep_all_channels.py --patients PAT_3455 --bad-in-ref
    python 147_keep_all_channels.py --patients EL038 EL046 --bern-names control
    python 147_keep_all_channels.py --patients EL038 EL046 --bern-names fix

WHY. 140 writes NOTHING for a bad-listed contact: no cube, no ERSP, no raster. So a
removed contact cannot be looked at, only trusted. This runs the same pipeline with the
bad list switched off for the products, into a tree of its own, so the contacts that were
thrown away can be compared against the ones that were kept.

TWO QUESTIONS, TWO TREES.
  (default)      outputs/03_ERSP-allchan
                 the bad contacts are PLOTTED but still kept OUT of the white-matter
                 mean. Every good channel is therefore identical to its 03_ERSP version,
                 so this is a clean A/B: only the extra contacts are new.
  --bad-in-ref   outputs/03_ERSP-allchan-ref
                 the bad contacts go back INTO the WM mean as well. Now the reference
                 changes, so EVERY channel changes and nothing is comparable to 03_ERSP -
                 but the difference between the two trees on a GOOD channel is exactly
                 what those contacts were contributing to the reference. That is the
                 measurement worth having on PAT_3455, whose reference is built from only
                 21 contacts and whose channels share 43% of their energy.

A THIRD QUESTION, ITS OWN TWO TREES (--bern-names, 2026-11-16, Lora).
140 keeps a Bern channel only when its name has "_" or "-": that is how the scalp EEG, the
DC inputs and the trigger go. EL038 and EL046 were recorded with some shafts spelled without
the underscore (CinGR7, CiGR10, aSTGR1 ...), so those contacts go as well, before the
reference: 28 in EL038, 27 in EL046, every one a plugged lead contact inside the brain in
Bern's Lookup workbooks. Unlike the two questions above, the bad list stays ON here.
  --bern-names fix       outputs/03_ERSP-bernnames
                         those channels get the Bern spelling when the recording is loaded
                         (CiGR10 -> CinG_R10) and everything after that is a plain 140 run:
                         the white-matter rule, the Unknown drop, the bad list and the
                         per-shaft notch treat them like any other contact. Three of them join
                         the reference in each patient, so every contact of the patient changes.
  --bern-names control   outputs/03_ERSP-bernnames-control
                         the same plain run with nothing renamed, cubes only. It is the
                         baseline: 03_ERSP holds these two patients as run on 2026-09-30, and
                         140 and the config have changed since, so a difference against
                         03_ERSP would not be the names alone.

NOTHING ELSE MOVES. config.py is not edited; the bad list is restored on the way out, and
03_ERSP is never written to. 140 is imported, as 145 does, not copied.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_140():
    spec = importlib.util.spec_from_file_location("p140", HERE / "140_ersp_pipeline.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["p140"] = m
    spec.loader.exec_module(m)
    return m


# ---- --bern-names (2026-11-16) ------------------------------------------------------------
# recorded shaft spelling -> the Bern spelling; the contact number is kept. Read from the raw
# headers and checked against the `natus` column of Bern's Lookup workbooks (EL038: 28 of 28,
# EL046: 27 of 27 name the same contact). BERN_NAME_FIX_N is the number of channels each map
# must rename in the recording 140 loads; any other number stops the run.
BERN_NAME_FIX = {
    "EL038": {"aSTGR": "aSTG_R", "pSTGR": "pSTG_R", "CinGR": "CinG_R", "CiGR": "CinG_R", "STOR": "STO_R"},
    "EL046": {"CinGL": "CinG_L", "CiGL": "CinG_L", "ColSL": "ColS_L", "EntGL": "EntG_L", "EtGL": "EntG_L"},
}
BERN_NAME_FIX_N = {"EL038": 28, "EL046": 27}


def bern_renamed(names, pid):
    """(names with BERN_NAME_FIX[pid] applied, the (recorded, new) pairs). A name changes only
    when it is exactly a listed shaft followed by digits. A new name that already exists in the
    recording, or a count other than BERN_NAME_FIX_N[pid], raises."""
    table = BERN_NAME_FIX.get(str(pid), {})
    out, pairs = [], []
    for n in names:
        s = str(n)
        new = s
        for old_sh, new_sh in table.items():
            if s.startswith(old_sh) and s[len(old_sh):].isdigit():
                new = new_sh + s[len(old_sh):]
                break
        if new != s:
            pairs.append((s, new))
        out.append(new)
    seen, dup = set(), set()
    for x in out:
        (dup if x in seen else seen).add(x)
    if dup:
        raise ValueError(f"{pid}: the renaming gives a name twice: {', '.join(sorted(dup))}")
    want = BERN_NAME_FIX_N.get(str(pid))
    if want is not None and len(pairs) != want:
        raise ValueError(f"{pid}: {len(pairs)} channels match BERN_NAME_FIX, {want} expected - "
                         f"not the recording the map was read from")
    return out, pairs


def run_bern_names(a) -> int:
    """--bern-names fix | control: a plain 140 run (bad list ON) into a tree of its own, with or
    without the contacts the Bern name rule drops. Writes the same logs/ and
    wm_reref_report.tsv a 140 run writes, inside that tree."""
    import datetime as _dt

    m = load_140()
    cfg = m.cfg
    fix = a.bern_names == "fix"
    tree = a.tree or ("03_ERSP-bernnames" if fix else "03_ERSP-bernnames-control")
    if tree == cfg.ERSP_TREE:
        raise SystemExit(f"--tree {tree} is the real tree: a test does not write there")
    root = os.path.join(cfg.outputs_root, tree)
    m.run_root_ersp = root
    m.run_root_raw = root

    if fix:
        orig_loader = m._load_signals_and_prep_for_patient

        def loader(pid_raw):
            patient_id, signals, names, fs, prep_dir, tsv, is_micro = orig_loader(pid_raw)
            new, pairs = bern_renamed(names, patient_id)
            print(f"  [{patient_id}] --bern-names fix: {len(pairs)} channels get the Bern spelling"
                  + (": " + " ".join(f"{o}->{n}" for o, n in pairs) if pairs
                     else " (no entry in BERN_NAME_FIX for this patient: the run equals the control)"))
            return patient_id, signals, new, fs, prep_dir, tsv, is_micro
        m._load_signals_and_prep_for_patient = loader

    log_dir = os.path.join(root, "logs")
    os.makedirs(log_dir, exist_ok=True)
    print(f"--bern-names {a.bern_names}: a plain 140 run, bad list ON, "
          f"{'every product' if fix else 'cubes only'}\n-> outputs/{tree}\n")
    for pid in a.patients:
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        tee = m._Tee(os.path.join(log_dir, f"{pid}_{stamp}.log"))
        sys.stdout = tee
        try:
            print(f"[147 --bern-names {a.bern_names}] {pid}  {stamp}  -> {root}")
            row = m.process_patient(pid, RUN_ERSP_PIPELINE=fix, RUN_CLUSTER_EXPORT=True,
                                    DO_MONTAGE_PSD_PLOTS=fix, INCLUDE_MICROEPI_MICROS=True)
            m.plt.close("all")
            m.gc.collect()
            m.print_report_line(row)
            m.merge_report(row)
        finally:
            sys.stdout = tee._o
            tee._f.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="+", required=True)
    ap.add_argument("--bad-in-ref", action="store_true",
                    help="also put the bad contacts back into the white-matter mean")
    ap.add_argument("--keep-wm", action="store_true",
                    help="also write products for the contacts that FORM the WM mean. "
                         "140 skips them (skip |= wm_skip), so a reference contact has no "
                         "cube, no ERSP and no raster anywhere - 93 of PAT_3455's 116 "
                         "channels survive precisely because 21 are in the reference and "
                         "2 are bad-listed. They still form the mean; they are only "
                         "no longer hidden from the products.")
    ap.add_argument("--fast", action="store_true",
                    help="write only what a channel review needs: the per-trial Signal "
                         "and HFA rasters and the trial scores. The ERSP figures, the "
                         "clean PNGs, the cubes, the halves and the montage are the slow "
                         "products and none of them is read here - the cubes are dB re "
                         "baseline, which divides out exactly the uniform noise a review "
                         "is looking for.")
    ap.add_argument("--tree", default=None, help="override the output tree name")
    ap.add_argument("--bern-names", choices=("fix", "control"), default=None,
                    help="the Bern name rule test (EL038, EL046), bad list ON: 'fix' renames the "
                         "channels the rule drops to the Bern spelling at load, every product, "
                         "-> outputs/03_ERSP-bernnames; 'control' is the same plain run with "
                         "nothing renamed, cubes only, -> outputs/03_ERSP-bernnames-control")
    a = ap.parse_args()

    if a.bern_names:
        if a.bad_in_ref or a.keep_wm or a.fast:
            ap.error("--bern-names is a test of its own: not with --bad-in-ref, --keep-wm or --fast")
        return run_bern_names(a)

    m = load_140()
    cfg = m.cfg
    tree = a.tree or ("03_ERSP-allchan"
                      + ("-ref" if a.bad_in_ref else "")
                      + ("-wm" if a.keep_wm else ""))
    root = os.path.join(cfg.outputs_root, tree)
    m.run_root_ersp = root
    m.run_root_raw = root

    if a.fast:
        for off in ("WRITE_MONTAGE", "WRITE_ERSP_PLOTS", "WRITE_CUBES",
                    "WRITE_HALVES", "WRITE_CLEAN_PNG"):
            setattr(m, off, False)
        for on in ("WRITE_HG_PLOTS", "WRITE_SIGNAL_PLOTS", "EXPORT_TRIAL_SCORES"):
            setattr(m, on, True)
        print("fast: per-trial Signal and HFA rasters and trial scores only")

    saved = copy.deepcopy(getattr(cfg, "bad_channels_manual", {}))
    state = {"pid": None}

    if not a.bad_in_ref:
        # the bad list is about to be emptied so that the products are written for every
        # contact; the reference must not notice. apply_wm_reference_with_exclusions is
        # where 140 feeds it in, so it is given the saved list instead of the empty one.
        orig_reref = m.fe.apply_wm_reference_with_exclusions

        def reref(signals, names, wm_idx, bad):
            return orig_reref(signals, names, wm_idx, saved.get(state["pid"], []))
        m.fe.apply_wm_reference_with_exclusions = reref

    if a.keep_wm:
        # apply_wm_reref returns (signals, label, wm_skip) and 140 does `skip |= wm_skip`,
        # which is what hides the reference contacts. The mean is already applied by then,
        # so emptying the third element changes nothing about the referencing - only
        # whether those contacts get drawn.
        orig_wm = m.apply_wm_reref

        def keep(*args, **kw):
            sig, lab, _skip = orig_wm(*args, **kw)
            return sig, lab, set()
        m.apply_wm_reref = keep

    orig_loader = m._load_signals_and_prep_for_patient

    def loader(pid_raw):
        out = orig_loader(pid_raw)
        state["pid"] = out[0]            # the resolved patient id, for the reference above
        return out
    m._load_signals_and_prep_for_patient = loader

    cfg.bad_channels_manual = {}
    where = "and back in the WM mean" if a.bad_in_ref else "but still out of the WM mean"
    print(f"bad-listed contacts are kept {where}\n-> outputs/{tree}\n")
    try:
        for pid in a.patients:
            n = len(saved.get(pid, []) or [])
            print(f"=== {pid}: {n} bad-listed contacts come back")
            m.process_patient(pid, RUN_ERSP_PIPELINE=True, RUN_CLUSTER_EXPORT=True,
                              DO_MONTAGE_PSD_PLOTS=True, INCLUDE_MICROEPI_MICROS=True)
    finally:
        cfg.bad_channels_manual = saved      # never leave the config altered in-process
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
