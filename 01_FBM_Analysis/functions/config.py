# functions/config.py — Central settings for the ERSP pipeline

# ---------------------------
# Patients & blocks
# ---------------------------
patient_ids = [2868, 3066, 3301, 3390, 3415, 3455, 3965, 3975, "B-01","G-01", "G-02", "G-03", "G-04", 3780, "G-05"]
patient_ids = [3301, "B-01","G-01", "G-02", "G-03", "G-04", 3780, "G-05"]
# patient_ids = [3975,3780,2868,3301,  3066, 3390, 3415, 3455 ]
# patient_ids = [3415, 3455, 3975, 3301]
# patient_ids = [3415]
# patient_ids = [2868, 3066, 3301, 3390, 3415, 3455, 3965, 3975, 3780]
patient_ids = ["EL030","EL034","EL035","EL036","EL037","EL038","EL040","EL042","EL043","EL044","EL045",2868, 3066, 3301, 3390, 3415, 3455, 3965, 3975, 3780]
patient_ids = ["EL034","EL035","EL036","EL037","EL038","EL040","EL042"]
patient_ids = ["G-06", "G-04", "G-05","G-01", "G-02", "G-03","EL030","EL034","EL035","EL036","EL037","EL038","EL040" ,"EL042","EL043","EL044","EL045",2868, 3066, 3301, 3390, 3415, 3455, 3965, 3975, 3780]

patient_ids = ["G-06", "G-04", "G-05", "G-01", "G-02","G-03", "EL030","EL033","EL034","EL035","EL036","EL037","EL038","EL040","EL042","EL044","EL045", 2868, 3066, 3301, 3390, 3415, 3455, 3965, 3975, 3780] #,"EL043"
# patient_ids = ["G-06", "G-04", "G-05"]#, 3415, 3455, 3965, 3975, 3780]
# PAT_6684 (MicroEPI G-05) left the dataset on 2026-09-15 and is not processed any more;
# its presets, path override, bad lists and discharge spans below stay as the record of
# the work. 02_FBM_Clustering/functions/lf_concat.DEFAULT_EXCLUDE_PATIENTS keeps it out of
# every cohort cache built from now on.
# THE 30 PATIENTS OF THE 03_ERSP TREE (2026-09-30, Lora; 32 minus the two below): EL044 (ECoG, audio block only) and PAT_3301
# (picture naming only) left this list with the move to the 03_ERSP tree - neither can enter
# a three-condition cohort, and the new tree is built for the cohort only. Their presets
# and bad lists below stay; their 04_ersp_LM* outputs stay as they were.
patient_ids = ["G-06", "G-04", "G-01","G-02", "G-03", "EL030","EL031","EL033","EL034","EL035","EL036","EL037","EL038","EL040","EL042","EL043","EL045","EL046","EL048", "EL051","EL052","EL056","PAT_3455","PAT_2868","PAT_3066", "PAT_3390","PAT_3415","PAT_3965","PAT_3975","PAT_3780","PAT_6953","PAT_1327",
               "PAT_6717"]   # PAT_6717: new HUG patient of 2026-11-16 (Lora), see RAW_CONCAT and WHOLE_CAR_PATIENTS

block_name  = "LM"
conditions_expected = ("picture", "audio", "reading")

COND_ALIAS = {
    "picture_naming":      "pict",
    "auditory_naming_ger": "audi",
    "auditory_naming_eng": "audi",
    "auditory_naming_fre": "audi",
    "reading_completion":  "read",
    "picture":             "pict",
    "auditory":            "audi",
    "reading":             "read",
}

# ---------------------------
# Referencing and Bad channels
# ---------------------------
reref_type = "WM"   # "WM" or "None"
# reref_type = "None"   # "WM" or "None"

# ---- Bad channels curation ----

EL_GRID_PATIENTS = {"EL044"}
GRID_CAR_PATIENTS = {"EL044"}
# Whole-recording common average (one mean over every neural channel, bad channels left
# out of the mean): EL052 (2026-09-15) recorded no white-matter contact at all - every isWM
# and isOut contact of its Lookup is unplugged - so the WM route has nothing to use. Lora
# chose the whole-recording average over a per-shaft one (2026-09-17). Handled in 140's
# re-referencing step before the WM branch; the ERSP files carry "CAR" in their names.
# PAT_3415 was here on 2026-09-30 for a CAR-vs-WM comparison on its depth contacts, and
# LEFT THE SET the same day (Lora): it goes back to WM like every other patient. It has
# the contacts for it - 6 in the BIDS TSV, IMG15 IMG16 IMG17 IPG10 IPG12 IPG13, all on the
# IMG / IPG depth shafts that survive the Unknown drop now that the grid and strips are
# out - and its 2026-09-29 run already referenced on those same six. With the patient in
# this set 140 writes "_CAR_" files instead of "_WM_" ones; both land in the same patient
# folder and are told apart by that tag, so do not run 142 --delete between a CAR run and
# a WM one - it would take the older set as stale.
# PAT_6717 (2026-11-16, Lora): recorded today and not localised yet - there is no electrodes
# table, so no contact can be named white matter and the WM route has nothing to use. Whole-
# recording average until the anatomy exists; then take it out of this set and rerun (its
# files go from "_CAR_" to "_WM_", see the note on 142 --delete above). The id is matched as
# the --patient argument is typed: PAT_6717.
# PAT_3975 was here on the evening of 2026-11-19 (Lora: "rerun PAT_3975 with CAR"; the 17:46
# run, mean of 141 contacts) and LEFT THE SET the same evening ("then i will rerun wm
# rereferencing"): back to the manual white-matter reference, with a longer list
# (MANUAL_WM_CHANNELS). The "_CAR_" files of that run sit beside the "_WM_" ones until
# 152 --delete, which removes whatever is not the route of the last run.
WHOLE_CAR_PATIENTS = {"EL031", "PAT_6717", "EL056"} #set()   # EL056 (Lora, 2026-11-19): CAR so every contact gets an ERSP, the 34 Lookup-WM ones included   # EL052 until 2026-09-29: its Lookup had no plugged WM contact; its BIDS TSV has 29
EL_GRID_KEEP_PREFIXES = {"EL044": ("P", "p", "T")}
# EL depth patients whose contacts are NOT named the Bern way (shaft_L1 / shaft-L1): the EL
# name filter keeps a name only when it has an underscore or a dash, which for EL031 kept
# nothing at all (2026-10-07, "no neural channels"). Listed here, a patient keeps exactly
# the contacts that start with one of these shaft names and carry a number; the scalp
# EEG (Fp1, F3, ...), EOG, DC and the rest go. EL031's five shafts, as spelled in the
# recordings and in its Lookup workbook.
EL_DEPTH_KEEP_PREFIXES = {
    "EL031": ("antSFG", "latSFG", "aCinG", "posSFG", "SPL"),
}
# Patients with BOTH grid (ECoG) and depth (SEEG) electrodes. For these:
#   * WM reref still runs (uses depth-electrode WM contacts as usual)
#   * Channels with empty / "Unknown" tissueLabel that match one of these
#     prefixes are PROTECTED from the "drop Unknown" step — grid contacts
#     are legitimately unparcellated because BIDS parcellation only covers
#     channels that pierce cortex.
# bad_channels_manual still applies independently for excluding truly bad
# contacts (e.g. PAT_3415's HLG1-17 already in that list).
#
# PAT_3415 LEFT THIS SET ON 2026-09-30 (Lora): the study is stereo-EEG, so its 64 grid
# contacts (GA-GH) and 30 strip contacts (OI, OS, TA, TM, TP - BIDS type n/a like the
# grid) are out of the analysis altogether. All 94 carry tissueLabel "unknown", so without
# the protection the Unknown drop above the reference removes them - before the
# reference, the notch and every figure - and only the depth shafts IMG and IPG remain
# (HLG1-18 is bad-listed: the whole shaft sits 25-28 dB above the other depth contacts).
MIXED_GRID_DEPTH_PATIENTS = {"EL044"}
MIXED_GRID_KEEP_PREFIXES = {
    # PAT_3415 (until 2026-09-30): ("G", "T", "O") - 64 grid contacts GA1-GH8 (8x8 grid),
    # 18 temporal strips (TA/TM/TP x 1-6), 12 occipital strips (OI/OS x 1-6).
    "EL044": ("P", "p", "T"),
}

# ---- Channel-name hemisphere-strip override (EL043 etc.) ----
# Patients listed here have raw EDF channel names of the form
#   <electrode>_<L|R><number>     e.g. "A_L1", "A_L5", "A_L18"
# but their fsaverage coord CSV (e.g. EL043_contacts_fsaverage.csv) uses the
# BARE convention
#   name="A1", "A5", "A18"   +   hemi="L" tracked in its own column
# 140 normally keeps the underscore form (so "A_L1" → ERSP filename
# "..._A_L1_TN.tif" → labels.electrode = "A_L1" → 252 normalizes to "AL1"),
# which never matches the coord side "A1". For patients in this set, 140's
# channel iteration strips the `_<L|R>(?=\d)` infix early so:
#   * the WM marker can match TSV "A5" to EDF "A_L5" → "A5"
#   * ERSP filenames become "EL043_..._ERSP_A1_TN.tif"
#   * labels.csv electrode = "A1"
#   * 252's contact-name join matches "A1" ↔ coord "A1"
#
# DO NOT add patients whose coord CSV already bakes the hemisphere into the
# name (EL037/EL038/EL040/EL045 → "AL1", "aHR1", "OFR1", "AR1") — for them
# the current behaviour is already correct.
STRIP_HEMI_PATIENTS = {"EL043"}

bad_channels_manual = {
    # EL045 (2026-09-28, PSD_clean psd_summary of the 09-24 run): 70-150 Hz floor 15 / 15 / 11 / 7 dB
    # above the patient's median in every condition. PlaT_L4 was one of the five WM reference
    # contacts, so a fifth of its broadband noise went into all 91 data contacts.
    # PlanTL4 is the same contact in the electrodes TSV's spelling: the reference itself
    # matches the recording name (PlaT_L4 left the reference in the 09-28 rerun - the cubes
    # moved by ~1 dB), but the run report's wm_channels_used / _excluded columns compare
    # the TSV keys, so without this spelling they mis-report it as used.
    "EL045": ["PlaT_L2", "PlaT_L3", "PlaT_L4", "PlanTL4", "A_R8",
              # 2026-09-28 (Lora, after the third rerun): A_L2-4 and STG_L1-2 carry the deepest
              # 350 Hz stripe of the patient (-1.7 dB rows) and go out with the bad-list drop
              # that now happens before the notch.
              "A_L2", "A_L3", "A_L4", "STG_L1", "STG_L2",
              # 2026-10-02 (Lora, visual review of the 03_ERSP tree). None is in the reference.
              "TTG_L4", "TTG_L7", "TTG_L8", "A_L1", "A_L5", "A_L6"]
             + [f"EntG_L{i}" for i in range(5, 12)],
    # EL043 (2026-09-28): sSMG8-10 sit 10-14 dB above the patient's median at 12-70 Hz in every
    # condition, with the excluded trials saturated in the HG raster - a noisy stretch of that
    # shaft segment. Hip7 / ITG9 / ITG10 (broadband rise only in the response half, speech
    # muscle on lateral temporal contacts) were looked at and kept. The 28 WM reference
    # contacts are all within +7 dB (pl2) of the median.
    "EL043": ["sSMG8", "sSMG9", "sSMG10"],
    # 2026-10-02 (Lora, from the HFA / ERSP review of the 03_ERSP tree): aH_R13, pPVH_L2
    "EL040": [ f"PlaT_L{i}" for i in range(1, 4)] + ["aH_R13", "pPVH_L2"],
    # PAT_3415: the whole HLG shaft. Until 2026-09-29 the range stopped at 17 and HLG18 - the one
    # contact left - was a ninth of the WM reference with a 70-150 Hz floor 26.8 dB above the
    # patient's depth median and the speech-muscle signature (broadband 150-400 Hz rise through
    # the response half, a 180 Hz line): every cube of the 09-24 run carries it.
    "PAT_3415": [ f"HLG{i}" for i in range(1, 19)],
    # PAT_3780, 2026-10-07 (first review of this patient; whole-block spectra of the 140 run,
    # three blocks alike). FAP9 is a dead channel in the raw. HAG1 sits 10.5 dB above the
    # patient median at 70-150 Hz and 13.5 dB at 30-70 Hz with a 30-100 Hz hump, HAG2 5.4 / 8.2 dB
    # (the same hump), TPG1 7.6 dB and TPG2 5.7 dB at 70-150 Hz. None of them is a WM reference
    # contact, so the reference does not move. Candidates left in for now, 4 dB above the median:
    # TPG3 (70-150 Hz), FAS1 (both bands); FAS2 / FAS3 / FSS2 at 30-70 Hz only.
    "PAT_3780": ["FAP9", "HAG1", "HAG2", "TPG1", "TPG2"],
    # PAT_3975, 2026-10-02 (Lora): PHD1-6, HAG1-3, HAD1-4 and FOD1 carry a lot of ictal activity
    # (the 03_ERSP review; the 145 tables had already put its HAD / FOD / IAD contacts among the
    # channels with the most MAD-outlier trials). All 14 are recorded under these names and
    # none is one of its 48 WM reference contacts. Its "E1-E4" are auxiliary inputs, not a
    # shaft: they leave with the aux drop (140, 2026-10-02), not through this list.
    # 2026-10-12 (Lora, from the figures): the whole of TPG and TPD, all of AD, AG1-5,
    # PHG1-2 and HAD5-8 - 30 more contacts, 31 with TPG1 which was already here. Checked
    # against the reference THIS patient now runs with (the 11 deep-WM contacts of
    # MANUAL_WM_CHANNELS: CPD2 CPG3-7 FOG3 IAD9 IAG8 IMD9 IMD10): not one of the 31 is in
    # it, so the mean does not move and no re-run was needed - only the products of the 31
    # had to go. Under the OLD 48-contact gyral reference AD7 and TPD2 were members; that
    # reference was replaced by the 15:34 run, so it no longer matters.
    # What they are, by the anatomy table, since the list is not only "noisy WM": AD1-4 and
    # AG1-4 are amygdala, AD5-6 / AG5 are Inf-Lat-Vent (CSF, not tissue), AD10 / TPD5 /
    # TPG5 / HAD5 are cortex (ctx-), and the remaining 17 are gyral WM. On 148 they run
    # 1.4-4.7x broadband; PHG1/PHG2 are the only two that stand out in high gamma
    # (4.2x / 3.3x) rather than broadband.
    "PAT_3975": ["TPG1",
                 "CPD1", "CPD2", "CPD3", "CPD4",   # 2026-10-16 (Lora): ictal activity; CPD2 was a WM reference contact of the 10-12 run
                 *[f"PHD{i}" for i in range(1, 7)], *[f"HAG{i}" for i in range(1, 4)],
                 *[f"HAD{i}" for i in range(1, 5)], "FOD1",
                 *[f"TPG{i}" for i in range(2, 6)], *[f"TPD{i}" for i in range(1, 6)],
                 *[f"AD{i}" for i in range(1, 11)], *[f"AG{i}" for i in range(1, 6)],
                 *[f"HAD{i}" for i in range(5, 9)], "PHG1", "PHG2",
                 # third pass the same day: eight more, all of them members of the OLD
                 # 48-contact gyral reference and none of the current 11, so again no
                 # re-run - only their products had to go. IMD16-18 are the ones that
                 # stand out in high gamma rather than broadband (1.52-1.63x). Note the
                 # shafts: IAG8, IMD9 and IMD10 ARE in the current reference and sit a few
                 # contacts away from IAG1-4 and IMD16-18, so anything shaft-wide here is
                 # still inside the mean through those three.
                 "AG6", *[f"IAG{i}" for i in range(1, 5)],
                 *[f"IMD{i}" for i in range(16, 19)],
                 # 2026-11-19 (Lora, "remove all AG channels"): the rest of the AG shaft, so no AG contact
                 # is left (AG1-6 were already out). None of the six is a reference contact.
                 *[f"AG{i}" for i in range(7, 13)],
                 # 2026-11-19, later (Lora): five more. CPG3 is also in MANUAL_WM_CHANNELS (9.1 mm from
                 # cortex, the 4th deepest white-matter contact of the patient): bad-listed, it is dropped
                 # before any reference, like CPD2 and CPD3 (see the note at that list).
                 "FOG1", "FOD2", "CPG1", "CPG2", "CPG3",
                 # 2026-11-25 (Lora, "must plus safe"): discharges that SURVIVE the white-matter subtraction
                 # (probes/probe_baseline_events.py + scratch wmref_event_scan.py, audio): the rest of HAD (9-12),
                 # HAG (4-12; HAG6 was a reference contact and kept 0.09 / s), PHD (7-12), PHG (3-12), IAG5 and
                 # IAD3-5. The 20 reference contacts see the spikes as recorded through the amplifier reference;
                 # on far contacts the subtraction cancels them (< 0.01 / s left), so the reference injects nothing.
                 *[f"HAD{i}" for i in range(9, 13)], *[f"HAG{i}" for i in range(4, 13)],
                 *[f"PHD{i}" for i in range(7, 13)], *[f"PHG{i}" for i in range(3, 13)],
                 "IAG5", "IAD3", "IAD4", "IAD5",
                 # 2026-11-26 (Lora): IAG14. Not one of the 19 white-matter reference contacts of the 11-25
                 # run (the MANUAL list minus the bad-listed CPD2 / CPD3 / CPG3 / HAG6), so the other 83
                 # cubes do not move; its 24 products of the 20:52 run were deleted the same day.
                 "IAG14"],
    # 2026-10-02 (Lora). The photodiode channel she also named for PAT_3455 (and PAT_3415)
    # is not a contact and is not data, but its ERSP and HFA figures are kept as a trigger
    # check: 140 carries it as a figures-only channel (no cube, no score rows, no Signal).
    # 2026-10-12. Measured on the WM-referenced signal (the montage median is sd 36.8 uV,
    # 70-150 Hz 1.51 uV), not on the cubes: the cube is dB re baseline, so a contact that
    # is equally noisy in baseline and trial normalises away to look ordinary. OTD8 is the
    # only reference contact worth removing - 1.70x in high gamma, and the one WM contact
    # with a task response of its own (+0.56 dB), which a reference must not have. The
    # rest are shaft-entry contacts at 1.7-3.4x the montage. CPD1, TOD1 and TSP1 are NOT
    # here: they measure 1.01x, 0.77x and 0.59x, so "contact 1 is noisy" is not a rule.
    # 2026-10-12, second pass (Lora, from the figures): nine more, all of them members of
    # the 20-contact mean the 13:48 run used, so this one DOES need a 140 re-run - the
    # reference goes 20 -> 11 (HPD5 HPD7 IMD3 IMD4 IMD5 IMD11 IPD8 IPD14 PHD5 PHD6 TOD6)
    # and every one of the 86 channels changes value. No products are lost: 140 writes none
    # for a reference contact, so these nine have no cubes to delete.
    # Two things on the record, because the measurement argues the other way. The anatomy
    # is sound: all nine are gyral WM at weight 1.00, and this patient's reference does NOT
    # sit on cortex the way PAT_3975's did (median 10.5 mm to the nearest non-WM contact,
    # only 3 of 20 within 5 mm; CPD2 and TSP6 at 3.5 mm are the exceptions). And CPD9-12
    # are the deepest (14-17.5 mm) and quietest (0.39-0.81x) contacts in the pool, while
    # HPD5 / HPD7 (1.21x / 1.27x) stay in. This is her read of the traces over the numbers.
    # The bad list, not WM_NOT_REFERENCE: she wants them out of the analysis too.
    "PAT_3455": ["HAD9", "HAD10",
                 "OTD8",                                     # 1.07x sd, 1.70x HG, in the WM reference
                 "HPD1", "IMD1", "IPD1", "HAD1", "AD1",      # 3.39, 3.08, 2.75, 2.22, 2.11x sd
                 "OPD1", "PHD1",                             # 1.87x, 1.71x sd
                 "CPD2", "CPD9", "CPD10", "CPD11", "CPD12",  # wm-rh-supramarginal / -posteriorcingulate
                 "OPD5",                                     # wm-rh-postcentral
                 "TSP4", "TSP5", "TSP6",                     # wm-rh-superiortemporal
                 # 2026-11-18 (Lora, from the HFA trial rasters of the 11-18 run): no task response
                 # or shared bursts only; CPD1 and the whole AD / PHD shafts, IMD10
                 "CPD1", "IMD10", "AD2", "AD3", "AD4", "AD5", "AD6",
                 "PHD2", "PHD3", "PHD4", "PHD5", "PHD6", "PHD7", "PHD8",
                 # 2026-11-25 (Lora: "remove the PAT_3455 electrodes in ad had and other channels with
                 # similar stuff"): the pre-stimulus broadband level (probes/probe_reference_hf.py and
                 # probe_baseline_events.py: continuous 100-400 Hz, shared along the shafts, no spikes).
                 # Rule = cube mid-trial > 170 Hz level <= -1.0 dB (the level of AD7 / AD8), 24 contacts:
                 # the rest of AD and HAD, and the same on HPD, PHD, TOD, TSP, OTD. The nine reference
                 # contacts carry it too (each -0.7 .. -1.9 dB against the other eight) and stay: with
                 # them out there is no white-matter reference left.
                 "AD7", "AD8", "HAD2", "HAD3", "HAD4", "HAD5", "HAD6", "HAD7", "HAD8",
                 "HPD3", "HPD8", "HPD9", "HPD10", "PHD9", "PHD10", "TOD2", "TOD4", "TOD12",
                 "TSP1", "TSP2", "TSP7", "TSP8", "OTD4", "OTD5"],
    "PAT_3390": ["PHG12"],
    # PAT_3965, 2026-10-02: cmd12 was one of the 44 white-matter reference contacts. In the raw
    # TRC it is cmd11's twin (already listed): SD 356 uV against a median of 73, 60-390 Hz floor
    # 22.6 dB above the median channel, 50 Hz line +38 dB against +7. After the reference every
    # line stood at the same amplitude and phase on the data contacts (CV 0.03-0.08, spread
    # 0.3-6 deg) and at 43x on cmd12, which carried 99-101 % of it. Simulated without it: the
    # lines before the notch go from 17-26 dB to 1-3 dB and the floor drops 1.1-1.9 dB in every
    # band. The reference stays at 43 contacts.
    "PAT_3965": ["cmd11", "y1", "y2", "y3", "y4", "cmd12",
                 "had2",   # 2026-10-13 (Lora, from 148): 5.9x broadband
                 "had1", "had3", "had4", "ad1", "ad2", "ad3", "ad4", "ad5", "cmd1", "cmd2", "cmd3", "cmd4",
                 # 2026-11-25 (Lora, from probes/probe_reference_hf.py + probe_common_hf.py): a trial-locked
                 # broadband (100-400 Hz) bump sits in the pre-stimulus window of every trial, shared by the
                 # whole montage and strongest toward the skull on the temporal depth shafts (as recorded:
                 # ad6 -1.6 ... ad10 -2.3 dB, had5 -1.3 ... had10 -1.7, cad10-12 -1.2 ... -1.6, imd12 -1.2;
                 # the reference contacts ad9 -2.7, had7 -2.1, hag7 -2.0 carried it at twice the montage
                 # level). Muscle, not brain; it made v17 type "broadband down" (61 of its 164 electrodes).
                 # The whole ad and had shafts leave the data and the reference, hag7 leaves the reference.
                 "ad6", "ad7", "ad8", "ad9", "ad10", "had5", "had6", "had7", "had8", "had9", "had10",
                 "hag7", "cad10", "cad11", "cad12", "imd12",
                 # 2026-11-26 (Lora): the whole ag shaft. ag5-10 made the reading "negative network" of
                 # the 11-25 run (montage-referenced HG over the stimulus period -1.4 dB on average; -2.9 dB
                 # in the third of the trials with the loudest 150-400 Hz pre-stimulus window, -0.5 .. -0.7
                 # in the quietest third). None of the ten is among the 39 white-matter reference contacts
                 # of the 11-25 run, so dropping them leaves the other 135 cubes unchanged.
                 "ag1", "ag2", "ag3", "ag4", "ag5", "ag6", "ag7", "ag8", "ag9", "ag10"],
                 # 2026-10-16 (Lora): seizure / ictal activity on had1-4, ad1-5, cmd1-4. cmd3 was a WM
                 # reference contact of the 10-05 run (leaves the reference at the next run); cmd1 is
                 # not in the recording's montage.
    # neither of these had a bad list before 2026-10-13; these two came out of 148
    "EL042": ["EntG_R4"],  # 2026-10-13 (Lora, from 148): 29.2x HG
    "EL046": ["pI_L2"],  # 2026-10-13 (Lora, from 148): 18.6x HG
    "EL030": ["EntG_R18",
              "aH_L11"],  # 2026-10-13 (Lora, from 148): 10.8x broadband, a step through the whole ERSP
    # EL035, 2026-10-02 (Lora): the two shafts whose notch leaves a line above the floor - CinG_R
    # and aI_R, 6 of 24 bands each still > 3 dB up at 250 / 350 Hz in the block PSD (notch audit
    # of the 09-30 run). The data contacts of both are listed: CinG_R1/3/5/7 (CinG_R2/4/6/8 are
    # WM reference contacts and stay in the reference) and aI_R1-7. For the record, their cubes
    # showed no harmonic row more than 0.4 dB off its neighbours, like the rest of the patient.
    "EL035":[f"EntG_R{i}" for i in range(7,12)]+[f"Fopc_R{i}" for i in range(1,6)]+[f"pHG_R{i}" for i in range(10, 13)]
            + ["CinG_R1", "CinG_R3", "CinG_R5", "CinG_R7"] + [f"aI_R{i}" for i in range(1, 8)],
    # EL033, 2026-10-02, by visual review of the 03_ERSP tree: pH_R7, aH_R12 and the whole
    # aH_L shaft (12 recorded, 11 had cubes). None is in the white-matter reference.
    # PHG_R4 (2026-10-02, later the same day) was one of the 10 white-matter reference contacts.
    # After the reference its 60-390 Hz floor sits 18.2 / 14.8 / 8.3 dB above the median data
    # contact (audio / picture / reading block) and it carries 98-102 % of the line every data
    # contact shares, at 9.0x their amplitude - one tenth of it went into everything. Simulated
    # without it: the lines before the notch go from 17-37 dB to 1-12 dB, the floor of the
    # audio block drops 7-10 dB (picture 0.5-2.3, reading 0.2-0.4), and no band is left more
    # than 1 dB above the floor (26 of 56 were > 3 dB in audio). The reference stays at 9.
    # The 13 contacts above were judged by eye on cubes that carried that noise. 2026-10-05
    # (Lora): pH_R7 and aH_R12 come back; the aH_L shaft stays out - with PHG_R4 gone its
    # response-half rise is broadband to 400 Hz on every contact and grows towards the
    # outermost one, the speech-muscle signature, not a neural response.
    "EL033": [f"aH_L{i}" for i in range(1, 13)] + ["PHG_R4"],
    "EL036": [f"pHG_R{i}" for i in range(1, 5)]+[f"pHG_R{i}" for i in range(8, 13)]
             # 2026-10-12 (Lora, by eye on the figures). 148 does not flag these at all:
             # 0.7x / 0.7x / 1.2x their own montage median. Deleted without a rerun; none
             # of the three is in the WM reference, so no other channel is affected.
             + ["A_R9", "A_R10", "A_R11"],
    "EL037": ["pH_R7","aH_R1","A_R10","A_R12","CinG_L12","CinG_L13","aI_L18"]
              + [f"pI_L{i}" for i in range(1, 17)]
              + [f"pI_R{i}" for i in range(1, 17)]
              # 2026-09-28, PSD_clean psd_summary of the 09-24 run: pH_R12 is +33 / +31 / +7 dB
              # above the patient's median 70-150 Hz floor (dead in two of three blocks; the
              # raster is saturated). aH_R2/3/4, pH_L1, pH_R2, aI_L16 (+6 to +12 dB) were looked
              # at and kept: Lora reads their stripes as the 350 Hz residue, not a bad contact.
              # The 13 WM reference contacts are all within +4.5 dB (pH_R1) of the median.
              + ["pH_R12"]
              # 2026-09-28 (Lora, after the rerun): removed by hand from the outputs of every
              # condition and listed here so a rerun skips them.
              + ["aI_L2", "aI_L3", "aI_L4", "aI_L5", "A_L4", "pI_L14", "CinG_L2"],
    # EL038, 2026-10-02 (Lora, from the review of the 03_ERSP tree): pH_R1, pH_R2, LinG_R5,
    # LinG_R6, A_L1. None is one of its 9 WM reference contacts, so they were removed from
    # the tree without a rerun (143_delete_non_neural.py --bad-listed --patients EL038
    # --delete); a later run drops them before the reference and the notch like any other.
    "EL038": ["pH_R7","aH_L3","STO_R1","A_L7", "CinG_R2",
              "pH_R1", "pH_R2", "LinG_R5", "LinG_R6", "A_L1"],
    # "EL044": ["T57","postP1","T9","T39","T10","Pa63","Pa48","Pa1","Pa53", "Pa60", "Pa51", "Pa37", "Pa44", "Pa52", "Pa54", "Pa62", "Pa36", "Pa61", "Pa45", "Pa59", "Pa38", "Pa30", "Pa50", "Pa35", "Pa58", "Pa46", "Pa27", "Pa43", "Pa29", "Pa28", "Pa42", "Pa34", "Pa31", "Pa55", "Pa10", "Pa33", "Pa19", "Pa57", "Pa39", "Pa22", "Pa20", "Pa47", "Pa14", "Pa4"],
    "EL044": ["T57","postP1","T9","T39","T10","Pa63","Pa48","Pa1","Pa53", "Pa60", "Pa51", "Pa37", "Pa44"],
    "EL034": ["MFG-10","MFG-11","MFG-12","OFG-L15","aH-L12",
              "aH-L7"],  # 2026-10-13 (Lora, from 148): 19.2x HG, and it was IN the WM reference
    "PAT_2868": ["IDM3"],
    # PAT_1327, 2026-09-24, by visual review of the first run. All five are recorded under
    # exactly these names (checked against the TRC's 236 channels) and none of them is in
    # the white-matter reference, so it stays at its 44 contacts.
    "PAT_1327": ["CAG5", "CPG1", "IAG10", "PHG2", "PHG3",
                 "FOD7",   # 2026-09-29 (Lora); its files were removed from the 140 outputs by hand
                 "HAG2", "AG8",   # 2026-10-13 (Lora, from 148): 5.9x broadband, 5.2x HG
                 "HAG1", "HAG3", "HAG4", "HAG5", "HAG6", "HAG7", "HAG8", "HAG9", "HAG10", "HAG11", "HAG12",
                 # 2026-10-16 (Lora): the whole HAG shaft. HAG5 was a WM reference contact of the 10-12 run;
                 # listed here it leaves the reference at the next run.
                 "AG4", "AG5", "AG6", "AG7", "AG9", "AG10",    # 2026-10-16 (Lora): AG4-10 (AG8 above)
                 # 2026-11-25 (Lora: "remove the whole shafts"): the rest of AG. probes/probe_baseline_events.py:
                 # the AG7-10 / HAG1-4 discharges (0.9-1.2 / s, 2-5x rarer mid-trial) reach AG1-3 at 0.3-0.6 / s.
                 "AG1", "AG2", "AG3"],
    # PAT_6684 (G-05) on its TRC, 2026-09-13, by visual review. CAG1/CAG2 are WM contacts:
    # listing them here also keeps them out of the WM reference.
    "PAT_6684": ["FPG10", "FPG5", "FPG9", "FPG8", "FOM7", "FOM11","CAG1", "FOL8", "CAG2",
                 # 2026-09-14: the bursty IMG tail and the noisy FMG/FOM contacts
                 "IMG13", "IMG14", "IMG15", "FOM10","HPG1","HPG8","HPG7","HPG6","HPG5","CAG6","HAG5","HAG8","HAG7","HAG4","HAG3","HAG2","FOL2","AG5","AG4","AG3","AG2","HAG6","FOL11","TSP1","CAG3"],

"PAT_6704": ["ainp1", "IAD1", "AD8", "HAD7", "IPD8", "FOD1", "FOD5", "FOD6",
             "FPD6",  # 2026-10-13 (Lora, from 148): 7.7x broadband, 63.9x HG
             # and the microwires, 12 per bundle in the export
             *[f"HADm{i}" for i in range(1, 13)],
             *[f"PHDm{i}" for i in range(1, 13)],
             *[f"TPDm{i}" for i in range(1, 13)],
             *[f"FODm{i}" for i in range(1, 13)],
             "AD12"],   # 2026-11-25 (Lora, "must plus safe"): noisy contact (probe_baseline_events; HF noise 0.97 vs 0.88 on its shaft)
"PAT_6854": ["IAD1", "TBG1", "TBG2", "HAG1", "HAG2", "IAD10",
             "IMG1",  # 2026-10-12 (Lora, from 148): 13.4x HG, and it was IN the WM reference
             # 2026-10-12 (Lora, by eye on the Signal and HFA figures). Only HAD1/HAD2 stand
             # out on 148 (2.7-3.2x broadband); the rest sit at 0.8-2.2x their own montage
             # median, so these are her verdict on the traces, not a measurement.
             # TBG4 is IN the WM reference and these were deleted without a rerun, so the
             # other channels of this patient still carry it in their mean.
             "TBG3", "TBG4", "IPG16", "IMG2", "HAG3", "HAD1", "HAD2",
             "AG1", "AG2", "AD1", "AD2",
             # 2026-11-25 (Lora: "remove the whole shafts"): the rest of AD, HAD, AG and HAG.
             # probes/probe_baseline_events.py: HAG1 discharges at 0.3 / s (z 40, 2-3x rarer mid-trial),
             # HAD1-3 rare but large (z 14-31); in bursts the field runs over both shafts end to end.
             # AD8 and HAG5 were in the 36-contact WM reference and leave it at the next run.
             *[f"AD{i}" for i in range(3, 10)], *[f"HAD{i}" for i in range(3, 10)],
             *[f"AG{i}" for i in range(3, 10)], *[f"HAG{i}" for i in range(4, 10)],
             # and the microwires, 8 per bundle in the export
             *[f"HADm{i}" for i in range(1, 9)],
             *[f"ADm{i}" for i in range(1, 9)],
             *[f"HAGm{i}" for i in range(1, 9)],
             *[f"AGm{i}" for i in range(1, 9)]],
    # PAT_5515 (G-01), 2026-09-15: FOD6 a nd FOD8 at 44x / 28x the median high gamma
    # after the notch (not WM; the reference itself is clean).
    "PAT_5515": ["FOD6", "FOD8"],
    # EL048, 2026-10-02: aH_L1 is a white-matter contact and was one of the 11 reference
    # contacts. In the raw file it is 3230 uV SD against 60-75 for the others over the whole
    # task, with its broadband floor 16-20 dB above theirs. After the reference every line
    # (50-400 Hz) stood at the same amplitude and phase on all 69 other contacts (CV 0.01,
    # spread 1 deg) and at 10.0x with the opposite sign on aH_L1 - one eleventh of that
    # contact, injected through the mean. That was the 200 / 300 Hz ERSP bands, the band at
    # the top of the axis (400 Hz, never notched), the 84.5 / 115.5 Hz pair and the 12.5 Hz
    # comb of the audio block. Dropped here it leaves the reference at 10 contacts.
    "EL048": ["EKG","pH_R13","EKG-", "aH_L1"],
    "PAT_6619": ["CAD15",
                 "HAD9"],   # 2026-11-25 (Lora, "must plus safe"): outer-contact noise (probe_baseline_events, 0.42 / s bipolar, low z)
    # EL052: the minus poles of the chin EMG, EKG and EMG pairs. The EL aux filter knows
    # MRK/X/ECG/EX/AUDIO prefixes only, and the EL name filter keeps any name with a dash,
    # so these three survive as "leads" - they would enter the whole-recording CAR mean
    # and get ERSPs (EL051 had the same leak with EKG-). Listed here they do neither.
    # Then Lora's bad contacts (2026-09-17). aH_L8 and aH_L9 were never recorded, the
    # range is written as she gave it; the recording spells EntG_R and PrCG_R.
    # EL051 (Lora, 2026-09-17), in the recording's own spelling - side-suffixed shafts are
    # pH_R7, the others pSTG_3; EKG is two channels. All 29 names checked against the h5
    # on 2026-09-18. pSTG is "the whole shaft": contacts 3-9 are the ones recorded.
    "EL051": [*[f"pH_R{i}" for i in range(7, 14)],          # pH_R 7-13
              *[f"pSTG_{i}" for i in range(3, 10)],         # pSTG, whole shaft
              *[f"VIM_{i}" for i in range(1, 19)],          # VIM, whole shaft (was 12-18 until 2026-09-29)
              "aH_R13",                                     # 2026-09-29
              "pSPL_3",
              "EKG+", "EKG-",
              *[f"aSMG_{i}" for i in range(4, 9)]],         # aSMG 4-8
    # EL056 (2026-11-19): the aux names with a dash that pass the EL name filter; aH_L3 (isOut)
    # comes in through LOOKUP_OUT_OF_BRAIN. No channel review yet.
    "EL056": ["EKG-", "EMG-",
              "FP_R9", "FP_R6", "aH_L6", "aH_L7",    # 2026-11-19 (Lora, from the first run's rasters)
              "pOF_L11", "pOF_L12", "pOF_L13", "pCiG_L13", "pCiG_L14", "ANT_L10"],   # 2026-11-19 evening (Lora, CAR run)
    "EL052": ["Chin-", "EKG-", "EMG-",
              *[f"A_L{i}"  for i in range(9, 14)],     # A_L9-13
              *[f"A_R{i}"  for i in range(9, 14)],     # A_R9-13
              *[f"aH_L{i}" for i in range(7, 14)],     # aH_L7-13
              "aH_R1", "ANT_R15", "EntG_R11", "Pul_R11", "PrCG_R6", "PrCG_R7",
              # 2026-09-29 (Lora): aH_R10 / aH_R11 were asked for too but are not recorded
              "ANT_R14", "aH_R12", "aH_R13", "pH_L12", "pH_L13",
              # 2026-09-29, check of the BIDS table's WM contacts: Pul_R16's 70-150 Hz floor sits
              # 14 dB above the recording's median and its ERSP is a broadband smear from 100 to
              # 350 Hz in every condition - an artefact contact, out of everything. The other five
              # (aI_R17/18, mI_R6/7/15) are quiet: floors 0.6-2 dB below the median, HG within 0.45 dB.
              "Pul_R16"],
    # 2026-11-25 (Lora, "must plus safe"; probes/probe_baseline_events.py + scratch wmref_event_scan.py,
    # audio): discharges that survive the white-matter subtraction. HAD1-2 and TMD1-8 are the generators
    # (0.12-0.30 / s), HAD8-10 and PHD1-2 0.07-0.11, the whole AD shaft 0.04-0.10 with baseline-window
    # rates 3-10x mid-trial; HAG and HPD are clean. Whole shafts: AD, HAD, TMD, PHD. AD6, PHD4 and PHD7
    # were reference contacts (the 30-contact BIDS list) and leave it at this run.
    "PAT_6953": [*[f"AD{i}" for i in range(1, 13)], *[f"HAD{i}" for i in range(1, 11)],
                 *[f"TMD{i}" for i in range(1, 11)], *[f"PHD{i}" for i in range(1, 13)]],
    # 2026-11-25 (Lora, "must plus safe"): small local transients on the HAG5-HAG6 pair (0.45 / s, low z).
    "PAT_5533": ["HAG5", "HAG6"],
}

# ----------------------------------------------------------------------------
# LOOKUP-BASED ANATOMY  (EL046, EL048 only)
# ----------------------------------------------------------------------------
# These two have no BIDS_elec entry at all, so the anatomy Lookup workbook is
# the only source of WM flags and contact labels. The paths are explicit
# because the useful workbook is NOT always the one named after the patient:
# EL048_Lookup.xlsx has an entirely EMPTY `natus` column (no recording-channel
# names, so a WM list built from it comes back empty and re-referencing
# silently does nothing), while the generic Lookup.xlsx beside it is
# populated. EL046 is the other way round. derive_wm_channels_from_lookup()
# picks by CONTENT, not by filename; these entries only say which folder.
# EL046 and EL048 have BIDS electrodes tables now (BIDS_elec/SEEG-BERN), so they left
# this set; EL051 (2026-09-15) has only its Lookup: 121 plugged lead contacts, all with
# MNI coordinates, 10 of them white matter - a THIN reference, like PAT_6953's was.
# EL052 (2026-09-17): its Lookup is filled (natus = name without the dash, all 224 rows,
# 103 of them unplugged); 121 recorded contacts match by name, the four PreCG_R ones are
# spelled PrCG_R in the recording. Its 57 WM contacts are all unplugged, hence WHOLE_CAR.
# 2026-09-29: EL051 and EL052 have their FreeSurfer recon and a BIDS electrodes TSV in
# BIDS_elec/SEEG-BERN now, so the TSV route finds them first and the Lookup entries below
# are no longer reached. The set is left empty rather than deleted, with the dirs, so a
# patient can be put back on the workbook route if a table ever goes missing.
LOOKUP_ANATOMY_PATIENTS = {"EL031", "EL056"}
LOOKUP_ANATOMY_DIRS = {
    # EL031 (2026-10-07): no BIDS electrodes table; Electrodes/Lookup.xlsx has the 48 lead
    # contacts under their recording names (natus), all with MNI coordinates, 8 of them
    # white matter (antSFG1-4, latSFG1, aCinG4, aCinG9, posSFG3) - a thin reference like
    # PAT_6953's - and 5 out of the brain (latSFG8, SPL9-12), see LOOKUP_OUT_OF_BRAIN.
    "EL031": r"\\nasac-m2.unige.ch\m-HumanNeuronLab\DATARAW\SEEG_EXPERIMENTS_BERN\EL031\Electrodes",
    # the workbooks sit in raw/overview/, and the finder does not recurse -
    # pointing at raw/ gave "Lookup fallback failed" and no WM channels at all
    "EL046": r"\\nasac-m2.unige.ch\m-HumanNeuronLab\DATARAW\SEEG_EXPERIMENTS_BERN\EL046\anatomy\raw\overview",
    "EL048": r"\\nasac-m2.unige.ch\m-HumanNeuronLab\DATARAW\SEEG_EXPERIMENTS_BERN\EL048\anatomy\overview",
    "EL051": r"\\nasac-m2.unige.ch\m-HumanNeuronLab\DATARAW\SEEG_EXPERIMENTS_BERN\EL051\anatomy\raw",
    "EL052": r"\\nasac-m2.unige.ch\m-HumanNeuronLab\DATARAW\SEEG_EXPERIMENTS_BERN\EL052\anatomy\raw",
    # EL056 (2026-11-19): no BIDS electrodes table yet; EL056_Lookup.xlsx (the Bern download's
    # "Lookup (8).xlsx", copied here as the anatomy readme prescribes) has 116 plugged lead contacts
    # under their recording names, 34 isWM, 1 isOut (aH_L3).
    "EL056": r"\\nasac-m2.unige.ch\m-HumanNeuronLab\DATARAW\SEEG_EXPERIMENTS_BERN\EL056\anatomy\raw\overview",
}

# ---- WM contacts kept OUT of the reference, analysed as ordinary contacts --------
# The electrodes TSV labels these white matter, but on the warped trial maps they
# respond to the task (2026-09-15 WM check): PAT_6704's THD1 carries +2-3 dB of high
# gamma through the whole audio stimulus and during the response in picture and
# reading; THD3/THD4 sit beside it on the same shaft. A responsive contact in the
# reference subtracts its response from every channel of the patient. Listed here a
# contact leaves the WM set in wm_labels_for_patient() - so it is neither in the
# reference nor skipped as WM - and gets its own ERSPs like any cortical contact.
# bad_channels_manual is the other list: that one removes a contact from everything.
WM_NOT_REFERENCE = {
    "PAT_6704": ["THD1", "THD3", "THD4"],
    # EL051 (2026-09-29 check of the BIDS table's six WM contacts, each against the other
    # five): POp_R1 rises +0.4 to +0.55 dB in high gamma through the response half of all
    # three conditions, a band at 70-110 Hz - the opercular speech response, not white
    # matter noise. The other five stay within +-0.3 dB.
    "EL051": ["POp_R1"],
    # PAT_3415 (2026-09-29, the same check with HLG18 out): IMG8 responds (+1.2 dB high gamma
    # through the picture stimulus and response, +0.4 / +0.7 in audio, a 50-200 Hz patch);
    # IPG15 is the outermost contact of its shaft, with a broadband rise at the end of the
    # audio trials and the deepest stimulus suppression. The six left (IMG15-17, IPG10, IPG12,
    # IPG13) sit 0.3-1.6 dB below the median floor with high gamma within +-0.4 dB (IPG12
    # +0.7 in the picture response half).
    "PAT_3415": ["IMG8", "IPG15"],
}

# ---- recording shaft -> anatomy-table shaft (2026-09-22) -----------------------------
# The electrodes TSV and the recording spell some shafts differently, beyond the
# punctuation normalize_label removes: the insula shafts are alL / alR in the TSVs and
# aI_L / aI_R in the recordings, MFG-L is MFG, pIns is pl, PlaT_L is PlanTL, OFA / OFP are
# OFAD / OFPD. Until now such a contact matched nothing in the anatomy table - never a WM
# reference, never an Unknown drop - and was analysed as ordinary data whatever its
# tissue: 137 contacts on these ten patients in the 2026-09-18 run, 20 of them WM 100 %,
# 14 Unknown. lf_io_utils.alias_label applies this map wherever a RECORDING name is looked
# up in the anatomy table (WM and Unknown indices); the bad lists are recording-spelled
# and are not touched. Keys and values are shafts, normalised (upper-case, no _ or -);
# the contact number is carried over. Same map as the recon's RECON_ALIAS (250), inverted.
CHANNEL_SHAFT_ALIAS = {
    "EL034":    {"MFGL": "MFG"},
    "EL035":    {"AIR": "ALR", "PIR": "PLR"},
    "EL037":    {"AIL": "ALL", "PIL": "PLL"},
    "EL038":    {"AIR": "ALR"},
    "EL040":    {"AIR": "ALR"},
    "EL042":    {"AIR": "ALR"},
    "EL043":    {"PINS": "PL"},
    "EL045":    {"PLATL": "PLANTL"},
    "EL046":    {"AIL": "ALL", "PIL": "PLL"},
    "PAT_6619": {"OFA": "OFAD", "OFP": "OFPD"},
    # EL051 / EL052 (2026-09-29): their FreeSurfer recon's electrodes TSV (BIDS_elec/SEEG-BERN)
    # carries the hemisphere the recording leaves out (Pul_R1 vs Pul_1) and spells the insula
    # shafts al / ml where the recording has aI / mI; PreCG vs PrCG_R. Same map, inverted, as
    # RECON_ALIAS in 250_recon_fsaverage.ipynb.
    "EL051":    {"ANT": "ANTR", "ASMG": "ASMGR", "ASPL": "ASPLR", "PSPL": "PSPLR", "PSTG": "PSTGR",
                 "PUL": "PULR", "VIM": "VIMR"},
    "EL052":    {"AIR": "ALR", "MIL": "MLL", "MIR": "MLR", "PRCGR": "PRECG"},
}

# ---- TEMPORARY manual WM reference -------------------------------------------
# PAT_6953 has neither a BIDS electrodes TSV nor a Lookup workbook, so neither
# automatic WM route can fire. These contacts were identified by eye on the
# reconstruction (2026-08-17) purely so the patient can be pre-processed; they
# are NOT a substitute for a real anatomy table:
#   * 9 WM channels is a THIN reference (the rest of the cohort runs 5-41), so
#     the common-mode estimate is noisier for this patient than for any other.
#   * Nothing here feeds the recon, the glassbrains or MOBA's 3-D brain, and
#     PAT_6953 still cannot be parcellated, LanA-labelled or Unknown-filtered.
# Delete the entry as soon as a real electrodes table exists, and re-run 140.
# Names are matched through normalize_label(), so AD7 / AD-7 / ad_7 all resolve
# to the same channel; wm_indices_for_patient() logs how many of the requested
# names were actually found, so a naming mismatch is visible, not silent.
MANUAL_WM_CHANNELS = {
    # "PAT_6953": ["AD7", "AD8", "HPD4", "HPD5", "TPD5", "TPD6", "TPD7",
    #              "IPD8", "IPD9"],

    # PAT_3975 is here for a DIFFERENT reason from PAT_6953 above: it has a perfectly
    # good electrodes TSV, and the automatic rule read it correctly. The rule itself is
    # the problem for this patient (Lora, 2026-10-12).
    #
    # derive_wm_channels_from_electrodes_tsv takes tissueWeights_1 > 0.97 AND a
    # tissueLabel whose first token starts with "wm-". In FreeSurfer "wm-<hemi>-<parcel>"
    # is GYRAL white matter: the core directly under that parcel's cortical ribbon. The
    # DEEP white matter is "Left-/Right-UnsegmentedWhiteMatter", which does not start with
    # "wm-" and so can never be selected. The rule therefore picks the white matter
    # nearest to cortex and discards the white matter farthest from it.
    #
    # For PAT_3975 that gave a 48-contact reference whose members sit a median of 3.5 mm
    # - one contact step - from the nearest non-WM contact, carrying 0.95x the broadband
    # and 0.85x the high-gamma amplitude of the grey contacts and the same dB modulation.
    # It was not a silent baseline: subtracting it took part of the real response out of
    # all 204 channels. (Measured on the 03_ERSP-allchan-wm tree, where --keep-wm draws
    # the reference contacts as data; it was not the dB normalisation and not a shared-
    # reference artefact - between-shaft cube correlation is only +0.17.)
    #
    # These 11 are every contact at Unsegmented(deep) white matter > 0.97, the same purity
    # the rule uses. All 11 are in the recording, none is bad-listed, each is quieter than
    # the montage median (broadband 0.44-1.15x, high gamma 0.46-0.72x), and they sit a
    # median of 28 mm from the nearest non-WM contact. Two costs, accepted deliberately:
    #   * 11 is a thin pool, so the mean is noisier - 0.20x vs 0.13x the montage median
    #     broadband, 0.15x vs 0.12x in high gamma. About 1.5x, not an order of magnitude,
    #     because each member is individually so much quieter.
    #   * 5 of the 11 are on CPG, so the reference is weighted toward that shaft.
    # Nothing else changes: this dict is the first thing _wm_labels_from_anatomy checks and
    # it is read per patient, so no other patient's reference moves. 140 must be re-run for
    # PAT_3975, and wm_indices_for_patient logs how many of the 11 it matched.
    "PAT_3975": ["CPG3", "CPG4", "CPG5", "CPG6", "CPG7",     # CPD2 taken out 2026-10-16: bad-listed (ictal), so it was dropped
                                                            # before the reference anyway ("manual list matched 10/11")
                 "FOG3", "IAD9", "IAG8", "IMD9", "IMD10",
                 # 2026-11-19 (Lora, from the MRI crops and the ERSPs of the nine contacts of the old
                 # gyral reference that hold white matter only within 3 mm): these four join the
                 # reference. FreeSurfer segmentation at the contact: 123 white-matter and 0 grey-matter
                 # voxels within 3 mm, 3.2-5.4 mm from the nearest cortex voxel. In the table they are
                 # wm-rh-parstriangularis (FOD9), wm-rh-rostralmiddlefrontal (FOD11) and
                 # wm-rh-supramarginal (CPD6, CPD7), and they were data until now. The reference goes
                 # 10 -> 14, every channel changes: 140 must be re-run for PAT_3975, and the four's old
                 # products go with 152 --delete. The other five of the nine (IMG8, FOD5, IMD7, IMD12,
                 # IMD14) stay data.
                 "FOD9", "FOD11", "CPD6", "CPD7",
                 # 2026-11-19 evening (Lora, picked from the contacts ranked by distance to the nearest
                 # cortex voxel - FreeSurfer segmentation at the native positions, contacts centred in
                 # white matter): nine more names. CPD2 8.1 mm, IAD10 7.3, CPD3 7.1, IMD11 6.6, IMD8 6.4,
                 # FOD10 6.0, IMG7 5.9, FOG7 5.7 and HAG6 3.2; all nine hold white matter only within
                 # 3 mm. The list has 23 names and the reference averages 20: CPD2 and CPD3 are in
                 # bad_channels_manual (ictal, 2026-10-16) and CPG3 since this evening, and a bad-listed
                 # contact is dropped before the reference ("manual list matched 20/23"). The seven
                 # others (IAD10, IMD11, IMD8, FOD10, IMG7, FOG7, HAG6) were data until now. Against the
                 # 15:47 run (14 averaged) CPG3 leaves and these seven join, every channel changes: 140
                 # must be re-run for PAT_3975.
                 "HAG6", "CPD2", "IAD10", "CPD3", "IMD11", "IMD8", "FOD10", "IMG7", "FOG7"],
}

# Contacts flagged isOut=TRUE in the Lookup sit OUTSIDE the brain, so they are
# bad channels rather than data. Only PLUGGED contacts are listed -- an
# unplugged contact was never recorded and cannot be excluded from a signal it
# is not in. Read from the workbooks on 2026-08-14; regenerate if the anatomy
# is redone.
LOOKUP_OUT_OF_BRAIN = {
    # EL046: pI_L1 / pI_L4 from the earlier review; the four below added 2026-09-24 after
    # the re-run, all matching the recording's own spelling.
    "EL046": ["pI_L1", "pI_L4", "aH_R12", "A_L1", "pH_L1", "A_L2"],
    "EL048": ["A_R9", "EntG_R12", "PHG_R15", "aH_L8", "aH_L9", "pH_R14",
              "pH_R15"],
    "EL051": [],   # read 2026-09-15: every isOut flag in EL051_Lookup.xlsx is on an unplugged contact
    "EL052": [],   # read 2026-09-17: all 29 isOut contacts are unplugged; nothing recorded is out
    # EL031, read 2026-10-07 from Electrodes/Lookup.xlsx: five plugged contacts flagged isOut,
    # all recorded under these names in the three EDF files.
    "EL031": ["latSFG8", "SPL9", "SPL10", "SPL11", "SPL12"],
    # EL056, read 2026-11-19 from EL056_Lookup.xlsx: one plugged contact flagged isOut
    "EL056": ["aH_L3"],
}
for _pid, _out in LOOKUP_OUT_OF_BRAIN.items():
    bad_channels_manual[_pid] = sorted(
        set(bad_channels_manual.get(_pid, [])) | set(_out))

# EL048 has NO MNI coordinates in either workbook (native_x/y/z only), so it
# can be re-referenced and analysed but cannot enter the recon, the
# glassbrains or MOBA's 3-D brain until its native->MNI normalisation is run.
# EL046 has MNI for all 178 localised contacts.
LOOKUP_NO_MNI = {}

# EL040: the FP-R shank sits on the parcellation boundary. FP-R11 was already
# dropped by the Unknown rule ("Unknown ctx-rh-rostralmiddlefrontal"), while
# FP-R12 and FP-R15 carry the SAME two labels in the opposite order and were
# kept -- the rule tests only whether the FIRST token is Unknown. Excluding the
# whole run FP-R10..FP-R15 rather than relying on label order.
bad_channels_manual["EL040"] = sorted(set(
    bad_channels_manual.get("EL040", [])) | {
    "FP-R10", "FP-R11", "FP-R12", "FP-R13", "FP-R14", "FP-R15"})

# PAT_6717 (2026-11-16, Lora), a CAR patient: a bad-listed contact is out of the common average
# and has no outputs. Measured on the raw recording in the three task blocks (134 contacts).
#   TSP6  broken: raw 329 uV against a montage median of 74, at the amplifier rails, 34x the
#         montage at 70-150 Hz after the average, and it holds the mains lines of the average -
#         with it out of the mean the other contacts lose 9 dB of mains (median), 0.3 dB at
#         70-150 Hz and 0.6 dB at 250-400 Hz.
#   HPD1  loud on its own: 6.1x the montage at 70-150 Hz after the average, +16 dB at 1-30 Hz,
#         raw 195 uV. It does not change the other contacts (< 0.1 dB); out on Lora's word.
bad_channels_manual["PAT_6717"] = ["TSP6", "HPD1"]

# Placeholder for PSD suggestions you accept (copy printed line from driver here)
bad_channels_auto = {
    # "PAT_3415": ["WM2", "IPG4"],  # example; you paste/curate
}

# Line-noise / PSD heuristics
line_z = 3.0              # z-score cutoff for line/harmonic ratio
total_power_z = 3.5       # z-score cutoff for total power
flat_var_thresh = 1e-10   # near-flatline variance threshold

# WM reference building
wm_ref_method = "mean"  # robust median (or "mean")
wm_min_contacts = 3       # require at least this many clean WM contacts


# ---------------------------
# ERSP windows & warping
# ---------------------------
# Baseline in seconds (relative to onset)
baseline_w       = (-0.6, -0.1)
# If None -> use baseline_w; otherwise compute baseline stats in this tighter window.
# (-0.4, -0.1) is what every cube on disk was computed with: 140 never passed this value
# and lf_ersp.ERSPParams defaults to (-0.4, -0.1); the config said (-0.5, -0.1) until
# 2026-09-24. Set here to the applied value and passed explicitly since.
baseline_calc_w  = (-0.4, -0.1)

# Time-normalized proportions: (baseline, stim, post). Must sum to 1.
proportions = (0.0, 0.50, 0.50)
# proportions = (0.1, 0.45, 0.45)

# Real-time window (used only if mode="RT")
time_window = (-1.0, 7.0)

# Mode: "TN" (time-normalized) or "RT" (real time)
mode = "TN"

# Smoothing (use box; keep gaussian sigmas at 0)
smooth_kind   = "box"                   # <-- add this
box_kernel    = (3, 3)                  # <-- add this (try 3x3; adjust to taste)
smooth_passes = 1                       # <-- add this

# ---------------------------
# ERSP STFT params
# ---------------------------
nperseg    = 128
nfft       = nperseg * 2
noverlap   = int(0.85 * nperseg)  # 108 of 128 = 84 % overlap: a 20 ms hop at 1 kHz
n_time_bins = 300                 # for TN
fmax       = 400.0                # the cube's ceiling (2026-09-18, was 500 = the whole 1 kHz Nyquist range):
                                  # compute_ersp keeps the STFT bins <= fmax, 103 of 129, the last at 398.4 Hz;
                                  # every plot and every notch/PSD audit stops here too
vmin, vmax = -6.0, 6.0            # dB display range

# ---------------------------
# Thresholding / clustering (used by driver via getattr)
# ---------------------------
# Detect on Z; display in dB
z_thresh          = 2.5                 # |Z| cutoff (two-sided)
thresh_mode       = "two-sided"         # "two-sided" | "pos" | "neg"

# Bin-based cluster filters
min_time_bins = 3     # e.g., 3–5 to enforce temporal extent
min_freq_bins = 3     # e.g., 4–8 depending on your df

# # Mild smoothing before thresholding (in bin units)
# sigma_t_bins      = 0
# sigma_f_bins      = 0

# # Cluster size filters (real units)
# min_duration_s    = 0.10                # minimum duration per blob
# min_bandwidth_hz  = 8.0                 # minimum bandwidth per blob

# # Channel-level summary flag (what fraction of bins must be significant)
# cluster_signif_min_frac = 0.01

# # ---------------------------
# # Trial filtering (if your collector uses these)
# # ---------------------------
# p_low      = 0.0       # percentile low for POST duration filter
# p_high     = 90.0      # percentile high
# min_stim_s = 0.5

# ---------------------------
# Outputs
# ---------------------------
outputs_root = r"\\nasac-m2.unige.ch\m-HumanNeuronLab\ANALYSIS\FLM\Analysis_LoraFanda\01_FBM_Analysis\outputs"
# ONE TREE SINCE 2026-09-30 (Lora): outputs/03_ERSP/<pid>/LM/ holds everything 140 writes for a
# patient - ERSP_matrix, ERSP_halves, ERSP_clean (the cubes and their images), ERSP and HFA
# (the per-channel figures and the per-trial high-frequency rasters, "HFA" where the old
# tree said "HG"), PSD_raw, PSD_clean, Report, TrialScores - with logs/, wm_reref_report.tsv
# and audit_140.tsv at the tree's root. 04_ersp_LM and 04_ersp_LM_RAWONLY are FROZEN as the
# previous way (runs up to 2026-09-29, 32 patients) so the two can be compared
# (compare_140_trees.py: old = 04_*, new = 03_ERSP). Readers that follow this constant:
# 140, 141, 142, 145, lf_dataset / rebuild_concat_cache, the review bundle and its QC images,
# make_lm_visualizer, make_s1_tab, make_patient_roster. Pooling, timing and classifying
# scripts still name 04_* and will be moved when they are next run.
ERSP_TREE = "03_ERSP"
# THE PER-TRIAL PRODUCTS LIVE IN <pid>/LM/PerTrial/ (2026-10-02, Lora): the HFA rasters, the
# Signal traces and the trial-score tables - everything that has one row per trial - so the
# patient folder separates what is per trial from the averages (ERSP, ERSP_matrix, ...).
# Report/ goes with them (Lora): the trial-filter report and its figures, the notch audit,
# the montage. Every writer takes the folder from these names; every reader asks
# product_dir(), which looks in PerTrial/ first and falls back to the old place for a
# patient whose folders have not been moved yet (144_move_to_pertrial.py) and for the
# frozen 04_* trees, which keep their layout.
PERTRIAL_DIR = "PerTrial"
HFA_DIR = PERTRIAL_DIR + "/HFA"                  # <pid>_<cond>_<ref>_HFAtrials_<ch>.png
PHOTODIODE_DIR = PERTRIAL_DIR + "/Photodiode"    # the photodiode channel's own ERSP + HFA figures (2026-10-16), not among the contacts
TRIALSCORES_DIR = PERTRIAL_DIR + "/TrialScores"  # <pid>_<cond>_trial_scores.tsv
REPORT_DIR = PERTRIAL_DIR + "/Report"            # <pid>_IQR.tsv, *_iqr_postDur_QC.png, notch audit, montage


def product_dir(lm_dir, name):
    """Folder of one per-trial product of a patient: <lm_dir>/PerTrial/<name>, or
    <lm_dir>/<name> when only the old place exists. `name` is the bare folder name
    ("HFA", "Signal", "TrialScores", "Report"; "HG" in the frozen 04_ersp_LM tree)."""
    import os
    new = os.path.join(str(lm_dir), PERTRIAL_DIR, name)
    old = os.path.join(str(lm_dir), name)
    return new if (os.path.isdir(new) or not os.path.isdir(old)) else old


# THE CLEANED SIGNAL, TRIAL BY TRIAL (2026-10-02, Lora): the HFA raster's twin - same trials,
# order, marks and rejected rows, but each row is the broadband cleaned voltage as a trace
# (<pid>/LM/PerTrial/Signal/<cond>/<pid>_<cond>_<ref>_SIGtrials_<ch>.png). ONE scale for the whole
# cohort: a row is signal_plot_uv_per_row µV tall in every figure and the y axis always
# spans signal_plot_rows rows, so deflections compare across patients. 200 µV (Lora,
# 2026-10-02; 300 at first, 100 tried and unreadable) is ~4-6 robust SDs of a typical
# channel (30-50 µV): an ordinary trial mostly stays on its row, an ictal spike runs into
# its neighbours. The signal is put into µV first - the .edf patients arrive in volts
# (lf_ersp.microvolt_scale).
SIGNAL_DIR = PERTRIAL_DIR + "/Signal"
signal_plot_uv_per_row = 200.0
signal_plot_rows = 58
# script_name = "03_ersp_LM_20250923_masked"  # optional; your driver sets this itself

# ── TRIAL REJECTION IN THE ERSP AVERAGE ──────────────────────────────────────
# A handful of trials on some channels carry dB values several times anything
# else on that channel, and a plain mean has no defence: one trial at 35 dB
# among fifty at 3 dB moves the average by most of a decibel everywhere. It is
# visible as a bright band in the trials-over-time HG plot.
#
# The value is k in:  drop if percentile(|dB|, 99) > median + k * 1.4826 * MAD
# over that channel's trials. Median and MAD rather than mean and SD because the
# outliers are IN the sample - a mean and SD move to accommodate them and stop
# flagging them. Never drops more than a third of a channel's trials; past that
# it is a bad channel, not a few bad trials, and the run says so.
#
# A patient not listed here has no rejection at all and reproduces exactly.
# k for the MAD rule (median + k*1.4826*MAD). Empty: nobody uses it right now.
ersp_trial_reject = {}
# k for the ORDINARY Z-SCORE (mean + k*SD), which is what G-05 runs on. It needs a
# smaller k than MAD does: the outliers are inside the mean and SD, so they inflate
# the yardstick they are measured against. Measured on a channel with three
# runaways: z at 5 or 4.5 rejects NOTHING, z at 1.5-3.5 rejects exactly the three.
# G-05 runs as PAT_6684 on its TRC since 2026-09-12 (see PATH_OVERRIDES); same knobs, new id.
ersp_trial_reject_z = {"PAT_6684": 3.0}
# THE HIGH-GAMMA ARM. The two tables above score the 99th percentile of |dB| over the
# whole time-frequency map, which the low frequencies dominate: a trial that is wild
# only in 70-150 Hz - the band the HG figure draws, and the band the clustering features
# come from - hardly moves that number and survives. These two apply the same rules to a
# score computed over the band alone, and are OR-ed with the broadband ones, so turning
# them on can only reject more.
#
# MAD here, z above, on purpose: z's mean and SD are computed from the sample being
# judged, so several bad trials inflate the yardstick and hide each other. Synthetic
# channel, 1/f power, three high-gamma runaways in thirty trials: broadband z=3 rejects
# nothing, band z=3 rejects nothing, band MAD=3.5 rejects exactly the three.
#
# EVERYONE SINCE 2026-09-30 (Lora): the "default" key applies when a patient has no entry
# of its own (140 reads the patient's key first, then "default"). Chosen on the 145 tables
# of all 32 patients: with the ordinary z no channel ever shows more than 8 outlier trials
# in ~130, because its own SD absorbs them; with MAD, 171 channels show 9-15 - the
# interictal-spiking mesial temporal contacts - and k=3.5 removes ~2-3 % of trials per
# channel, the spiky trials of those contacts and next to nothing elsewhere. The
# channel is kept; only the run's 34 % cap says when it is a bad channel instead.
ersp_trial_reject_hg_mad = {"default": 3.5, "PAT_6684": 3.5}
ersp_trial_reject_hg_z = {}

notch_patients  = ["G-06", "G-04", "PAT_6684", "G-01","G-02", "G-03", "EL030","EL031","EL033","EL034","EL035","EL036","EL037","EL038","EL040","EL042","EL043","EL044","EL045","EL046","EL048","EL049","EL051","EL052","EL056", "PAT_3455","PAT_2868","PAT_3066", "PAT_3301","PAT_3390","PAT_3415","PAT_3965","PAT_3975","PAT_3780","PAT_6953","PAT_1327","PAT_6717"]
# IDs or substrings to match
    
# notch_patients  = ["3415","EL034","EL035","EL036","EL040","EL042"]   # IDs or substrings to match
mains_base      = 50.0       # 50 or 60
notch_Q         = 50         # 40–60 typical (only used if a non-adaptive notch path is wired in)
notch_repeats   = 1          # 1 is usually enough

# Adaptive notch: only apply notch at a harmonic if its z-score over the local
# spectrum background is at or above this threshold. Higher = more conservative
# (fewer harmonics notched, less risk of removing real signal).
notch_peak_z_thresh = 3.0

# WHERE the notch is decided (2026-09-07).
#   "block"  each condition block (picture / audio / reading) is cut out with a
#            margin, notched on ITS OWN median PSD, and epoched from that slice.
#            Per block you get a PSD before and after, the per-harmonic audit
#            (Report/<pid>_notch_audit.tsv) and the peaks the mains comb does not
#            explain (Report/<pid>_unexplained_peaks.tsv).
#   "file"   one notch decided on the whole cropped recording and applied to all
#            of it - the behaviour before 2026-09-07. A peak present in one block
#            only is diluted below the z test on a long file, and a harmonic the
#            whole file justifies may be absent from a block.
notch_scope = "block"
notch_block_pad_s = 10.0     # margin either side of a block's outermost trial, s

# PER-SHAFT notching (2026-09-07). IDs or substrings, matched like notch_patients.
# For these patients every harmonic is DECIDED on the shaft's own median PSD and
# NOTCHED on that shaft's channels only, so a line riding on one shaft is caught
# where the montage median would dilute it, and a clean shaft is left alone.
# Everyone else keeps one decision for the whole montage. Orthogonal to
# notch_scope. Per-shaft patients also get PSD/psd_by_shaft.png (one row per shaft,
# shared x, one y range, the shaft's notched harmonics and leftover peaks marked)
# and a `shaft` column in Report/<pid>_notch_audit.tsv and _unexplained_peaks.tsv.
# "EL" would be every Bern patient. The five stripe patients of the 2026-09-07 review,
# plus EL043, EL049 (future) and the MicroEPI patients (raw ids, as in notch_patients;
# their micro shafts are named with a trailing "m" and form their own groups).
#
# EVERY PATIENT, since 2026-09-24. The list below decided it for 14 of 31 and the other
# 17 got one decision for the whole montage, which fails both ways at once: the
# 2026-09-24 audit has PAT_3975 notching 3 of 24 harmonics (a line on one shaft is
# diluted in the montage median and misses the z test) and leaving -7.3 dB holes in the
# three it did take. Per shaft, a line is caught where it lives and a clean shaft is left
# alone. Set notch_shaft_all = False to go back to the list.
notch_shaft_all = True
notch_shaft_patients = ["EL036", "EL037", "EL040", "EL045", "EL048",
                        "EL043", "EL049",
                        "G-01", "G-02", "G-03", "G-04", "G-06",
                        "PAT_6684","PAT_6953"]   # G-05, by its PAT_ id now that it runs on the TRC

# CAP ON THE NOTCH Q, per patient (2026-09-07). The adaptive notch sets
# Q = clip(2*f0/(bg_std+1), 10, 500): 0.7 Hz wide at 350 Hz. EL048's per-block
# audit notched every harmonic and still left the comb 13-17 dB above background -
# a line that is broad or amplitude-modulated walks through a notch that narrow.
# Q 50 is 1 Hz wide at 50 Hz and 7 Hz at 350 Hz, far inside any feature band.
# Patients not listed keep 500, i.e. the behaviour they were processed with.
# NO EFFECT since 2026-09-24: Q is an IIR notion and every patient is on interp now,
# which replaces a measured band instead of ringing a filter. Kept for the day someone
# is put back on iir.
notch_Q_max = {
    "EL036": 50.0, "EL037": 50.0, "EL040": 50.0, "EL045": 50.0, "EL048": 50.0,
}

# NOTCH METHOD per patient (2026-09-07). An IIR notch zeroes a band f0/Q wide - with
# Q 50 that is 9 Hz at 450 Hz, and EL048's per-shaft plots showed 40 dB holes at
# 250-450 Hz while 50 and 100 still kept a residual. "interp" = spectrum
# interpolation (Leske & Dalal 2019): the same harmonic test, then the amplitude
# inside each peak's MEASURED width is replaced by the flanks' mean, phase kept -
# the line goes, the floor stays, no hole. notch_Q_max does not apply to it.
# Unlisted patients keep "iir". Every audit row carries before_db / after_db /
# hole_hw_hz either way, which is the over/under-correction check.
# HOW the interpolation treats the band (2026-09-07, after EL048's stripes survived
# the phase-kept version). The ERSP stripe is trial power over baseline power at the
# harmonic's row: it measures the line's TIME COURSE, and the time course lives in
# the band's phases - keeping them (the paper's choice, right for stationary mains)
# kept the stripe with the power gone. "random" phase makes the band stationary
# floor noise. And a trial-locked line has modulation skirts several Hz wide that
# still reach the ERSP row through the 128-ms window's +-15 Hz main lobe, so each
# band widens by 1 Hz per pass until the next 3 Hz outside it are on the floor, up
# to notch_interp_max_hw_hz. The final width per harmonic is in the audit (hw_hz):
# brain signal inside it is replaced, which at 100 Hz is part of the HG band.
notch_interp_phase = "random"         # "random" | "keep"
# A HARD CEILING ON THE INTERPOLATED HALF-WIDTH. 3.0 Hz since 2026-09-30, was 12.0.
#
# A mains harmonic is a line: peak_geometry measures the real one and caps its own
# estimate at 5 Hz. Everything past that came from the widening loop, which grows the
# band by 1 Hz whenever residual energy sits in the ring just outside it - and at high
# frequencies that residual is often ordinary broadband brain, so it widened until it
# hit the ceiling. At 12.0 that is a 24 Hz hole per harmonic, and the loop reached it
# with n_iter=12, i.e. it never converged, it ran out of passes.
#
# The cost is not cosmetic. High gamma is 70-150 Hz and the 100 and 150 Hz notches sit
# inside it. On EL033's audio block, six shafts (pH_R, aH_R, STG_R, PHG_R, EntG_R, A_R)
# had 29.0 of those 80 Hz interpolated away - 36 % of the band every HFA feature is
# built from, replaced by flank RMS and random phase. At 3.0 Hz the same worst case is
# about 7 %.
notch_interp_max_hw_hz = 3.0

# A FLOOR on the starting half-width, per patient and harmonic (2026-09-28). The widening
# test reads the time-averaged PSD; a residue that is trial-locked but small on average
# passes it and still stripes the ERSP row. EL037's 350 Hz line: hw stayed 1.0 Hz
# (after 0.5-1.4 dB above the floor on every shaft), yet the 350 Hz ERSP row sat
# 1.15 dB below its neighbours over all trials, both halves, all conditions - the
# cohort's deepest stripe (EL036 -0.72 at 350; EL045 -0.59 / -0.49 at 200 / 300).
# The band still widens on top of this floor if the PSD test asks for it; the audit
# shows the width actually used (hw_hz). Check the stripe after a rerun with the row
# bias of the new cubes (mean ERSP at the harmonic row minus its +-2 neighbours).
notch_interp_min_hw_hz = {
    "EL037": {350.0: 5.0},
    # EL045 (third rerun, 2026-09-28 15:47): the 59.94 Hz comb is notched and the reference
    # is clean, yet the 350 Hz row still sits 0.74 dB below its neighbours over every trial
    # (A_L1-4, EntG_L2, TTG_L3 at -1.7) with hw 0.5-1.0 at 350 - the same trial-locked
    # residue as EL037, same remedy.
    "EL045": {350.0: 5.0},
}

# EVERY PATIENT GETS interp, since 2026-09-24. The dict decided it for 12 of 31 and the
# rest kept "iir", which the audit of that day shows digging holes rather than removing
# lines: after_db is NEGATIVE for every iir patient (EL030 -5.9, EL046 -6.6, PAT_3415
# -3.8, PAT_3975 -7.3, PAT_6953 -8.0 dB below background), while the interp patients sit
# at +0.1 to +2.4 dB with band half-widths of 1.0-1.5 Hz, nowhere near the 12 Hz ceiling.
# Same method for everyone, so a difference between two patients' cubes is the patients.
notch_method_default = "interp"
notch_method = {
    # empty: everyone takes notch_method_default. Put a patient here only to make an
    # exception of them, and say why.
}

# A SECOND COMB per patient, notched alongside the mains harmonics. Add an entry
# only after Report/<pid>_unexplained_peaks.tsv has shown the comb: fit_comb ranks
# the candidates. 16.667 Hz is railway traction power (CH / DE / AT); its 3rd,
# 6th and 9th harmonics coincide with 50, 100 and 150 Hz, so a 50 Hz notch alone
# leaves 16.7, 33.3, 66.7, 83.3, 116.7, 133.3 ... untouched.
notch_extra_bases = {
    # EL048: 84.5 / 115.5 Hz sidebands in every block of the 2026-09-07 audit (z 3.2-3.4,
    # 6-9 dB up), 16.667 x 5 and x 7; they sit inside the 100 Hz row's window reach
    "EL048": (16.667,),
    # EL045 (2026-09-28 rerun, after PlaT_L4 left the reference): 359.5, 240 and 180 Hz on
    # A_L / EntG_L / STG_L / TTG_L in every condition (z 11-31, 3-6 dB up), a 59.94 Hz comb
    # - the screen's refresh rate. fit_comb: 59.94 explains 20 of 23 peaks; the rest is the
    # 86.5 / 113.5 Hz pair. The 359.5 Hz line reached the 351.6 Hz ERSP row through the
    # window's main lobe: -0.75 dB over every trial (A_L1-4, EntG_L2, TTG_L3 at -1.7).
    "EL045": (59.94,),
}

# ---------------------------
# Trial filtering & HG plot defaults
# ---------------------------
# TIME SPANS NO TRIAL MAY TOUCH, per patient, in seconds of that patient's recording
# clock (the TRC for PAT_6684). collect_trials drops a trial whose [onset - baseline,
# trial_end] overlaps one, tags it "discharge: <label>" on the HG figure, and counts it
# in Report/<pid>_IQR.tsv as n_dropped_spans. A patient not listed here is untouched.
#   PAT_6684 (2026-09-14): the electrographic seizure on TSP4-5 (the TRC's own "Crise"
#   and "Fin EEG" notes bracket it) and the posterior-hippocampal / amygdala polyspike
#   bursts, found on the bipolar TRC as 10-45 Hz envelope > 6 MAD for >= 1 s on
#   HPG1-4, HAG1-3 or AG1-3, merged when closer than 1 s, padded by 0.5 s. Edit freely;
#   the labels are only for the figure.
bad_time_spans = {
    "PAT_6684": [
    (40.3, 43.8, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (121.3, 123.7, "polyspike burst HAG1-3+HPG1-4"),
    (133.0, 136.1, "polyspike burst AG1-3"),
    (232.5, 234.9, "polyspike burst AG1-3+HAG1-3"),
    # (242.0, 420.3, "seizure TSP4-5"),   # removed 2026-09-14: the discharge stayed on TSP4-5; those
    #                                     # picture trials are kept, TSP contacts to be judged by eye
    (254.4, 260.2, "polyspike burst AG1-3+HPG1-4"),
    (272.1, 274.5, "polyspike burst AG1-3+HPG1-4"),
    (349.2, 352.8, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (394.3, 397.6, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (403.6, 406.2, "polyspike burst HAG1-3"),
    (464.0, 466.1, "polyspike burst HPG1-4"),
    (475.2, 479.0, "polyspike burst AG1-3"),
    (502.1, 505.4, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (520.8, 523.4, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (551.9, 556.3, "polyspike burst HPG1-4"),
    (573.9, 576.7, "polyspike burst AG1-3"),
    (600.4, 603.8, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (669.1, 676.1, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (716.0, 718.8, "polyspike burst HAG1-3+HPG1-4"),
    (749.4, 751.8, "polyspike burst HAG1-3+HPG1-4"),
    (792.3, 805.0, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (827.4, 829.4, "polyspike burst HPG1-4"),
    (859.9, 862.0, "polyspike burst HPG1-4"),
    (904.3, 906.7, "polyspike burst HAG1-3+HPG1-4"),
    (939.7, 947.4, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1092.8, 1100.2, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1138.0, 1144.4, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1165.6, 1167.8, "polyspike burst HAG1-3+HPG1-4"),
    (1247.3, 1256.3, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1257.4, 1264.5, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1350.6, 1354.3, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1359.4, 1362.0, "polyspike burst HPG1-4"),
    (1376.8, 1379.1, "polyspike burst HAG1-3"),
    (1386.2, 1388.8, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1390.2, 1393.6, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1398.3, 1403.9, "polyspike burst HAG1-3+HPG1-4"),
    (1429.1, 1431.5, "polyspike burst HPG1-4"),
    (1431.7, 1434.9, "polyspike burst HAG1-3"),
    (1436.5, 1439.1, "polyspike burst HPG1-4"),
    (1448.0, 1451.4, "polyspike burst AG1-3+HAG1-3"),
    (1453.5, 1457.7, "polyspike burst HAG1-3+HPG1-4"),
    (1479.7, 1482.0, "polyspike burst HAG1-3+HPG1-4"),
    (1522.3, 1525.2, "polyspike burst AG1-3+HAG1-3+HPG1-4"),
    (1536.8, 1539.1, "polyspike burst HAG1-3"),
    ],
}

min_stim_s   = 0.5
# shortest response (trial_end - offset) a trial may have; responses under this are
# dropped as "response < Xs". 1.0 s was collect_trials' own default until 2026-09-14
# and 140 now passes this value, so lowering it here is what brings fast trials back.
# 0.2 s since 2026-09-24: at 1.0 s the filter was throwing away correct fast answers -
# a one-syllable picture name is under a second on a good trial - and a patient who is
# quick lost a chunk of their trials to it. 0.2 s only keeps out responses too short to
# hold a word.
min_post_s   = 0.2
max_post_s   = 10.0
iqr_k        = 1.5
# A LOWER-FENCE k per patient (2026-10-16, Lora): the IQR rule drops a response shorter than
# Q1 - k*IQR; a patient listed here uses this k on that side only, the upper fence keeps
# iqr_k. PAT_3975: more lenient towards fast responses (3.0 keeps picture trial 34 at 1.40 s,
# the one fast response the 1.5 fence took; the other duration outliers are slow ones).
iqr_k_low    = {"PAT_3975": 3.0}
# NO IQR RULE for the listed conditions of a patient (2026-11-16, Lora): {patient: (conditions)}.
# The duration-outlier rule is skipped there; the stimulus floor, min_post_s .. max_post_s and
# "correct only" still apply. PAT_6717 reading: 23 trials over two runs, all correct, and the
# rule took two of them (responses of 6.3 s and 9.3 s; fence 5.8 s). The first reading trial
# (17.6 s) stays out through max_post_s.
iqr_skip     = {"PAT_6717": ("reading",)}
hg_band      = (70.0, 150.0)
hg_smooth_ms = 25
hg_vmin      = -6.5
hg_vmax      = 6.5

## PATIENT CONFIGS ##

PAT_PATIENTS = [] #[2868, 3066, 3301, 3390, 3415, 3455, 3965, 3975, 3780]

PAT_PRESETS = {
    2868: dict(trig="PHOTO",  flip=True, time_range=(140, 1500), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
    3066: dict(trig="Xe1",   flip=False, time_range=(260, 1900), invalid_trials=[0,1,2,53,54,55,104,105,106,112], trial_ids=["picture"]*54 + ["auditory"]*50 + ["reading"]*53, fake_trials=[155], manual_trig=None),
    3301: dict(trig="PHOTO",  flip=False, time_range=(0, 1900),   invalid_trials=[], trial_ids=["picture"]*54, fake_trials=[], manual_trig="PAT_3301__FLM_picture__triggerPD.tsv"),
    3390: dict(trig="PHOTO",  flip=True, time_range=(170, 1222), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
    3415: dict(trig="photo",  flip=False, time_range=(30, 1500),  invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
    3455: dict(trig="photo",  flip=False, time_range=(250, 1836), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
    3965: dict(trig="x1",    flip=True, time_range=(40, 1311),  invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
    3975: dict(trig="E2",    flip=False, time_range=(200, 1550), invalid_trials=[], trial_ids=["picture"]*50 + ["auditory"]*50 + ["reading"]*51, fake_trials=[], manual_trig="PAT_3975__FLM_all.tsv"),
    3780: dict(trig="X2",    flip=False, time_range=(0, -1),     invalid_trials=[], trial_ids=["picture"]*51 + ["auditory"]*50 + ["reading"]*50, fake_trials=[], manual_trig="PAT_3780_FLM_all.tsv"),
    6953: dict(trig="X2", flip=False, time_range=(189, 1182),     invalid_trials=[59,92], trial_ids=["picture"]*51 + ["auditory"]*60 + ["reading"]*58, fake_trials=[52, 59, 60, 62, 63,84+5,93+6,106+7,117,118,119,120], manual_trig=None), #92,93, 113, 117
    1327: dict(trig="X2", flip=False, time_range=(0, -1), invalid_trials=[],
               trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53,
               fake_trials=[], manual_trig=None),
    # PAT_1327's preset above is only read by 140 --pd. The ERSP run does not touch it:
    # process_patient goes straight to RAW_CONCAT + the prep0 tables.
    #
    # DO NOT RUN 140 --pd ON THIS PATIENT. trig="X2" cannot work here: PAT_1327's diode is
    # SPLIT over X1 and X2, and each of them alone is a fast carrier that is high about
    # 44% of the time whatever is on the screen. Only the DIFFERENCE carries the task, as
    # a step that decays back to zero (the input is AC-coupled), so the state is the sign
    # of the smoothed X1-X2 and not a level on either channel. Detecting on X2 alone is
    # what produced the 14-row picture table in prep0/prep0/ with stimulus "durations" of
    # 0.06 s and 117 s. pat_1327_build_triggers.py does it properly and writes all three
    # tables; the trial-by-trial check is prep0/PAT_1327_LM_photodiode_check.png.
    #
    # PAT_6717 (2026-11-16) has NO entry here, on purpose. Its diode is split over X1 and X2
    # like PAT_1327's, so 140 --pd cannot read it on one channel; with no preset --pd only
    # prints "[skip] no preset" and writes nothing. Its prep0 tables
    # (PAT_6717_LM_*__X1minusX2_2026-11-16.tsv) come from X1 - X2, 25 ms mean, Schmitt
    # trigger at +-40 uV, matched row by row to the five logs: picture 51, audio 50 (two
    # runs), reading 23 (two runs, the first three of each kept on Lora's word). Left out:
    # the three training trials of the picture and audio blocks, and the 15 rows clicked
    # through at the four restarts. The figure is outputs/photodiode_check/PAT_6717_photodiode.png.

}

# PAT_PRESETS is keyed by INT (3455) but patient_ids supplies STRINGS (PAT_3455),
# so PAT_PRESETS.get(pid) silently returned None for every HUG patient. That is the
# same id-spelling mismatch that made build_paths_for_patient look for PAT_PAT_3455;
# it just fails quietly here instead of raising. Register every spelling.
PAT_PRESETS.update({str(_k): _v for _k, _v in list(PAT_PRESETS.items())})
PAT_PRESETS.update({f"PAT_{_k}": _v for _k, _v in list(PAT_PRESETS.items())
                    if not str(_k).startswith("PAT_")})

# EL_PATIENTS = ["EL030","EL034","EL035","EL036","EL037","EL038","EL039","EL040","EL042","EL043","EL044","EL045"]
EL_PATIENTS = ["EL033","EL034","EL036","EL039","EL040","EL041","EL043","EL044","EL045"]

# NOTE on invalid_trials (both preset tables): in 140's --pd path they only colour the
# photodiode figure red - parse_and_save writes every paired trial (include_invalid=True).
# A practice trial stays out of the analysis only when the log scores it as not correct,
# or when the prep0 table was built by a dedicated script (EL038, EL043, EL051, EL052).
# fake_trials, by contrast, ARE removed from the detected pulses. (Documented 2026-09-24.)
EL_PRESETS = {
    "EL030": dict(trig="DC6", flip=False, time_range=(280, 1600), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig="sub-EL030_task-LanguageMapping_timestamp-20-2-2024(13h57m48s)_lang-GER_events.tsv"),
    "EL033": dict(trig="DC6", flip=False, time_range=(280, 1782), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*53 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None) #"EL033_20240524_HUG_20250206_onsets_offsets_FBM_all_LM_.tsv"
    ,
    "EL034": dict(trig="DC6", flip=False, time_range=(24, -1),     invalid_trials=[], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[54,55,56,57,58,59,158], manual_trig=None),
    "EL035": dict(trig="DC6", flip=False, time_range=(0, -1),     invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[160], manual_trig=None),
    "EL036": dict(trig="DC6", flip=False, time_range=(0, -1),     invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[160,161], manual_trig=None),
    "EL037": dict(trig="DC6", flip=False, time_range=(0, -1),     invalid_trials=[0,1,2,54,55,56], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[160], manual_trig=None),
    # EL038: prep0 rebuilt 2026-09-24 by el038_rebuild_triggers.py from the FULL session log
    # (53 audio / 53 reading rows; the raw/ copy of the log and this preset's fake / invalid
    # lists describe the 2025 detection that lost 14 audio + 2 reading trials in a DC6 drift).
    # Do not run 140 --pd for EL038 with this preset: it would regress the tables.
    "EL038": dict(trig="DC6", flip=False, time_range=(130, -1),   invalid_trials=[51,52,53,104,105,106], trial_ids=["picture"]*51 + ["auditory"]*56 + ["reading"]*53, fake_trials=[77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93], manual_trig="EL038_20241112_HUG_20250207_onsets_offsets_FBM_all_LM_.tsv"),
    "EL039": dict(trig="DC6", flip=True, time_range=(0, 1458),invalid_trials=[], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[160], manual_trig=None),
    "EL040": dict(trig="DC6", flip=True, time_range=(100, 1900), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[160], manual_trig=None),
    "EL042": dict(trig="DC6", flip=True, time_range=(0, -1),     invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*55 + ["auditory"]*53 + ["reading"]*53, fake_trials=[160], manual_trig=None),
    # EL043 runs on the two recordings joined (cfg.RAW_CONCAT): 1810 s skips the bad picture
    # naming of 17 June, the window then runs to the end of the 18 June file (3773.5 + 877 s)
    # where the good picture block sits (see el043_build_picture_triggers.py). The trial ids
    # and invalid indices describe the pulses of file 1 followed by the 54 picture pulses of
    # file 2 - only the photodiode extraction reads them; the ERSP run reads prep0.
    "EL043": dict(trig="DC6", flip=True, time_range=(1810, 4650), invalid_trials=[32,33,34,35,36,65,91,92,93,107,109,111,112,127,129,136], trial_ids= ["auditory"]*53 + ["reading"]*53 + ["picture"]*54, fake_trials=[], manual_trig=None),
    # the 18 June file on its own (what el043_build_picture_triggers.py runs the detector with):
    # "EL043": dict(trig="DC6", flip=True, time_range=(31, 863), invalid_trials=[], trial_ids=["picture"]*54, fake_trials=[], manual_trig=None),
    "EL044": dict(trig="DC6", flip=False, time_range=(2478, 4290),invalid_trials=[0,1], trial_ids=["picture"]*2 + ["auditory"]*53 + ["reading"]*0, fake_trials=[], manual_trig=None),
    "EL045": dict(trig="DC6", flip=False, time_range=(176, 1468), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),

    "EL046": dict(trig="DC6", flip=False, time_range=(21120, 23320), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
    # "EL048": dict(trig="DC6", flip=False, time_range=(0, 1492), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),    
    "EL048": dict(trig="DC6", flip=False, time_range=(17700, 19180), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
    # EL051 (Bern, 2026-09-01): the task was run in two parts on two recordings - the
    # morning file holds the picture block and an audio block that was interrupted and
    # abandoned after 24 trials; the afternoon file holds the full audio and reading
    # blocks. RAW_CONCAT below makes the two files one recording; the triggers are the
    # photodiode pulses read per file by el051_build_triggers.py and written on the
    # concatenated sample axis, so detection is bypassed (manual_trig) and time_range,
    # flip and invalid_trials do not apply. The 24 morning audio trials are left out.
    "EL051": dict(trig="DC6", flip=False, time_range=(0, -1), invalid_trials=[],
                  trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[],
                  manual_trig="prep0/EL051_LM_manual_trigs_concat.tsv"),
    # EL031 (2026-10-07): three recordings joined by RAW_CONCAT, one block each. Detection
    # is bypassed: el031_build_triggers.py reads DC6 of each file, drops the 3 training
    # picture trials and the strays (6 picture rows in the audio session, 3 picture + 1
    # audio in the sentence session), and writes the triggers on the joined axis plus the
    # merged events table 140 reads. 51 picture, 23 auditory (the patient fell asleep,
    # 20 correct), 53 reading - the builder warns if the recordings give other counts.
    "EL031": dict(trig="DC6", flip=False, time_range=(0, -1), invalid_trials=[],
                  trial_ids=["picture"]*51 + ["auditory"]*23 + ["reading"]*53, fake_trials=[],
                  manual_trig="prep0/EL031_LM_manual_trigs_concat.tsv"),
    # EL052 (2026-09-15): one recording, blocks run AUDIO -> READING -> PICTURE, logged in two
    # files. Its photodiode is inverted (dark while a stimulus is on), so flip=True; the two
    # dips after 1640 s are not trials. Detection is bypassed: el052_build_triggers.py reads
    # the dips itself, checks them against both logs and writes the manual table plus the
    # merged events table (the two aborted picture rows and the aborted audio row left out).
    "EL052": dict(trig="DC6", flip=True, time_range=(0, 1640), invalid_trials=[],
                  trial_ids=["auditory"]*53 + ["reading"]*53 + ["picture"]*54, fake_trials=[],
                  manual_trig="prep0/EL052_LM_manual_trigs.tsv"),
    # EL056 (Bern, 2026-11-17; added 2026-11-19): the Natus restarted between the audio block and
    # the sentence reading, so the task sits in two h5 files joined by RAW_CONCAT (picture + audio
    # in the 09:24 file, reading in the 09:44 file; the 08:33 file is not the task). One events
    # log, 54 / 53 / 53 rows. Photodiode = DC6, INVERTED like EL052's (dark while a stimulus is
    # on): checked 11-19 per file, 107 + 53 dark pulses of 1.0 s (picture), 3.2-7.2 s (audio, GER
    # set) and 3.5 s (reading), onset intervals within 30 ms of the log, no stray pulse longer
    # than 20 ms. The ~75 s of recording lost at the restart only shifts the lag between the
    # files; pulses pair with the log in order.
    # The detector finds 162 dark pulses: #107 (0.12 s at 1087.1 s) is the Natus stop at the end
    # of file 1, #161 (14 s at 1617 s) the dark screen after the last reading trial. fake_trials
    # drops them; invalid_trials would only flag them and parse_and_save still counts 162.
    "EL056": dict(trig="DC6", flip=True, time_range=(0, -1), invalid_trials=[],
                  trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[107, 161],
                  manual_trig=None),
}

# ---- recordings split over several files ------------------------------------------------
# One entry per patient whose experiment sits in more than one raw file: the files, in
# recording order, inside the patient's raw/ folder. Both loaders (lf_io_utils.
# load_raw_for_patient for the analysis, LF_pd.load_patient_raw for the photodiode
# extraction) concatenate them along time into one signal, so every prep0 sample index is
# on that concatenated axis - which is what el051_build_triggers.py writes. Channel names
# and sampling rate must agree across the files; the loader checks.
RAW_CONCAT = {
    "EL051": ["EL051_20260901_09h45m28_15min.h5", "EL051_20260901_14h29m54_18min.h5"],
    # EL056 (2026-11-19): picture + audio in the 18-min file, reading in the 9-min file recorded
    # after the Natus restart (see EL_PRESETS). File 2 begins at sample 1,113,344 = 1087.25 s of the
    # joined axis. The 39-min file of 08:33 is not the task and is left out.
    "EL056": ["EL056_20261117_09h24m56_18min.h5", "EL056_20261117_09h44m19_9min.h5"],
    # PAT_1327 (2026-09-24): the task spans two Micromed files - it starts in the last
    # third of the 36-min one (the photodiode is flat for the first 23 minutes) and runs
    # to the end of the 10-min one. Without this entry load_first_raw_in_dir takes the
    # first .TRC only and the last third of the task is simply absent, with nothing to
    # say so. File 2 begins at sample 4,440,448 of the joined axis; the prep0 tables that
    # pat_1327_build_triggers.py writes are on that axis.
    #
    # THE JOIN IS NOT SEAMLESS. File 1 lasts 2168.188 s and file 2's header says it starts
    # 2169 s after file 1's, so about 0.8 s of recording is missing between them (the
    # header clock counts whole seconds). Two consequences: everything after sample
    # 4,440,448 sits ~1 s early against the stimulus computer's clock - which is exactly
    # the "1 s step" the events log appears to take at trial 89, the first trial after the
    # boundary - and there is a step in every channel at that sample. The one auditory
    # trial whose epoch contained it is dropped by the trigger builder.
    "PAT_1327": ["EEG_2935940.TRC", "EEG_2935950.TRC"],
    # EL043 (2026-09-21): the picture naming of 17 June was bad and redone on 18 June in a
    # second, shorter recording (raw/2ndrun_PictureNaming, 877 s, same 140 channels at 1024
    # Hz). Joined after the 63-min file, file 2 starts at sample 3864064 = 3773.5 s; the
    # picture trigger table on that axis is written by el043_build_picture_triggers.py,
    # the audio / reading tables are file 1's and need no shift.
    "EL043": ["EL043_20250617_16h01m36_63min_HUG_LM.h5",
              r"2ndrun_PictureNaming\EL043_20250618_11h04m06_15min_HUG_LM.h5"],
    # EL031 (2026-10-07): three recordings, one block each, in the order the blocks were
    # run - pictures (19 Mar 09:29, 912 s), audio (19 Mar 10:45, 846 s, stopped after 23
    # trials), sentence (20 Mar 14:22, 846 s). el031_build_triggers.py writes the manual
    # triggers on this joined axis; see RAW_CONCAT_RENAME for the shaft the 20 Mar file
    # spells differently.
    "EL031": ["EL031_20240319_HUG_picturesLM.EDF",
              "EL031_20240319_HUG_audioLM.EDF",
              "EL031_20240320_HUG_sentenceLM.EDF"],
    # PAT_6717 (2026-11-16): ONE file, on purpose. raw/ holds two Micromed files and the task
    # is entirely in the second. EEG_2945814.TRC (35 min, recorded first) has no trial: the
    # photodiode inputs X1 / X2 were not plugged in until 570 s and are flat afterwards.
    # Without this entry load_first_raw_in_dir takes that first file. The prep0 tables are in
    # samples of EEG_2945818.TRC alone (2048 Hz, 33.7 min, 4,145,280 samples).
    # The task was stopped and started again four times, so there are five logs; raw/
    # sub-6717_task-LanguageMapping_merged_events.tsv is the five on one clock (onset +
    # 49.603 s = time in this file), every row tied to its photodiode pulse.
    "PAT_6717": ["EEG_2945818.TRC"],
}

# A shaft spelled differently in one of a patient's RAW_CONCAT files: {patient: {old
# prefix: new prefix}}, applied to every file's channel names before they are compared
# and joined (the contact number is kept). EL031's first shaft is antSFG1-8 in the two
# 19 March files and in the Lookup workbook, antSUP1-8 in the 20 March file.
RAW_CONCAT_RENAME = {
    "EL031": {"antSUP": "antSFG"},
}

# MICROEPI_PATIENTS = ["G-01","G-02","G-03","G-04","G-05"]

# MICROEPI_PRESETS = {
#     "G-01": dict(trig="ainp3", flip=False, time_range=(100, 1300), invalid_trials=[0,1,2,54,55,56,107,108,109], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
#     "G-02": dict(trig="ainp3", flip=False, time_range=(100, 1300), invalid_trials=[], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
#     "G-03": dict(trig="PHOTO", flip=False, time_range=(100, 1300), invalid_trials=[], trial_ids=["picture"]*54 + ["auditory"]*53 + ["reading"]*53, fake_trials=[], manual_trig=None),
#     "G-04": dict(trig="X2",    flip=False, time_range=(0, -1),     invalid_trials=[], trial_ids=["picture"]*51 + ["auditory"]*50 + ["reading"]*50, fake_trials=[], manual_trig="PAT_3780_FLM_all.tsv"),
#     "G-05": dict(trig="ainp3", flip=False, time_range=(100, 1300), invalid_trials=[], trial_ids=["picture"]*51 + ["auditory"]*50 + ["reading"]*50, fake_trials=[], manual_trig=None),
# }


# ---------------------------------------------------------------------------
# MicroEPI .mat → macro-only pipeline (G-04 / G-05 / G-06)
# ---------------------------------------------------------------------------
# These patients are processed in 140 via the MicroEPI .mat loader from
# `lf_micromacro.load_microepi_macros_for_pipeline`. Only macro channels
# (`dataEcog`) are used; micros are ignored. Outputs are saved under the
# `pat_name` (PAT_<bids_num>) so they sit alongside the regular PAT cohort
# downstream — same procedure, same output sizes.
# ---------------------------------------------------------------------------
# MicroEPI .mat pipeline (G-01 through G-06, Geneva microEPI cohort)
#
# 140 loads these via `lf_micromacro.load_and_concatenate_mats` → builds a
# combined (macros + micros) signal matrix → WM-rereferences macros only →
# optionally subtracts a single anchor electrode from micros → runs the
# standard notch / ERSP / HG / cluster-export downstream.
#
# Per-preset keys
#   pat_name            : str — output dir name (e.g. "PAT_5515"); matches BIDS sub-XXXX
#   data_dir            : abs path to the folder containing the .mat exports
#   mat_files           : list[str] — per-block .mat filenames inside data_dir
#   tsv_file            : str — behavioral events TSV filename (in data_dir)
#   electrodes_tsv      : glob pattern to the BIDS electrodes.tsv (for WM derivation)
#   trig, flip, time_range, invalid_trials, trial_ids, fake_trials, manual_trig
#                       : same semantics as PAT_PRESETS / EL_PRESETS
#   micro_reref_anchor  : OPTIONAL str — channel name to subtract from every
#                         micro (e.g. a quiet macro contact like "G2"). If
#                         absent or None, micros stay raw. WM reref always
#                         skips micros (no exception to this rule for now).
# ---------------------------------------------------------------------------

# G-05 is out of this list since 2026-09-12: it runs as PAT_6684 on its TRC through the
# standard loader (PATH_OVERRIDES below). Its .mat preset is kept, commented, further down.
MICROEPI_MAT_PATIENTS = ["G-01", "G-02", "G-03", "G-04", "G-06"]

_NASAC           = r"\\nasac-m2.unige.ch\m-HumanNeuronLab"
_BIDS_ELEC_MICROEPI = _NASAC + r"\DATARAW\BIDS_elec\MICROEPI"
_MICROEPI_RAW    = _NASAC + r"\DATARAW\MICROEPI"

# WHERE A PATIENT'S FILES ARE WHEN THEY ARE NOT WHERE THE COHORT LAYOUT SAYS.
# build_paths_for_patient derives raw/ and prep0/ from base_root (base_root\data_LM\raw,
# base_root\data_LM\prep0) and electrodes_tsv_path_for_patient returns electrodes_tsv,
# for the ids listed here; everyone else keeps the automatic paths.
#   PAT_6684 = MicroEPI G-05, processed from its Micromed TRC (2026-09-12). The TRC has no
#   photodiode channel; the trial tables in its prep0 are the Blackrock-photodiode tables
#   moved onto the TRC clock (TRC sample = export sample - 191936; the export's ECoG axis
#   IS this TRC, checked at lag 0, and the micro stream sits on it to within ~10 ms by
#   event-triggered averages). The electrodes TSV is the MicroEPI one (sub-6684).
PATH_OVERRIDES = {
    "PAT_6684": {
        "base_root":      _MICROEPI_RAW + r"\MicroEPI-G-05\task_FBM",
        "electrodes_tsv": _BIDS_ELEC_MICROEPI + r"\sub-6684\ieeg\*_electrodes.tsv",
    },
}

MICROEPI_MAT_PRESETS = {
    "G-01": {
        "pat_name":       "PAT_5515",      # adjust BIDS num if different
        "data_dir":       _MICROEPI_RAW+ r"\MicroEPI-G-01\task_otherlabs\exp_Lora1FLM_all\prep",
        "mat_files":      ["f0001_export_Labs_phmicrodown.mat",
                           "f0002_export_Labs_phmicrodown.mat"],
        "tsv_file":       "sub-MicroEpiG01_task-LanguageMapping_timestamp-28-11-2024(15h52m8s)_lang-FRE_events.tsv",
        "electrodes_tsv": _BIDS_ELEC_MICROEPI + r"\sub-5515\ieeg\*_electrodes.tsv",
        "trig":           "photodiode",
        "flip":           True,
        "time_range":     (190, 1614),
        "invalid_trials": [0,1,2,54,55,56,107,108,109],
        "trial_ids":      ["picture"]*54 + ["auditory"]*53 + ["reading"]*53,
        "fake_trials":    [],
    },
    "G-02": {
        "pat_name":       "PAT_5533",
        "data_dir":       _MICROEPI_RAW + r"\MicroEPI-G-02\task_otherlabs\Lora_FLM\prep",
        "mat_files":      ["f0001_export_Labs_ph.mat",
                           "f0002_export_Labs_ph.mat"],
        "tsv_file":       "sub-Microepi02_task-LanguageMapping_timestamp-16-1-2025(13h56m0s)_lang-FRE_events.tsv",
        "electrodes_tsv": _BIDS_ELEC_MICROEPI + r"\sub-5533\ieeg\*_electrodes.tsv",
        "trig":           "photodiode",
        "flip":           True,
        "time_range":     (10, 1295),
        "invalid_trials": [0,1,2,54,55,56,107,108,109],
        "trial_ids":      ["picture"]*54 + ["auditory"]*53 + ["reading"]*53,
        "fake_trials":    [],
    },
    "G-03": {
        "pat_name":       "PAT_6619",
        "data_dir":       _MICROEPI_RAW + r"\MicroEPI-G-03\task_FBM\exp3_Lora1_LM_CLA_CLV\prep",
        "mat_files":      ["f0001_export_Labs_ph.mat",
                           "f0002_export_Labs_ph.mat",
                           "f0003_export_Labs_ph.mat"],
        "tsv_file":       "sub-microepig03_task-LanguageMapping_timestamp-7-3-2025(14h59m34s)_lang-FRE_events.tsv",
        "electrodes_tsv": _BIDS_ELEC_MICROEPI + r"\sub-6619\ieeg\*_electrodes.tsv",
        "trig":           "photodiode",
        "flip":           True,
        "time_range":     (1690, 290),
        "invalid_trials": [0,1,2,54,55,56,107,108,109],
        "trial_ids":      ["picture"]*54 + ["auditory"]*53 + ["reading"]*53,
        "fake_trials":    [],
    },
    "G-04": {
        "pat_name":       "PAT_6704",
        "data_dir":       _MICROEPI_RAW + r"\MicroEPI-G-04\task_FBM\data_LM\exp4_Lora\prep",
        "mat_files":      ["f0001_export_Labs_phmicrodown.mat",
                           "f0002_export_Labs_phmicrodown.mat"],
        "tsv_file":       "sub-MicroEpi-G-04_task-LanguageMapping_timestamp-7-4-2025(14h55m53s)_lang-FRE_events.tsv",
        "electrodes_tsv": _BIDS_ELEC_MICROEPI + r"\sub-6704\ieeg\*_electrodes.tsv",
        "trig":           "photodiode",
        "flip":           False,
        "time_range":     (540, 1840),
        "invalid_trials": [0,1,2,54,55,56,107,108,109],
        "trial_ids":      ["picture"]*51 + ["auditory"]*50 + ["reading"]*59,
        "fake_trials":    [107,108,109,110,111,112,113,114,115,116],
    },
    # G-05 .mat route, retired 2026-09-12 (runs as PAT_6684 on the TRC; see PATH_OVERRIDES)
#     "G-05": {
#         "pat_name":       "PAT_6684",
#         "data_dir":       _MICROEPI_RAW + r"\MicroEPI-G-05\tasks\exp9_JonathanFLM_2025_06_18\prep",
#         "mat_files":      ["f0001_export_Labs_phmicrodown.mat",
#                            "f0002_export_Labs_phmicrodown.mat"],
#         "tsv_file":       "sub-microepi-g-05_task-LanguageMapping_datetime-18-6-2025(15h39m19s)_language-FRE_events.tsv",
#         "electrodes_tsv": _BIDS_ELEC_MICROEPI + r"\sub-6684\ieeg\*_electrodes.tsv",
#         "trig":           "photodiode",
#         # the photodiode fades across this file, so each condition block is centred and
#         # scaled on its own before detection - otherwise the brightest block sets the
#         # threshold for all three. "auto" places the edges from a permissive first pass
#         # grouped by the runs in trial_ids; a list of [t0, t1] in seconds overrides it.
#         "pd_blocks":      [[100,556],[620,1050],[1196,1602]], #"auto",
#         "flip":           True,
#         "time_range":     (100, 1700),
#         "invalid_trials": [0,1,2,107,108,109],
#         "trial_ids":      ["picture"]*54 + ["auditory"]*51 + ["reading"]*53,
#         "fake_trials":    [54,55,56],
#     },
    "G-06": {
        "pat_name":       "PAT_6854",
        "data_dir":       _MICROEPI_RAW + r"\MicroEPI-G-06\tasks\exp1_lora_2026_01_29_withmicro\prep",
        "mat_files":      ["f0001_export_Labs_phmicrodown.mat",
                           "f0002_export_Labs_phmicrodown.mat"],
        "tsv_file":       "sub-6854_task-LanguageMapping_datetime-29-1-2026(17h33m57s)_language-FRE_events.tsv",
        "electrodes_tsv": _BIDS_ELEC_MICROEPI + r"\sub-6854\ieeg\*_electrodes.tsv",
        "trig":           "photodiode",
        "flip":           True,
        "pd_blocks":      "auto",     # see G-05: per-block equalisation before detection
        "time_range":     (700, 2080),
        "invalid_trials": [0,1,2,54,55,56,107,108,109],
        "trial_ids":      ["picture"]*54 + ["auditory"]*53 + ["reading"]*53,  # adjust if needed
        "fake_trials":    [],
    },
}