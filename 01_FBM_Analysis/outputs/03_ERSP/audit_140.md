# 140 run audit - fmax 400 Hz - 2026-11-26 10:59

33 patients in cfg.patient_ids; 33 with a log; 33 ok. Cube tree: `outputs\03_ERSP`.

## 1. Run, channels, reference

| patient | sys | start | min | status | crop (cfg) | in | neural | unk drop | aux drop | bad listed | reference | WM source | WM n | WM excluded (bad) | WM kept as data | ch at ERSP stage | removed: bad list | removed: not listed | listed but not recorded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PAT_6854 | MicroEPI | 2026-11-25 20:04 | 33.1 | ok | 700-2080 s | 249 | 216 | 3 | 33 | 77 | WM reference, 34 contacts (selective: WM contacts stay as data) | BIDS TSV (MicroEPI) | 34 | AD8 HAG5 IAD1 IMG1 TBG4 | · | 136 | 0 | · | TBG1 TBG2 HAG1 HAG2 IAD10 TBG3 IPG16 IMG2 HAG3 HAD1 HAD2 AG1 AG2 AD1 AD2 AD3 AD4 AD5 AD6 AD7 AD9 HAD3 HAD4 HAD5 HAD6 HAD7 HAD8 HAD9 AG3 AG4 AG5 AG6 AG7 AG8 AG9 HAG4 HAG6 HAG7 HAG8 HAG9 HADm1 HADm2 HADm3 HADm4 HADm5 HADm6 HADm7 HADm8 ADm1 ADm2 ADm3 ADm4 ADm5 ADm6 ADm7 ADm8 HAGm1 HAGm2 HAGm3 HAGm4 HAGm5 HAGm6 HAGm7 HAGm8 AGm1 AGm2 AGm3 AGm4 AGm5 AGm6 AGm7 AGm8 |
| PAT_6704 | MicroEPI | 2026-11-25 21:14 | 31.3 | ok | 540-1840 s | 207 | 189 | 6 | 18 | 58 | WM reference, 18 contacts (selective: WM contacts stay as data) | BIDS TSV (MicroEPI) | 18 | AD8 FOD5 HAD7 IAD1 | THD1 THD3 THD4 | 126 | 0 | · | ainp1 IPD8 FOD1 FOD6 FPD6 HADm1 HADm2 HADm3 HADm4 HADm5 HADm6 HADm7 HADm8 HADm9 HADm10 HADm11 HADm12 PHDm1 PHDm2 PHDm3 PHDm4 PHDm5 PHDm6 PHDm7 PHDm8 PHDm9 PHDm10 PHDm11 PHDm12 TPDm1 TPDm2 TPDm3 TPDm4 TPDm5 TPDm6 TPDm7 TPDm8 TPDm9 TPDm10 TPDm11 TPDm12 FODm1 FODm2 FODm3 FODm4 FODm5 FODm6 FODm7 FODm8 FODm9 FODm10 FODm11 FODm12 AD12 |
| PAT_5515 | MicroEPI | 2026-09-30 20:26 | 25.7 | ok | 190-1614 s | 168 | 150 | 5 | 18 | 2 | WM reference, 20 contacts (selective: WM contacts stay as data) | BIDS TSV (MicroEPI) | 20 | · | · | 143 | 0 | · | FOD6 FOD8 |
| PAT_5533 | MicroEPI | 2026-11-25 21:45 | 43.4 | ok | 10-1295 s | 180 | 169 | 5 | 11 | 2 | WM reference, 27 contacts (selective: WM contacts stay as data) | BIDS TSV (MicroEPI) | 27 | · | · | 162 | 0 | · | HAG5 HAG6 |
| PAT_6619 | MicroEPI | 2026-11-25 22:29 | 31.9 | ok | 1690-290 s | 158 | 144 | 11 | 14 | 2 | WM reference, 17 contacts (selective: WM contacts stay as data) | BIDS TSV (MicroEPI) | 17 | · | · | 132 | 0 | · | CAD15 HAD9 |
| EL030 | Bern | 2026-09-30 22:03 | 10.3 | ok | 280-1600 s | 137 | 103 | 14 | · | 2 | WM reference, 5 contacts (skipped as data) | BIDS TSV | 5 | · | · | 82 | 0 | · | EntG_R18 aH_L11 |
| EL031 | Bern | 2026-10-09 10:45 | 6.6 | ok | none | 83 | 48 | 0 | · | 5 | WM reference, 0 contacts (skipped as data) | Lookup workbook | 0 | · | · | 43 | 0 | · | SPL10 SPL11 SPL12 SPL9 latSFG8 |
| EL033 | Bern | 2026-10-05 23:39 | 9.3 | ok | 280-1782 s | 124 | 92 | 8 | · | 13 | WM reference, 9 contacts (skipped as data) | BIDS TSV | 9 | PHGR4 | · | 63 | 0 | · | aH_L1 aH_L2 aH_L3 aH_L4 aH_L5 aH_L6 aH_L7 aH_L8 aH_L9 aH_L10 aH_L11 aH_L12 |
| EL034 | Bern | 2026-10-16 02:18 | 7.9 | ok | none | 137 | 105 | 27 | · | 6 | WM reference, 23 contacts (skipped as data) | BIDS TSV | 23 | AHL7 | · | 52 | 0 | · | MFG-10 MFG-11 MFG-12 OFG-L15 aH-L12 |
| EL035 | Bern | 2026-09-30 21:14 | 13.9 | ok | none | 156 | 125 | 3 | · | 24 | WM reference, 10 contacts (skipped as data) | BIDS TSV | 10 | PHGR10 | · | 87 | 0 | · | EntG_R7 EntG_R8 EntG_R9 EntG_R10 EntG_R11 Fopc_R1 Fopc_R2 Fopc_R3 Fopc_R4 Fopc_R5 pHG_R11 pHG_R12 CinG_R1 CinG_R3 CinG_R5 CinG_R7 aI_R1 aI_R2 aI_R3 aI_R4 aI_R5 aI_R6 aI_R7 |
| EL036 | Bern | 2026-09-30 22:17 | 6.4 | ok | none | 108 | 72 | 10 | · | 12 | WM reference, 4 contacts (skipped as data) | BIDS TSV | 4 | · | · | 45 | 0 | · | pHG_R1 pHG_R2 pHG_R3 pHG_R4 pHG_R8 pHG_R9 pHG_R10 pHG_R11 pHG_R12 A_R9 A_R10 A_R11 |
| EL037 | Bern | 2026-09-30 21:40 | 12.4 | ok | none | 156 | 123 | 4 | · | 47 | WM reference, 11 contacts (skipped as data) | BIDS TSV | 11 | CINGL12 CINGL13 PHR7 PLL15 PLL16 | · | 83 | 0 | · | aH_R1 A_R10 A_R12 aI_L18 pI_L1 pI_L2 pI_L3 pI_L4 pI_L5 pI_L6 pI_L7 pI_L8 pI_L9 pI_L10 pI_L11 pI_L12 pI_L13 pI_L14 pI_L15 pI_L16 pI_R1 pI_R2 pI_R3 pI_R4 pI_R5 pI_R6 pI_R7 pI_R8 pI_R9 pI_R10 pI_R11 pI_R12 pI_R13 pI_R14 pI_R15 pI_R16 pH_R12 aI_L2 aI_L3 aI_L4 aI_L5 A_L4 pI_L14 CinG_L2 |
| EL038 | Bern | 2026-09-30 21:42 | 8.6 | ok | none | 148 | 91 | 11 | · | 10 | WM reference, 9 contacts (skipped as data) | BIDS TSV | 9 | CINGR2 STOR1 | · | 61 | 0 | · | pH_R7 aH_L3 A_L7 pH_R1 pH_R2 LinG_R5 LinG_R6 A_L1 |
| EL040 | Bern | 2026-09-30 20:49 | 18.6 | ok | 100-1900 s | 171 | 139 | 3 | · | 11 | WM reference, 9 contacts (skipped as data) | BIDS TSV | 9 | · | · | 120 | 0 | · | FP-R10 FP-R11 FP-R12 FP-R13 FP-R14 FP-R15 PlaT_L1 PlaT_L2 PlaT_L3 aH_R13 pPVH_L2 |
| EL042 | Bern | 2026-09-30 21:18 | 13.4 | ok | none | 153 | 118 | 2 | · | 1 | WM reference, 12 contacts (skipped as data) | BIDS TSV | 12 | · | · | 102 | 0 | · | EntG_R4 |
| EL043 | Bern | 2026-09-30 21:04 | 14.5 | ok | 1810-4650 s | 140 | 107 | 11 | · | 3 | WM reference, 28 contacts (skipped as data) | BIDS TSV | 28 | · | · | 64 | 0 | · | sSMG8 sSMG9 sSMG10 |
| EL045 | Bern | 2026-09-30 21:52 | 10.8 | ok | 176-1468 s | 136 | 102 | 6 | · | 23 | WM reference, 4 contacts (skipped as data) | BIDS TSV | 4 | PLANTL4 | · | 70 | 0 | · | PlaT_L2 PlaT_L3 PlaT_L4 A_R8 A_L2 A_L3 A_L4 STG_L1 STG_L2 TTG_L4 TTG_L7 TTG_L8 A_L1 A_L5 A_L6 EntG_L5 EntG_L6 EntG_L7 EntG_L8 EntG_L9 EntG_L10 EntG_L11 |
| EL046 | Bern | 2026-09-30 21:27 | 14.2 | ok | 21120-23320 s | 152 | 92 | 2 | · | 7 | WM reference, 9 contacts (skipped as data) | BIDS TSV | 9 | · | · | 73 | 0 | · | A_L1 A_L2 aH_R12 pH_L1 pI_L1 pI_L2 pI_L4 |
| EL048 | Bern | 2026-10-02 20:53 | 11.5 | ok | 17700-19180 s | 111 | 78 | 7 | · | 11 | WM reference, 10 contacts (skipped as data) | BIDS TSV | 10 | AHL1 | · | 59 | 0 | · | A_R9 EKG EKG- EntG_R12 PHG_R15 aH_L8 aH_L9 pH_R13 pH_R14 pH_R15 |
| EL051 | Bern | 2026-09-30 22:08 | 8.9 | ok | none | 155 | 122 | 18 | · | 41 | WM reference, 3 contacts (skipped as data) | BIDS TSV | 3 | PHR8 VIMR12 | POp_R1 | 70 | 0 | · | EKG+ EKG- VIM_1 VIM_10 VIM_11 VIM_12 VIM_13 VIM_14 VIM_15 VIM_16 VIM_17 VIM_18 VIM_2 VIM_3 VIM_4 VIM_5 VIM_6 VIM_7 VIM_8 VIM_9 aH_R13 aSMG_4 aSMG_5 aSMG_6 aSMG_7 aSMG_8 pH_R10 pH_R11 pH_R12 pH_R13 pH_R7 pH_R9 pSPL_3 pSTG_3 pSTG_4 pSTG_5 pSTG_6 pSTG_7 pSTG_8 pSTG_9 |
| EL052 | Bern | 2026-09-30 21:57 | 11.2 | ok | 0-1640 s | 163 | 128 | 14 | · | 32 | WM reference, 5 contacts (skipped as data) | BIDS TSV | 5 | PULR16 | · | 84 | 0 | · | ANT_R14 ANT_R15 A_L10 A_L11 A_L12 A_L13 A_L9 A_R10 A_R11 A_R12 A_R13 A_R9 Chin- EKG- EMG- EntG_R11 PrCG_R6 PrCG_R7 Pul_R11 aH_L10 aH_L11 aH_L12 aH_L13 aH_L7 aH_L8 aH_L9 aH_R1 aH_R12 aH_R13 pH_L12 pH_L13 |
| EL056 | Bern | 2026-11-19 16:45 | 22.1 | ok | none | 154 | 116 | 0 | · | 13 | WM reference, 0 contacts (skipped as data) | Lookup workbook | 0 | · | · | 105 | 0 | · | ANT_L10 EKG- EMG- FP_R6 FP_R9 aH_L3 aH_L6 aH_L7 pCiG_L13 pCiG_L14 pOF_L11 pOF_L12 pOF_L13 |
| PAT_3455 | HUG | 2026-11-25 19:49 | 14.9 | ok | 250-1836 s | 121 | 117 | 0 | · | 57 | WM reference, 9 contacts (skipped as data) | BIDS TSV | 9 | CPD10 CPD11 CPD12 CPD2 CPD9 OPD5 OTD8 PHD5 PHD6 TSP4 TSP5 TSP6 | · | 50 | 0 | · | HAD9 HAD10 HPD1 IMD1 IPD1 HAD1 AD1 OPD1 PHD1 CPD1 IMD10 AD2 AD3 AD4 AD5 AD6 PHD2 PHD3 PHD4 PHD7 PHD8 AD7 AD8 HAD2 HAD3 HAD4 HAD5 HAD6 HAD7 HAD8 HPD3 HPD8 HPD9 HPD10 PHD9 PHD10 TOD2 TOD4 TOD12 TSP1 TSP2 TSP7 TSP8 OTD4 OTD5 |
| PAT_2868 | HUG | 2026-09-30 22:13 | 7.9 | ok | 140-1500 s | 74 | 64 | 0 | · | 1 | WM reference, 23 contacts (skipped as data) | BIDS TSV | 23 | · | · | 39 | 0 | · | IDM3 |
| PAT_3066 | HUG | 2026-09-30 20:24 | 25.2 | ok | 260-1900 s | 212 | 200 | 2 | · | 0 | WM reference, 46 contacts (skipped as data) | BIDS TSV | 46 | · | · | 152 | 0 | · | · |
| PAT_3390 | HUG | 2026-09-30 21:42 | 15.1 | ok | 170-1222 s | 130 | 119 | 0 | · | 1 | WM reference, 22 contacts (skipped as data) | BIDS TSV | 22 | · | · | 95 | 0 | · | PHG12 |
| PAT_3415 | HUG | 2026-09-30 20:59 | 5.0 | ok | 30-1500 s | 171 | 149 | 96 | · | 18 | WM reference, 6 contacts (skipped as data) | BIDS TSV | 6 | HLG17 HLG18 | IMG8 IPG15 | 29 | 0 | · | HLG1 HLG2 HLG3 HLG4 HLG5 HLG6 HLG7 HLG8 HLG9 HLG10 HLG11 HLG12 HLG13 HLG14 HLG15 HLG16 |
| PAT_3965 | HUG | 2026-11-25 19:29 | 35.1 | ok | 40-1311 s | 233 | 222 | 4 | · | 35 | WM reference, 39 contacts (skipped as data) | BIDS TSV | 39 | AD9 CMD12 CMD3 HAD7 HAG7 | · | 145 | 0 | · | cmd11 y1 y2 y3 y4 had2 had1 had3 had4 ad1 ad2 ad3 ad4 ad5 cmd1 cmd2 cmd4 ad6 ad7 ad8 ad10 had5 had6 had8 had9 had10 cad10 cad11 cad12 imd12 |
| PAT_3975 | HUG | 2026-11-25 20:52 | 21.4 | ok | 200-1550 s | 226 | 212 | 8 | · | 101 | WM reference, 19 contacts (MANUAL list) | BIDS TSV | 19 | CPD2 CPD3 CPG3 HAG6 | · | 84 | 0 | · | TPG1 CPD1 CPD4 PHD1 PHD2 PHD3 PHD4 PHD5 PHD6 HAG1 HAG2 HAG3 HAD1 HAD2 HAD3 HAD4 FOD1 TPG2 TPG3 TPG4 TPG5 TPD1 TPD2 TPD3 TPD4 TPD5 AD1 AD2 AD3 AD4 AD5 AD6 AD7 AD8 AD9 AD10 AG1 AG2 AG3 AG4 AG5 HAD5 HAD6 HAD7 HAD8 PHG1 PHG2 AG6 IAG1 IAG2 IAG3 IAG4 IMD16 IMD17 IMD18 AG7 AG8 AG9 AG10 AG11 AG12 FOG1 FOD2 CPG1 CPG2 HAD9 HAD10 HAD11 HAD12 HAG4 HAG5 HAG7 HAG8 HAG9 HAG10 HAG11 HAG12 PHD7 PHD8 PHD9 PHD10 PHD11 PHD12 PHG3 PHG4 PHG5 PHG6 PHG7 PHG8 PHG9 PHG10 PHG11 PHG12 IAG5 IAD3 IAD4 IAD5 |
| PAT_3780 | HUG | 2026-10-07 22:12 | 19.3 | ok | none | 152 | 136 | 5 | · | 5 | WM reference, 15 contacts (skipped as data) | BIDS TSV | 15 | · | · | 112 | 0 | · | FAP9 HAG1 HAG2 TPG1 TPG2 |
| PAT_6953 | HUG | 2026-11-25 20:28 | 24.2 | ok | 189-1182 s | 193 | 182 | 5 | · | 44 | WM reference, 27 contacts (skipped as data) | BIDS TSV | 27 | AD6 PHD4 PHD7 | · | 107 | 0 | · | AD1 AD2 AD3 AD4 AD5 AD7 AD8 AD9 AD10 AD11 AD12 HAD1 HAD2 HAD3 HAD4 HAD5 HAD6 HAD7 HAD8 HAD9 HAD10 TMD1 TMD2 TMD3 TMD4 TMD5 TMD6 TMD7 TMD8 TMD9 TMD10 PHD1 PHD2 PHD3 PHD5 PHD6 PHD8 PHD9 PHD10 PHD11 PHD12 |
| PAT_1327 | HUG | 2026-11-25 20:37 | 34.9 | ok | none | 236 | 224 | 10 | · | 28 | WM reference, 43 contacts (skipped as data) | BIDS TSV | 43 | HAG5 | · | 143 | 0 | · | CAG5 CPG1 IAG10 PHG2 PHG3 FOD7 HAG2 AG8 HAG1 HAG3 HAG4 HAG6 HAG7 HAG8 HAG9 HAG10 HAG11 HAG12 AG4 AG5 AG6 AG7 AG9 AG10 AG1 AG2 AG3 |
| PAT_6717 | HUG | 2026-11-16 20:14 | 21.6 | ok | · | 145 | 134 | 0 | · | 2 | WM reference, 0 contacts (skipped as data) | · | 0 | · | · | 132 | 0 | · | TSP6 HPD1 |

## 2. Trials and cubes per condition

| patient | aud in | aud IQR kept | aud used | aud cubes | pic in | pic IQR kept | pic used | pic cubes | rea in | rea IQR kept | rea used | rea cubes | shape | microwire cubes | conditions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PAT_6854 | 53 | 41 | 41 | 136 | 54 | 47 | 47 | 136 | 53 | 28 | 28 | 136 | 103x300 | 0 | audio/picture/reading |
| PAT_6704 | 53 | 46 | 46 | 126 | 54 | 51 | 51 | 126 | 53 | 46 | 46 | 126 | 103x300 | 0 | audio/picture/reading |
| PAT_5515 | 53 | 49 | 49 | 143 | 54 | 47 | 47 | 143 | 53 | 48 | 48 | 143 | 103x300 | 0 | audio/picture/reading |
| PAT_5533 | 53 | 46 | 46 | 162 | 54 | 44 | 44 | 162 | 53 | 46 | 46 | 162 | 103x300 | 0 | audio/picture/reading |
| PAT_6619 | 53 | 36 | 36 | 132 | 54 | 42 | 42 | 132 | 53 | 46 | 46 | 132 | 103x300 | 0 | audio/picture/reading |
| EL030 | 53 | 39 | 39 | 82 | 54 | 44 | 44 | 82 | 44 | 31 | 31 | 82 | 103x300 | 0 | audio/picture/reading |
| EL031 | 23 | 8 | 8 | 43 | 51 | 47 | 47 | 43 | 53 | 27 | 27 | 43 | 103x300 | 0 | audio/picture/reading |
| EL033 | 53 | 48 | 48 | 63 | 53 | 45 | 45 | 63 | 53 | 42 | 42 | 63 | 103x300 | 0 | audio/picture/reading |
| EL034 | 53 | 44 | 44 | 52 | 53 | 45 | 45 | 52 | 53 | 41 | 41 | 52 | 103x300 | 0 | audio/picture/reading |
| EL035 | 53 | 45 | 45 | 87 | 54 | 50 | 50 | 87 | 53 | 44 | 44 | 87 | 103x300 | 0 | audio/picture/reading |
| EL036 | 53 | 45 | 45 | 45 | 54 | 45 | 45 | 45 | 53 | 35 | 35 | 45 | 103x300 | 0 | audio/picture/reading |
| EL037 | 53 | 33 | 33 | 83 | 54 | 39 | 39 | 83 | 53 | 39 | 39 | 83 | 103x300 | 0 | audio/picture/reading |
| EL038 | 53 | 28 | 28 | 61 | 51 | 51 | 51 | 61 | 53 | 42 | 42 | 61 | 103x300 | 0 | audio/picture/reading |
| EL040 | 53 | 48 | 48 | 120 | 54 | 47 | 47 | 120 | 53 | 39 | 39 | 120 | 103x300 | 0 | audio/picture/reading |
| EL042 | 53 | 46 | 46 | 102 | 54 | 44 | 44 | 102 | 53 | 42 | 42 | 102 | 103x300 | 0 | audio/picture/reading |
| EL043 | 53 | 25 | 22 | 64 | 54 | 25 | 25 | 64 | 53 | 20 | 20 | 64 | 103x300 | 0 | audio/picture/reading |
| EL045 | 53 | 44 | 44 | 70 | 54 | 46 | 46 | 70 | 53 | 45 | 45 | 70 | 103x300 | 0 | audio/picture/reading |
| EL046 | 53 | 36 | 36 | 73 | 54 | 43 | 43 | 73 | 53 | 23 | 23 | 73 | 103x300 | 0 | audio/picture/reading |
| EL048 | 53 | 39 | 39 | 59 | 54 | 42 | 42 | 59 | 53 | 34 | 34 | 59 | 103x300 | 0 | audio/picture/reading |
| EL051 | 53 | 47 | 47 | 70 | 54 | 47 | 47 | 70 | 53 | 41 | 41 | 70 | 103x300 | 0 | audio/picture/reading |
| EL052 | 53 | 42 | 42 | 84 | 54 | 47 | 47 | 84 | 53 | 42 | 42 | 84 | 103x300 | 0 | audio/picture/reading |
| EL056 | 53 | 37 | 37 | 105 | 54 | 37 | 37 | 105 | 53 | 32 | 32 | 105 | 103x300 | 0 | audio/picture/reading |
| PAT_3455 | 48 | 33 | 33 | 50 | 53 | 40 | 40 | 50 | 51 | 25 | 25 | 50 | 103x300 | 0 | audio/picture/reading |
| PAT_2868 | 53 | 40 | 40 | 39 | 54 | 46 | 46 | 39 | 53 | 51 | 51 | 39 | 103x300 | 0 | audio/picture/reading |
| PAT_3066 | 50 | 32 | 32 | 152 | 54 | 50 | 50 | 152 | 50 | 44 | 44 | 152 | 103x300 | 0 | audio/picture/reading |
| PAT_3390 | 53 | 46 | 46 | 95 | 54 | 49 | 49 | 95 | 53 | 43 | 43 | 95 | 103x300 | 0 | audio/picture/reading |
| PAT_3415 | 53 | 45 | 45 | 29 | 54 | 49 | 49 | 29 | 53 | 45 | 45 | 29 | 103x300 | 0 | audio/picture/reading |
| PAT_3965 | 50 | 45 | 45 | 145 | 51 | 48 | 48 | 145 | 51 | 43 | 43 | 145 | 103x300 | 0 | audio/picture/reading |
| PAT_3975 | 50 | 33 | 33 | 84 | 50 | 37 | 37 | 84 | 50 | 26 | 26 | 84 | 103x300 | 0 | audio/picture/reading |
| PAT_3780 | 50 | 39 | 39 | 112 | 51 | 46 | 46 | 112 | 49 | 42 | 42 | 112 | 103x300 | 0 | audio/picture/reading |
| PAT_6953 | 53 | 39 | 39 | 107 | 51 | 42 | 42 | 107 | 53 | 38 | 38 | 107 | 103x300 | 0 | audio/picture/reading |
| PAT_1327 | 52 | 34 | 34 | 143 | 54 | 51 | 51 | 143 | 53 | 43 | 43 | 143 | 103x300 | 0 | audio/picture/reading |
| PAT_6717 | 50 | 33 | 33 | 132 | 51 | 34 | 34 | 132 | 23 | 22 | 22 | 132 | 103x300 | 0 | audio/picture/reading |

## 3. Notch and QC

| patient | method | scope | Q max | aud notched | aud comb left | aud off-comb | pic notched | pic comb left | pic off-comb | rea notched | rea comb left | rea off-comb | unexplained | QC ERSP png (aud) | QC HG png (aud) | halves (aud) | CLEAN png (aud) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PAT_6854 | interp | per shaft | · | 45/96 over 12 shafts | 0 | 15 | 32/96 over 12 shafts | 0 | 13 | 54/96 over 12 shafts | 0 | 12 | 40 | 136 | 272 | 272 | 136 |
| PAT_6704 | interp | per shaft | · | 107/120 over 15 shafts | 0 | 12 | 109/120 over 15 shafts | 0 | 7 | 110/120 over 15 shafts | 0 | 9 | 28 | 126 | 252 | 252 | 126 |
| PAT_5515 | interp | per shaft | · | 105/112 over 14 shafts | 0 | 5 | 105/112 over 14 shafts | 0 | 4 | 108/112 over 14 shafts | 0 | 3 | 12 | 143 | 143 | 286 | 143 |
| PAT_5533 | interp | per shaft | · | 113/128 over 16 shafts | 0 | 15 | 111/128 over 16 shafts | 0 | 16 | 111/128 over 16 shafts | 0 | 15 | 46 | 162 | 324 | 324 | 162 |
| PAT_6619 | interp | per shaft | · | 81/104 over 13 shafts | 0 | 10 | 70/104 over 13 shafts | 0 | 7 | 78/104 over 13 shafts | 0 | 7 | 24 | 132 | 264 | 264 | 132 |
| EL030 | interp | per shaft | · | 64/64 over 8 shafts | 0 | 7 | 64/64 over 8 shafts | 0 | 6 | 64/64 over 8 shafts | 0 | 7 | 20 | 82 | 82 | 164 | 82 |
| EL031 | interp | per shaft | · | 39/40 over 5 shafts | 0 | 5 | 39/40 over 5 shafts | 0 | 4 | 40/40 over 5 shafts | 0 | 2 | 11 | 43 | 43 | 86 | 43 |
| EL033 | interp | per shaft | · | 54/56 over 7 shafts | 0 | 5 | 51/56 over 7 shafts | 0 | 5 | 54/56 over 7 shafts | 0 | 4 | 14 | 63 | 63 | 126 | 63 |
| EL034 | interp | per shaft | · | 57/64 over 8 shafts | 0 | 1 | 57/64 over 8 shafts | 0 | 7 | 59/64 over 8 shafts | 0 | 3 | 11 | 52 | 52 | 104 | 52 |
| EL035 | interp | per shaft | · | 110/112 over 14 shafts | 1 | 38 | 111/112 over 14 shafts | 0 | 36 | 110/112 over 14 shafts | 0 | 34 | 109 | 87 | 87 | 174 | 87 |
| EL036 | interp | per shaft | 50.0 | 54/56 over 7 shafts | 0 | 8 | 55/56 over 7 shafts | 0 | 7 | 54/56 over 7 shafts | 0 | 8 | 23 | 45 | 45 | 90 | 45 |
| EL037 | interp | per shaft | 50.0 | 88/88 over 11 shafts | 0 | 8 | 88/88 over 11 shafts | 0 | 7 | 88/88 over 11 shafts | 0 | 5 | 20 | 83 | 83 | 166 | 83 |
| EL038 | interp | per shaft | · | 72/72 over 9 shafts | 0 | 8 | 72/72 over 9 shafts | 0 | 8 | 72/72 over 9 shafts | 0 | 9 | 25 | 61 | 61 | 122 | 61 |
| EL040 | interp | per shaft | 50.0 | 128/128 over 16 shafts | 0 | 9 | 128/128 over 16 shafts | 0 | 14 | 128/128 over 16 shafts | 0 | 13 | 36 | 120 | 120 | 240 | 120 |
| EL042 | interp | per shaft | · | 79/80 over 10 shafts | 0 | 10 | 79/80 over 10 shafts | 0 | 9 | 80/80 over 10 shafts | 0 | 11 | 30 | 102 | 102 | 204 | 102 |
| EL043 | interp | per shaft | · | 80/80 over 10 shafts | 0 | 5 | 80/80 over 10 shafts | 0 | 4 | 80/80 over 10 shafts | 0 | 5 | 14 | 64 | 64 | 128 | 64 |
| EL045 | interp | per shaft | 50.0 | 83/108 over 9 shafts | 0 | 3 | 86/108 over 9 shafts | 0 | 0 | 83/108 over 9 shafts | 0 | 6 | 9 | 70 | 70 | 140 | 70 |
| EL046 | interp | per shaft | · | 87/88 over 11 shafts | 0 | 12 | 86/88 over 11 shafts | 0 | 12 | 87/88 over 11 shafts | 0 | 11 | 35 | 73 | 73 | 146 | 73 |
| EL048 | interp | per shaft | 50.0 | 51/161 over 7 shafts | 0 | 3 | 49/161 over 7 shafts | 0 | 4 | 53/161 over 7 shafts | 0 | 4 | 11 | 59 | 59 | 118 | 59 |
| EL051 | interp | per shaft | · | 71/80 over 10 shafts | 0 | 27 | 76/80 over 10 shafts | 0 | 33 | 77/80 over 10 shafts | 0 | 29 | 89 | 70 | 70 | 140 | 70 |
| EL052 | interp | per shaft | · | 92/112 over 14 shafts | 0 | 10 | 90/112 over 14 shafts | 0 | 12 | 93/112 over 14 shafts | 0 | 24 | 46 | 84 | 84 | 168 | 84 |
| EL056 | interp | per shaft | · | 104/104 over 13 shafts | 0 | 6 | 104/104 over 13 shafts | 0 | 4 | 104/104 over 13 shafts | 0 | 6 | 16 | 105 | 210 | 210 | 105 |
| PAT_3455 | interp | per shaft | · | 65/72 over 9 shafts | 0 | 4 | 65/72 over 9 shafts | 0 | 4 | 65/72 over 9 shafts | 1 | 4 | 13 | 50 | 100 | 100 | 50 |
| PAT_2868 | interp | per shaft | · | 30/104 over 13 shafts | 0 | 9 | 23/104 over 13 shafts | 2 | 16 | 26/104 over 13 shafts | 0 | 8 | 35 | 39 | 39 | 78 | 39 |
| PAT_3066 | interp | per shaft | · | 29/136 over 17 shafts | 0 | 16 | 29/136 over 17 shafts | 0 | 17 | 29/136 over 17 shafts | 0 | 13 | 46 | 152 | 152 | 304 | 152 |
| PAT_3390 | interp | per shaft | · | 12/88 over 11 shafts | 0 | 4 | 8/88 over 11 shafts | 0 | 5 | 10/88 over 11 shafts | 0 | 6 | 15 | 95 | 95 | 190 | 95 |
| PAT_3415 | interp | per shaft | · | 10/24 over 3 shafts | 0 | 1 | 8/24 over 3 shafts | 0 | 2 | 8/24 over 3 shafts | 0 | 1 | 4 | 29 | 29 | 58 | 29 |
| PAT_3965 | interp | per shaft | · | 46/128 over 16 shafts | 0 | 6 | 47/128 over 16 shafts | 0 | 4 | 50/128 over 16 shafts | 0 | 3 | 13 | 145 | 290 | 290 | 145 |
| PAT_3975 | interp | per shaft | · | 7/64 over 8 shafts | 0 | 2 | 5/64 over 8 shafts | 0 | 2 | 7/64 over 8 shafts | 0 | 2 | 6 | 84 | 168 | 168 | 84 |
| PAT_3780 | interp | per shaft | · | 13/104 over 13 shafts | 0 | 13 | 16/104 over 13 shafts | 0 | 12 | 16/104 over 13 shafts | 0 | 12 | 37 | 112 | 112 | 224 | 112 |
| PAT_6953 | interp | per shaft | · | 20/96 over 12 shafts | 0 | 5 | 19/96 over 12 shafts | 0 | 5 | 22/96 over 12 shafts | 0 | 7 | 17 | 107 | 214 | 214 | 107 |
| PAT_1327 | interp | per shaft | · | 33/128 over 16 shafts | 0 | 3 | 31/128 over 16 shafts | 0 | 3 | 29/128 over 16 shafts | 0 | 3 | 9 | 143 | 286 | 286 | 143 |
| PAT_6717 | interp | per shaft | · | 18/104 over 13 shafts | 0 | 1 | 13/104 over 13 shafts | 0 | 2 | 16/104 over 13 shafts | 0 | 2 | 5 | 132 | 132 | 264 | 132 |

## 4. Bad lists and WM references

- **PAT_6854** bad (77): IAD1 TBG1 TBG2 HAG1 HAG2 IAD10 IMG1 TBG3 TBG4 IPG16 IMG2 HAG3 HAD1 HAD2 AG1 AG2 AD1 AD2 AD3 AD4 AD5 AD6 AD7 AD8 AD9 HAD3 HAD4 HAD5 HAD6 HAD7 HAD8 HAD9 AG3 AG4 AG5 AG6 AG7 AG8 AG9 HAG4 HAG5 HAG6 HAG7 HAG8 HAG9 HADm1 HADm2 HADm3 HADm4 HADm5 HADm6 HADm7 HADm8 ADm1 ADm2 ADm3 ADm4 ADm5 ADm6 ADm7 ADm8 HAGm1 HAGm2 HAGm3 HAGm4 HAGm5 HAGm6 HAGm7 HAGm8 AGm1 AGm2 AGm3 AGm4 AGm5 AGm6 AGm7 AGm8  
  WM reference (34): CAG2 CAG3 CAG7 CAG9 FLG1 FLG2 FMG10 FMG11 FMG12 FMG13 FMG4 IAD12 IAD2 IAD3 IAD4 IAD5 IAG12 IAG2 IAG3 IMG13 IMG14 IMG15 IMG16 IMG17 IPG14 IPG7 OFG2 OFG3 OFG4 OFG5 OPG1 OPG2 OPG5 TBG9
- **PAT_6704** bad (58): ainp1 IAD1 AD8 HAD7 IPD8 FOD1 FOD5 FOD6 FPD6 HADm1 HADm2 HADm3 HADm4 HADm5 HADm6 HADm7 HADm8 HADm9 HADm10 HADm11 HADm12 PHDm1 PHDm2 PHDm3 PHDm4 PHDm5 PHDm6 PHDm7 PHDm8 PHDm9 PHDm10 PHDm11 PHDm12 TPDm1 TPDm2 TPDm3 TPDm4 TPDm5 TPDm6 TPDm7 TPDm8 TPDm9 TPDm10 TPDm11 TPDm12 FODm1 FODm2 FODm3 FODm4 FODm5 FODm6 FODm7 FODm8 FODm9 FODm10 FODm11 FODm12 AD12  
  WM reference (18): FOD2 FOD3 FOD4 IAD10 IAD12 IAD2 IAD6 IAD8 IMD2 PHD6 POD2 POD4 POD5 POD7 PSD1 PSD4 TOD2 TSD3
- **PAT_5515** bad (2): FOD6 FOD8  
  WM reference (20): AD7 CAD3 CAD9 CAG4 CAG5 CAG6 CAG7 CMD5 HAD5 HAD6 IAD10 IAD2 IAD9 IMD10 IMD9 IPD1 IPD10 IPD12 IPD3 IPD4
- **PAT_5533** bad (2): HAG5 HAG6  
  WM reference (27): CAD1 CAD11 CAD12 CAD8 CAD9 FOD2 FOD4 FOD5 HAD5 IAD1 IAD10 IAD15 IAD7 IMD10 IMD14 IMD16 IMD2 IPD12 IPD8 OFD4 PCD5 SMD1 SMD2 SMD4 SMD5 TOD2 TOD9
- **PAT_6619** bad (2): CAD15 HAD9  
  WM reference (17): CAD2 CAD9 FOD14 FOD2 FPD3 FPD5 IAD1 IAD10 IAD11 IAD7 IAD8 IAD9 IMD10 IMD5 IPD8 OFA1 PHD7
- **EL030** bad (2): EntG_R18 aH_L11  
  WM reference (5): AHR8 AHR9 AR7 PHGR5 PHR5
- **EL031** bad (5): SPL10 SPL11 SPL12 SPL9 latSFG8  
  WM reference (0): ·
- **EL033** bad (13): aH_L1 aH_L2 aH_L3 aH_L4 aH_L5 aH_L6 aH_L7 aH_L8 aH_L9 aH_L10 aH_L11 aH_L12 PHG_R4  
  WM reference (9): AHR4 AL10 AL7 AR6 ENTGR4 PHGR7 PHR6 PHR8 STGR2
- **EL034** bad (6): MFG-10 MFG-11 MFG-12 OFG-L15 aH-L12 aH-L7  
  WM reference (23): ASFGL1 ASFGL3 CINGL4 CINGL5 CINGL8 CINGR1 CINGR10 CINGR11 CINGR6 CINGR8 CINGR9 MFG2 MFG3 OFGL11 OFGL12 OFGL5 OFGL6 OFGL7 OFGL8 PSFGL3 PSFGL4 PSFGL5 PSFGL6
- **EL035** bad (24): EntG_R7 EntG_R8 EntG_R9 EntG_R10 EntG_R11 Fopc_R1 Fopc_R2 Fopc_R3 Fopc_R4 Fopc_R5 pHG_R10 pHG_R11 pHG_R12 CinG_R1 CinG_R3 CinG_R5 CinG_R7 aI_R1 aI_R2 aI_R3 aI_R4 aI_R5 aI_R6 aI_R7  
  WM reference (10): AHL8 AL6 CINGR2 CINGR4 CINGR6 CINGR8 ENTGR3 OFR13 OFR16 PHGR2
- **EL036** bad (12): pHG_R1 pHG_R2 pHG_R3 pHG_R4 pHG_R8 pHG_R9 pHG_R10 pHG_R11 pHG_R12 A_R9 A_R10 A_R11  
  WM reference (4): PFCR5 PFCR6 PHGR6 PHGR7
- **EL037** bad (47): pH_R7 aH_R1 A_R10 A_R12 CinG_L12 CinG_L13 aI_L18 pI_L1 pI_L2 pI_L3 pI_L4 pI_L5 pI_L6 pI_L7 pI_L8 pI_L9 pI_L10 pI_L11 pI_L12 pI_L13 pI_L14 pI_L15 pI_L16 pI_R1 pI_R2 pI_R3 pI_R4 pI_R5 pI_R6 pI_R7 pI_R8 pI_R9 pI_R10 pI_R11 pI_R12 pI_R13 pI_R14 pI_R15 pI_R16 pH_R12 aI_L2 aI_L3 aI_L4 aI_L5 A_L4 pI_L14 CinG_L2  
  WM reference (11): AHL8 AHR8 ALL11 AR9 CINGL1 ENTGL6 OFL13 OFL4 OFL5 PHL12 PHR1
- **EL038** bad (10): pH_R7 aH_L3 STO_R1 A_L7 CinG_R2 pH_R1 pH_R2 LinG_R5 LinG_R6 A_L1  
  WM reference (9): ALR10 LINGR2 LINGR9 OFR4 OFR5 PHL5 PHL6 PHL7 PHL8
- **EL040** bad (11): FP-R10 FP-R11 FP-R12 FP-R13 FP-R14 FP-R15 PlaT_L1 PlaT_L2 PlaT_L3 aH_R13 pPVH_L2  
  WM reference (9): AHL10 AR6 CINGL1 CINGR1 CINGR13 IPVHR8 OFR15 STGR2 STGR9
- **EL042** bad (1): EntG_R4  
  WM reference (12): AHL5 ALR10 ALR14 ALR9 OFR6 PHR1 PHR2 PHR6 STGR1 STGR3 STGR7 STGR8
- **EL043** bad (3): sSMG8 sSMG9 sSMG10  
  WM reference (28): A5 A6 HIP4 HIP5 HIP6 ISMG4 ISMG6 ISMG7 ITG5 ITG6 LING1 LING2 LING3 LING4 PL1 PL15 PL18 PL2 PL4 PL6 PL7 SSMG13 SSMG2 SSMG3 SSMG5 SSMG6 STG1 STG5
- **EL045** bad (23): PlaT_L2 PlaT_L3 PlaT_L4 PlanTL4 A_R8 A_L2 A_L3 A_L4 STG_L1 STG_L2 TTG_L4 TTG_L7 TTG_L8 A_L1 A_L5 A_L6 EntG_L5 EntG_L6 EntG_L7 EntG_L8 EntG_L9 EntG_L10 EntG_L11  
  WM reference (4): AHL10 AHR8 AL7 PHL7
- **EL046** bad (7): A_L1 A_L2 aH_R12 pH_L1 pI_L1 pI_L2 pI_L4  
  WM reference (9): AHR8 ALL9 FOPL2 FPL11 FPL8 PHL11 PHL7 PLL17 PLL18
- **EL048** bad (11): A_R9 EKG EKG- EntG_R12 PHG_R15 aH_L1 aH_L8 aH_L9 pH_R13 pH_R14 pH_R15  
  WM reference (10): AHR5 AHR6 AL7 ENTGR7 PHGR1 PHGR10 PHGR6 PHGR7 PHR6 PHR8
- **EL051** bad (41): EKG+ EKG- VIM_1 VIM_10 VIM_11 VIM_12 VIM_13 VIM_14 VIM_15 VIM_16 VIM_17 VIM_18 VIM_2 VIM_3 VIM_4 VIM_5 VIM_6 VIM_7 VIM_8 VIM_9 aH_R13 aSMG_4 aSMG_5 aSMG_6 aSMG_7 aSMG_8 pH_R10 pH_R11 pH_R12 pH_R13 pH_R7 pH_R8 pH_R9 pSPL_3 pSTG_3 pSTG_4 pSTG_5 pSTG_6 pSTG_7 pSTG_8 pSTG_9  
  WM reference (3): AHR11 AR6 AR9
- **EL052** bad (32): ANT_R14 ANT_R15 A_L10 A_L11 A_L12 A_L13 A_L9 A_R10 A_R11 A_R12 A_R13 A_R9 Chin- EKG- EMG- EntG_R11 PrCG_R6 PrCG_R7 Pul_R11 Pul_R16 aH_L10 aH_L11 aH_L12 aH_L13 aH_L7 aH_L8 aH_L9 aH_R1 aH_R12 aH_R13 pH_L12 pH_L13  
  WM reference (5): ALR17 ALR18 MLR15 MLR6 MLR7
- **EL056** bad (13): ANT_L10 EKG- EMG- FP_R6 FP_R9 aH_L3 aH_L6 aH_L7 pCiG_L13 pCiG_L14 pOF_L11 pOF_L12 pOF_L13  
  WM reference (0): ·
- **PAT_3455** bad (57): HAD9 HAD10 OTD8 HPD1 IMD1 IPD1 HAD1 AD1 OPD1 PHD1 CPD2 CPD9 CPD10 CPD11 CPD12 OPD5 TSP4 TSP5 TSP6 CPD1 IMD10 AD2 AD3 AD4 AD5 AD6 PHD2 PHD3 PHD4 PHD5 PHD6 PHD7 PHD8 AD7 AD8 HAD2 HAD3 HAD4 HAD5 HAD6 HAD7 HAD8 HPD3 HPD8 HPD9 HPD10 PHD9 PHD10 TOD2 TOD4 TOD12 TSP1 TSP2 TSP7 TSP8 OTD4 OTD5  
  WM reference (9): HPD5 HPD7 IMD11 IMD3 IMD4 IMD5 IPD14 IPD8 TOD6
- **PAT_2868** bad (1): IDM3  
  WM reference (23): FOP1 FOP2 IDM1 IDM4 POI3 POI4 POM1 POM5 POS5 POS6 PPI2 PPS1 PPS2 PPS3 PRI1 PRI2 PRI3 PRI4 PRI5 PRS5 SMA1 SMA2 SMA3
- **PAT_3066** bad (0): ·  
  WM reference (46): AD6 CAD2 CAD3 CAD8 CAG10 CAG2 CAG7 CAG8 CAG9 FOD12 FOD9 FOG4 FOG5 FOG6 FOG9 HAD8 HAD9 HAG6 HPG10 HPG5 HPG7 HPG8 IAG11 IAG16 IAG2 IAG3 IAG8 IMG3 IMG4 IMG6 IMG7 IMG8 IMG9 PPD2 PPD3 PPD4 PPD5 PPD6 PPD7 PPG1 PPG2 PPG5 PPG6 STG2 TIG1 TIG3
- **PAT_3390** bad (1): PHG12  
  WM reference (22): AG6 CAG10 CAG8 CAG9 CPG1 CPG2 CPG3 FOG10 FOG11 FOG12 FOG2 FOG4 FOG5 FOG9 HPG7 IAG1 IAG2 IAG3 IAG4 PHG5 TOL3 TOL4
- **PAT_3415** bad (18): HLG1 HLG2 HLG3 HLG4 HLG5 HLG6 HLG7 HLG8 HLG9 HLG10 HLG11 HLG12 HLG13 HLG14 HLG15 HLG16 HLG17 HLG18  
  WM reference (6): IMG15 IMG16 IMG17 IPG10 IPG12 IPG13
- **PAT_3965** bad (35): cmd11 y1 y2 y3 y4 cmd12 had2 had1 had3 had4 ad1 ad2 ad3 ad4 ad5 cmd1 cmd2 cmd3 cmd4 ad6 ad7 ad8 ad9 ad10 had5 had6 had7 had8 had9 had10 hag7 cad10 cad11 cad12 imd12  
  WM reference (39): CAD7 CAG2 CAG3 CAG5 CAG8 CMD9 CMG4 CMG7 CMG8 CMG9 CPD14 CPD15 CPD5 CPG10 CPG12 CPG3 CPG9 HPD5 HPG12 IAD1 IAD15 IAD16 IAD5 IAD6 IAD7 IAD8 IAG13 IAG16 IAG7 IMD11 IMD4 IMG16 IMG18 IMG3 IMG8 IMG9 POD1 POG1 POG3
- **PAT_3975** bad (101): TPG1 CPD1 CPD2 CPD3 CPD4 PHD1 PHD2 PHD3 PHD4 PHD5 PHD6 HAG1 HAG2 HAG3 HAD1 HAD2 HAD3 HAD4 FOD1 TPG2 TPG3 TPG4 TPG5 TPD1 TPD2 TPD3 TPD4 TPD5 AD1 AD2 AD3 AD4 AD5 AD6 AD7 AD8 AD9 AD10 AG1 AG2 AG3 AG4 AG5 HAD5 HAD6 HAD7 HAD8 PHG1 PHG2 AG6 IAG1 IAG2 IAG3 IAG4 IMD16 IMD17 IMD18 AG7 AG8 AG9 AG10 AG11 AG12 FOG1 FOD2 CPG1 CPG2 CPG3 HAD9 HAD10 HAD11 HAD12 HAG4 HAG5 HAG6 HAG7 HAG8 HAG9 HAG10 HAG11 HAG12 PHD7 PHD8 PHD9 PHD10 PHD11 PHD12 PHG3 PHG4 PHG5 PHG6 PHG7 PHG8 PHG9 PHG10 PHG11 PHG12 IAG5 IAD3 IAD4 IAD5  
  WM reference (19): CPD6 CPD7 CPG4 CPG5 CPG6 CPG7 FOD10 FOD11 FOD9 FOG3 FOG7 IAD10 IAD9 IAG8 IMD10 IMD11 IMD8 IMD9 IMG7
- **PAT_3780** bad (5): FAP9 HAG1 HAG2 TPG1 TPG2  
  WM reference (15): FLP6 FMA6 FMA7 FMP8 FPS1 HAG4 IMG13 IMG17 IMG18 IMG4 IMG5 IMG6 IMG7 TOG2 TPG7
- **PAT_6953** bad (44): AD1 AD2 AD3 AD4 AD5 AD6 AD7 AD8 AD9 AD10 AD11 AD12 HAD1 HAD2 HAD3 HAD4 HAD5 HAD6 HAD7 HAD8 HAD9 HAD10 TMD1 TMD2 TMD3 TMD4 TMD5 TMD6 TMD7 TMD8 TMD9 TMD10 PHD1 PHD2 PHD3 PHD4 PHD5 PHD6 PHD7 PHD8 PHD9 PHD10 PHD11 PHD12  
  WM reference (27): FOD6 FOD9 GHD3 GHD6 HPD5 HPD6 IAD8 IMD10 IMD13 IMD14 IMD5 IPD10 IPD11 IPD14 IPD15 IPD16 IPD9 OID4 OSD1 OSD2 OSD3 OSD6 TPD1 TPD2 TPD3 TPD9 TPG5
- **PAT_1327** bad (28): CAG5 CPG1 IAG10 PHG2 PHG3 FOD7 HAG2 AG8 HAG1 HAG3 HAG4 HAG5 HAG6 HAG7 HAG8 HAG9 HAG10 HAG11 HAG12 AG4 AG5 AG6 AG7 AG9 AG10 AG1 AG2 AG3  
  WM reference (43): CAD1 CAD5 CAG1 CAG10 CAG7 CPD1 CPD13 CPD14 CPG12 CPG14 CPG15 CPG2 FOG10 FOG13 FOG4 FOG5 FOG8 FOG9 IAD14 IAD15 IAD3 IAD4 IAD8 IAG1 IAG14 IAG2 IAG3 IAG4 IAG6 IMG1 IMG10 IMG11 IMG17 IMG2 IPD1 IPD11 IPD12 IPD13 IPD14 IPD15 IPD7 PHG7 TSG4
- **PAT_6717** bad (2): TSP6 HPD1  
  WM reference (0): ·
