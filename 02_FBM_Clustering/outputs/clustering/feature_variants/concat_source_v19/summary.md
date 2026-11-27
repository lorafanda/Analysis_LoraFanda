# Band-equalised variants of concat_bands15 against the published K 7 partition

*Built 2026-11-27 11:48 on cache concat_source_v19. Reads the newest convex NMF run of each variant; nothing published is touched.*

## The one-patient rule

| K | concat_bands15 | concat_bands15z | concat_bands15s | concat_bands15t | concat_bands15n | concat_bands15nu | concat_bands5s | concat_bands5n | concat_bands5nu | concat_hfas |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 39 % | 34 % | 42 % | 34 % | 35 % | 35 % | 37 % | 38 % | 38 % | 21 % |
| 6 | 39 % | 35 % | 46 % | 35 % | 37 % | 37 % | 46 % | 37 % | 37 % | 23 % |
| 7 | 49 % | 46 % | 46 % | 39 % | 46 % | 46 % | 41 % | 40 % | 40 % | 27 % |
| 8 | 52 % * | 61 % * | 74 % * | 40 % | 65 % * | 65 % * | 58 % * | 48 % | 48 % | 34 % |
| 9 | 83 % * | 69 % * | 99 % * | 39 % | 73 % * | 73 % * | 55 % * | 55 % * | 55 % * | 31 % |
| 10 | 68 % * | 69 % * | 99 % * | 67 % * | 57 % * | 57 % * | 76 % * | 57 % * | 57 % * | 35 % |
| 11 | 80 % * | 74 % * | 99 % * | 45 % | 77 % * | 77 % * | 87 % * | 86 % * | 86 % * | 37 % |
| 12 | 83 % * | 68 % * | 99 % * | 74 % * | 86 % * | 86 % * | 93 % * | 69 % * | 69 % * | 51 % * |
| 13 | 83 % * | 84 % * | 96 % * | 73 % * | 91 % * | 91 % * | 89 % * | 86 % * | 86 % * | 55 % * |
| 14 | 81 % * | 79 % * | 100 % * | 78 % * | 81 % * | 81 % * | 95 % * | 85 % * | 85 % * | 52 % * |
| 15 | 83 % * | 90 % * | 100 % * | 91 % * | 88 % * | 88 % * | 99 % * | 87 % * | 87 % * | 94 % * |
| 16 | 79 % * | 100 % * | 97 % * | 86 % * | 81 % * | 81 % * | 99 % * | 92 % * | 92 % * | 91 % * |
| 17 | 90 % * | 88 % * | 98 % * | 86 % * | 92 % * | 92 % * | 100 % * | 95 % * | 95 % * | 100 % * |
| 18 | 89 % * | 100 % * | 100 % * | 88 % * | 95 % * | 95 % * | 100 % * | 93 % * | 93 % * | 94 % * |
| 19 | 97 % * | 100 % * | 100 % * | 90 % * | 100 % * | 100 % * | 100 % * | 96 % * | 96 % * | 100 % * |
| 20 | 100 % * | 92 % * | 100 % * | 91 % * | 100 % * | 100 % * | 100 % * | 96 % * | 96 % * | 100 % * |
| 21 | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 97 % * |
| 22 | 100 % * | 100 % * | 100 % * | 89 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * |
| 23 | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 97 % * |
| 24 | 100 % * | 100 % * | 100 % * | 93 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * |
| 25 | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * |
| 26 | 100 % * | 100 % * | 100 % * | 95 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * |
| 27 | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * |
| 28 | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * |
| 29 | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * |
| 30 | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * | 100 % * |

Largest share of a cluster held by one patient; * = a cluster over half one patient. Chosen K by the rule: concat_bands15 7, concat_bands15z 7, concat_bands15s 7, concat_bands15t 11, concat_bands15n 7, concat_bands15nu 7, concat_bands5s 7, concat_bands5n 8, concat_bands5nu 8, concat_hfas 11.

## What the distance weighs

| band group | concat_bands15 | concat_bands15z | concat_bands15s | concat_bands15t | concat_bands15n | concat_bands15nu | concat_bands5s | concat_bands5n | concat_bands5nu | concat_hfas |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-13 Hz | 41 % | 20 % | 19 % | 24 % | 18 % | 18 % | 20 % | 19 % | 19 % | 10 % |
| 13-30 Hz | 16 % | 11 % | 13 % | 12 % | 13 % | 13 % | 13 % | 8 % | 8 % | 15 % |
| 30-70 Hz | 6 % | 12 % | 13 % | 11 % | 10 % | 10 % | 13 % | 13 % | 13 % | 6 % |
| 70-170 Hz | 12 % | 18 % | 19 % | 19 % | 21 % | 21 % | 20 % | 24 % | 24 % | 25 % |
| 170-400 Hz | 9 % | 23 % | 32 % | 21 % | 23 % | 23 % | 33 % | 23 % | 23 % | 30 % |

## Agreement between the partitions at K 7 (ARI, all against all)

| | concat_bands15 | concat_bands15z | concat_bands15s | concat_bands15t | concat_bands15n | concat_bands15nu | concat_bands5s | concat_bands5n | concat_bands5nu | concat_hfas |
|---|---|---|---|---|---|---|---|---|---|---|
| concat_bands15 | 1.00 | 0.53 | 0.40 | 0.48 | 0.50 | 0.50 | 0.26 | 0.36 | 0.36 | 0.10 |
| concat_bands15z | 0.53 | 1.00 | 0.59 | 0.67 | 0.78 | 0.78 | 0.42 | 0.61 | 0.61 | 0.16 |
| concat_bands15s | 0.40 | 0.59 | 1.00 | 0.50 | 0.61 | 0.61 | 0.59 | 0.59 | 0.59 | 0.17 |
| concat_bands15t | 0.48 | 0.67 | 0.50 | 1.00 | 0.59 | 0.59 | 0.33 | 0.51 | 0.51 | 0.14 |
| concat_bands15n | 0.50 | 0.78 | 0.61 | 0.59 | 1.00 | 1.00 | 0.44 | 0.66 | 0.66 | 0.15 |
| concat_bands15nu | 0.50 | 0.78 | 0.61 | 0.59 | 1.00 | 1.00 | 0.44 | 0.66 | 0.66 | 0.15 |
| concat_bands5s | 0.26 | 0.42 | 0.59 | 0.33 | 0.44 | 0.44 | 1.00 | 0.50 | 0.50 | 0.22 |
| concat_bands5n | 0.36 | 0.61 | 0.59 | 0.51 | 0.66 | 0.66 | 0.50 | 1.00 | 1.00 | 0.18 |
| concat_bands5nu | 0.36 | 0.61 | 0.59 | 0.51 | 0.66 | 0.66 | 0.50 | 1.00 | 1.00 | 0.18 |
| concat_hfas | 0.10 | 0.16 | 0.17 | 0.14 | 0.15 | 0.15 | 0.22 | 0.18 | 0.18 | 1.00 |

## concat_bands15z · 15 bands, each z-scored across the cohort · run 20261126_155133

### at K 7 (the paper's K) (its own K by the rule)

ARI 0.53, NMI 0.54 against the published labels; 75 % of the electrodes stay with the type their cluster is matched to; median own loading 0.45.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 3 | 256 | c6 response low-freq. decrease | 0.74 | 84 % | 86 % |
| 2 | 137 | c4 low-frequency increase | 0.59 | 68 % | 82 % |
| 1 | 149 | c1 audio-stimulus increase | 0.69 | 96 % | 70 % |
| 4 | 279 | c3 sentence-stimulus increase | 0.63 | 76 % | 78 % |
| 5 | 115 | c0 beta decrease | 0.25 | 44 % | 36 % |
| 6 | 282 | c2 broadband decrease | 0.59 | 67 % | 83 % |
| 0 | 139 | c5 response broadband increase | 0.66 | 99 % | 66 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 6 | c2 broadband decrease | 0.70 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 3 | c6 response low-freq. decrease | 0.44 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 6 | c2 broadband decrease | 0.38 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 0 | c5 response broadband increase | 0.84 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 5 | c0 beta decrease | 0.70 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 5 | c0 beta decrease | 0.96 |

![concat_bands15z K 7 centroids](concat_bands15z_centroids_K7.png)

![concat_bands15z K 7 matching](concat_bands15z_matching_K7.png)

## concat_bands15s · 15 bands, per-band shape within each electrode · run 20261126_155928

### at K 7 (the paper's K) (its own K by the rule)

ARI 0.40, NMI 0.46 against the published labels; 67 % of the electrodes stay with the type their cluster is matched to; median own loading 0.45.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 6 | 249 | c6 response low-freq. decrease | 0.67 | 79 % | 82 % |
| 3 | 183 | c4 low-frequency increase | 0.45 | 65 % | 59 % |
| 2 | 175 | c1 audio-stimulus increase | 0.60 | 97 % | 61 % |
| 4 | 264 | c3 sentence-stimulus increase | 0.53 | 67 % | 73 % |
| 1 | 112 | c0 beta decrease | 0.27 | 47 % | 39 % |
| 5 | 207 | c2 broadband decrease | 0.41 | 47 % | 78 % |
| 0 | 167 | c5 response broadband increase | 0.55 | 99 % | 55 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 5 | c2 broadband decrease | 0.74 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 6 | c6 response low-freq. decrease | 0.37 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 1 | c0 beta decrease | 0.26 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 0 | c5 response broadband increase | 0.68 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 1 | c0 beta decrease | 0.79 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 1 | c0 beta decrease | 0.78 |

![concat_bands15s K 7 centroids](concat_bands15s_centroids_K7.png)

![concat_bands15s K 7 matching](concat_bands15s_matching_K7.png)

## concat_bands15t · 15 bands, ternary map (+1 / 0 / -1) on the z-scored values · run 20261126_160700

### at K 7 (the paper's K)

ARI 0.48, NMI 0.52 against the published labels; 73 % of the electrodes stay with the type their cluster is matched to; median own loading 0.45.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 4 | 208 | c6 response low-freq. decrease | 0.73 | 76 % | 95 % |
| 1 | 123 | c4 low-frequency increase | 0.43 | 52 % | 71 % |
| 2 | 139 | c1 audio-stimulus increase | 0.72 | 95 % | 75 % |
| 5 | 303 | c3 sentence-stimulus increase | 0.61 | 78 % | 74 % |
| 0 | 113 | c0 beta decrease | 0.33 | 55 % | 45 % |
| 6 | 332 | c2 broadband decrease | 0.53 | 68 % | 71 % |
| 3 | 139 | c5 response broadband increase | 0.62 | 96 % | 64 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 6 | c2 broadband decrease | 0.62 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 4 | c6 response low-freq. decrease | 0.37 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 6 | c2 broadband decrease | 0.31 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 3 | c5 response broadband increase | 0.78 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 0 | c0 beta decrease | 0.75 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 0 | c0 beta decrease | 0.75 |

![concat_bands15t K 7 centroids](concat_bands15t_centroids_K7.png)

![concat_bands15t K 7 matching](concat_bands15t_matching_K7.png)

### at K 11 (its own K by the rule)

ARI 0.38, NMI 0.47 against the published labels; 57 % of the electrodes stay with the type their cluster is matched to; median own loading 0.37.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 2 | 182 | c6 response low-freq. decrease | 0.65 | 67 % | 96 % |
| 0 | 99 | c4 low-frequency increase | 0.41 | 47 % | 79 % |
| 8 | 130 | c1 audio-stimulus increase | 0.71 | 91 % | 76 % |
| 4 | 219 | c3 sentence-stimulus increase | 0.62 | 68 % | 89 % |
| 7 | 54 | c0 beta decrease | 0.44 | 48 % | 83 % |
| 6 | 150 | c2 broadband decrease | 0.25 | 29 % | 67 % |
| 9 | 130 | c5 response broadband increase | 0.65 | 95 % | 68 % |
| 1 | 85 | (no partner; closest c2 broadband decrease) | 0.13 | | |
| 3 | 104 | (no partner; closest c2 broadband decrease) | 0.13 | | |
| 5 | 115 | (no partner; closest c2 broadband decrease) | 0.16 | | |
| 10 | 89 | (no partner; closest c2 broadband decrease) | 0.15 | | |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 6 | c2 broadband decrease | 0.42 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 3 | unmatched | 0.33 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 1 | unmatched | 0.35 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 9 | c5 response broadband increase | 0.49 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 7 | c0 beta decrease | 0.55 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 1 | unmatched | 0.87 |

![concat_bands15t K 11 centroids](concat_bands15t_centroids_K11.png)

![concat_bands15t K 11 matching](concat_bands15t_matching_K11.png)

## concat_bands15n · 15 bands, each divided by its split-half noise sd (weight 1 + SNR) · run 20261126_161437

### at K 7 (the paper's K) (its own K by the rule)

ARI 0.50, NMI 0.52 against the published labels; 74 % of the electrodes stay with the type their cluster is matched to; median own loading 0.46.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 6 | 263 | c6 response low-freq. decrease | 0.74 | 86 % | 85 % |
| 4 | 175 | c4 low-frequency increase | 0.44 | 63 % | 60 % |
| 3 | 143 | c1 audio-stimulus increase | 0.70 | 95 % | 73 % |
| 5 | 278 | c3 sentence-stimulus increase | 0.61 | 75 % | 77 % |
| 2 | 97 | c0 beta decrease | 0.31 | 48 % | 46 % |
| 1 | 261 | c2 broadband decrease | 0.55 | 62 % | 83 % |
| 0 | 140 | c5 response broadband increase | 0.65 | 99 % | 66 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 1 | c2 broadband decrease | 0.60 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 6 | c6 response low-freq. decrease | 0.46 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 1 | c2 broadband decrease | 0.52 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 0 | c5 response broadband increase | 0.84 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 2 | c0 beta decrease | 0.77 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 2 | c0 beta decrease | 0.93 |

![concat_bands15n K 7 centroids](concat_bands15n_centroids_K7.png)

![concat_bands15n K 7 matching](concat_bands15n_matching_K7.png)

## concat_bands15nu · 15 bands, noise-weighted then unit length per electrode · run 20261126_162215

### at K 7 (the paper's K) (its own K by the rule)

ARI 0.50, NMI 0.52 against the published labels; 74 % of the electrodes stay with the type their cluster is matched to; median own loading 0.46.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 6 | 263 | c6 response low-freq. decrease | 0.74 | 86 % | 85 % |
| 4 | 175 | c4 low-frequency increase | 0.44 | 63 % | 60 % |
| 3 | 143 | c1 audio-stimulus increase | 0.70 | 95 % | 73 % |
| 5 | 278 | c3 sentence-stimulus increase | 0.61 | 75 % | 77 % |
| 2 | 97 | c0 beta decrease | 0.31 | 48 % | 46 % |
| 1 | 261 | c2 broadband decrease | 0.55 | 62 % | 83 % |
| 0 | 140 | c5 response broadband increase | 0.65 | 99 % | 66 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 1 | c2 broadband decrease | 0.60 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 6 | c6 response low-freq. decrease | 0.46 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 1 | c2 broadband decrease | 0.52 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 0 | c5 response broadband increase | 0.84 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 2 | c0 beta decrease | 0.77 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 2 | c0 beta decrease | 0.93 |

![concat_bands15nu K 7 centroids](concat_bands15nu_centroids_K7.png)

![concat_bands15nu K 7 matching](concat_bands15nu_matching_K7.png)

## concat_bands5s · 5 bands, per-band shape within each electrode · run 20261126_162818

### at K 7 (the paper's K) (its own K by the rule)

ARI 0.26, NMI 0.35 against the published labels; 51 % of the electrodes stay with the type their cluster is matched to; median own loading 0.41.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 4 | 261 | c6 response low-freq. decrease | 0.61 | 76 % | 76 % |
| 2 | 222 | c4 low-frequency increase | 0.35 | 60 % | 45 % |
| 3 | 239 | c1 audio-stimulus increase | 0.45 | 99 % | 45 % |
| 5 | 123 | c3 sentence-stimulus increase | 0.14 | 18 % | 41 % |
| 0 | 148 | c0 beta decrease | 0.16 | 35 % | 22 % |
| 1 | 187 | c2 broadband decrease | 0.28 | 34 % | 63 % |
| 6 | 177 | c5 response broadband increase | 0.49 | 96 % | 50 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 1 | c2 broadband decrease | 0.51 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 4 | c6 response low-freq. decrease | 0.45 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 4 | c6 response low-freq. decrease | 0.28 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 6 | c5 response broadband increase | 0.57 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 0 | c0 beta decrease | 0.56 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 0 | c0 beta decrease | 0.79 |

![concat_bands5s K 7 centroids](concat_bands5s_centroids_K7.png)

![concat_bands5s K 7 matching](concat_bands5s_matching_K7.png)

## concat_bands5n · 5 bands, each divided by its split-half noise sd · run 20261126_163346

### at K 7 (the paper's K)

ARI 0.36, NMI 0.41 against the published labels; 64 % of the electrodes stay with the type their cluster is matched to; median own loading 0.43.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 2 | 257 | c6 response low-freq. decrease | 0.61 | 75 % | 76 % |
| 5 | 188 | c4 low-frequency increase | 0.33 | 53 % | 47 % |
| 4 | 161 | c1 audio-stimulus increase | 0.60 | 93 % | 63 % |
| 3 | 231 | c3 sentence-stimulus increase | 0.48 | 59 % | 73 % |
| 1 | 99 | c0 beta decrease | 0.18 | 31 % | 29 % |
| 6 | 276 | c2 broadband decrease | 0.46 | 56 % | 71 % |
| 0 | 145 | c5 response broadband increase | 0.60 | 96 % | 61 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 6 | c2 broadband decrease | 0.57 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 2 | c6 response low-freq. decrease | 0.38 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 6 | c2 broadband decrease | 0.42 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 0 | c5 response broadband increase | 0.80 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 1 | c0 beta decrease | 0.65 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 1 | c0 beta decrease | 0.94 |

![concat_bands5n K 7 centroids](concat_bands5n_centroids_K7.png)

![concat_bands5n K 7 matching](concat_bands5n_matching_K7.png)

### at K 8 (its own K by the rule)

ARI 0.35, NMI 0.41 against the published labels; 61 % of the electrodes stay with the type their cluster is matched to; median own loading 0.41.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 4 | 251 | c6 response low-freq. decrease | 0.61 | 75 % | 77 % |
| 6 | 161 | c4 low-frequency increase | 0.32 | 48 % | 50 % |
| 2 | 158 | c1 audio-stimulus increase | 0.60 | 92 % | 63 % |
| 7 | 206 | c3 sentence-stimulus increase | 0.49 | 56 % | 79 % |
| 5 | 96 | c0 beta decrease | 0.21 | 35 % | 34 % |
| 1 | 245 | c2 broadband decrease | 0.41 | 49 % | 70 % |
| 0 | 127 | c5 response broadband increase | 0.65 | 94 % | 69 % |
| 3 | 113 | (no partner; closest c2 broadband decrease) | 0.16 | | |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 1 | c2 broadband decrease | 0.50 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 1 | c2 broadband decrease | 0.38 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 1 | c2 broadband decrease | 0.46 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 0 | c5 response broadband increase | 0.75 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 5 | c0 beta decrease | 0.65 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 5 | c0 beta decrease | 0.92 |

![concat_bands5n K 8 centroids](concat_bands5n_centroids_K8.png)

![concat_bands5n K 8 matching](concat_bands5n_matching_K8.png)

## concat_bands5nu · 5 bands, noise-weighted then unit length per electrode · run 20261126_163916

### at K 7 (the paper's K)

ARI 0.36, NMI 0.41 against the published labels; 64 % of the electrodes stay with the type their cluster is matched to; median own loading 0.43.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 2 | 257 | c6 response low-freq. decrease | 0.61 | 75 % | 76 % |
| 5 | 188 | c4 low-frequency increase | 0.33 | 53 % | 47 % |
| 4 | 161 | c1 audio-stimulus increase | 0.60 | 93 % | 63 % |
| 3 | 231 | c3 sentence-stimulus increase | 0.48 | 59 % | 73 % |
| 1 | 99 | c0 beta decrease | 0.18 | 31 % | 29 % |
| 6 | 276 | c2 broadband decrease | 0.46 | 56 % | 71 % |
| 0 | 145 | c5 response broadband increase | 0.60 | 96 % | 61 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 6 | c2 broadband decrease | 0.57 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 2 | c6 response low-freq. decrease | 0.38 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 6 | c2 broadband decrease | 0.42 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 0 | c5 response broadband increase | 0.80 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 1 | c0 beta decrease | 0.65 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 1 | c0 beta decrease | 0.94 |

![concat_bands5nu K 7 centroids](concat_bands5nu_centroids_K7.png)

![concat_bands5nu K 7 matching](concat_bands5nu_matching_K7.png)

### at K 8 (its own K by the rule)

ARI 0.35, NMI 0.41 against the published labels; 61 % of the electrodes stay with the type their cluster is matched to; median own loading 0.41.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 4 | 251 | c6 response low-freq. decrease | 0.61 | 75 % | 77 % |
| 6 | 161 | c4 low-frequency increase | 0.32 | 48 % | 50 % |
| 2 | 158 | c1 audio-stimulus increase | 0.60 | 92 % | 63 % |
| 7 | 206 | c3 sentence-stimulus increase | 0.49 | 56 % | 79 % |
| 5 | 96 | c0 beta decrease | 0.21 | 35 % | 34 % |
| 1 | 245 | c2 broadband decrease | 0.41 | 49 % | 70 % |
| 0 | 127 | c5 response broadband increase | 0.65 | 94 % | 69 % |
| 3 | 113 | (no partner; closest c2 broadband decrease) | 0.16 | | |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 1 | c2 broadband decrease | 0.50 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 1 | c2 broadband decrease | 0.38 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 1 | c2 broadband decrease | 0.46 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 0 | c5 response broadband increase | 0.75 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 5 | c0 beta decrease | 0.65 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 5 | c0 beta decrease | 0.92 |

![concat_bands5nu K 8 centroids](concat_bands5nu_centroids_K8.png)

![concat_bands5nu K 8 matching](concat_bands5nu_matching_K8.png)

## concat_hfas · 70-150 Hz as shape (rms with the cohort-median floor) · run 20261126_164406

### at K 7 (the paper's K)

ARI 0.10, NMI 0.17 against the published labels; 34 % of the electrodes stay with the type their cluster is matched to; median own loading 0.31.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 0 | 178 | c6 response low-freq. decrease | 0.13 | 19 % | 28 % |
| 3 | 100 | c4 low-frequency increase | 0.09 | 14 % | 23 % |
| 2 | 259 | c1 audio-stimulus increase | 0.37 | 91 % | 38 % |
| 5 | 107 | c3 sentence-stimulus increase | 0.08 | 10 % | 28 % |
| 4 | 171 | c0 beta decrease | 0.17 | 42 % | 23 % |
| 1 | 338 | c2 broadband decrease | 0.27 | 42 % | 43 % |
| 6 | 204 | c5 response broadband increase | 0.38 | 87 % | 40 % |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 1 | c2 broadband decrease | 0.25 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 1 | c2 broadband decrease | 0.28 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 0 | c6 response low-freq. decrease | 0.23 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 6 | c5 response broadband increase | 0.42 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 4 | c0 beta decrease | 0.44 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 4 | c0 beta decrease | 0.42 |

![concat_hfas K 7 centroids](concat_hfas_centroids_K7.png)

![concat_hfas K 7 matching](concat_hfas_matching_K7.png)

### at K 11 (its own K by the rule)

ARI 0.09, NMI 0.18 against the published labels; 29 % of the electrodes stay with the type their cluster is matched to; median own loading 0.26.

| variant cluster | n | matched published type | Jaccard | keeps of the type | of the cluster from that type |
|---|---|---|---|---|---|
| 6 | 128 | c6 response low-freq. decrease | 0.15 | 20 % | 41 % |
| 8 | 150 | c4 low-frequency increase | 0.14 | 23 % | 25 % |
| 10 | 105 | c1 audio-stimulus increase | 0.30 | 46 % | 48 % |
| 1 | 183 | c3 sentence-stimulus increase | 0.11 | 16 % | 26 % |
| 9 | 130 | c0 beta decrease | 0.23 | 45 % | 32 % |
| 3 | 168 | c2 broadband decrease | 0.28 | 33 % | 68 % |
| 7 | 99 | c5 response broadband increase | 0.42 | 61 % | 58 % |
| 0 | 134 | (no partner; closest c6 response low-freq. decrease) | 0.15 | | |
| 2 | 93 | (no partner; closest c2 broadband decrease) | 0.09 | | |
| 4 | 59 | (no partner; closest c3 sentence-stimulus increase) | 0.09 | | |
| 5 | 108 | (no partner; closest c2 broadband decrease) | 0.15 | | |

| electrode | why it is here | published | variant cluster | matched type | own loading |
|---|---|---|---|---|---|
| EL033 PHG_R12 | Figure 1 production row | c2 broadband decrease | 3 | c2 broadband decrease | 0.22 |
| PAT_1327 CPG13 | Figure 1 beta-decrease row | c6 response low-freq. decrease | 8 | c4 low-frequency increase | 0.21 |
| PAT_5533 IPD3 | Figure 1 audio row | c3 sentence-stimulus increase | 8 | c4 low-frequency increase | 0.30 |
| EL043 IOG7 | Figure 1 visual row | c5 response broadband increase | 7 | c5 response broadband increase | 0.30 |
| EL042 STG_R5 | most representative c1 | c0 beta decrease | 9 | c0 beta decrease | 0.35 |
| EL035 TTG_R1 | types-figure example | c0 beta decrease | 9 | c0 beta decrease | 0.58 |

![concat_hfas K 11 centroids](concat_hfas_centroids_K11.png)

![concat_hfas K 11 matching](concat_hfas_matching_K11.png)

![one-patient rule](one_patient_rule.png)

![band shares](band_shares.png)
