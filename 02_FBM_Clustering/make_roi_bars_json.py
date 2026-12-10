"""The ROI bars of every cluster, as one JSON per cohort for the exploded view (cluster_exploded.html: the
histogram panel of a zoomed cluster and its "significant" ROIs; Lora, 2026-12-10).

Reads member_measures/out_<cache>/region_bars/percent_in_roi_by_k.csv, written by 19_region_bars.py --rois --all-k
(every k-means and convex-NMF run of the cache at every K of its sweep: per cluster and ROI the share of the
cluster's argmax members in the ROI, a 95 % patient-bootstrap interval, the cohort's own share; `passes` = the
cluster partition passes the 50 % one-patient rule), and writes

    outputs/250_recon/fsaverage/coverage_viz_<cache>/roi_bars.json
      rois: the 14 ROI names in id order (rois.json), cohort_percent: the cohort's share per ROI,
      runs: { "<method>__<set>__<stamp>": { "<K>": { passes, clusters: { "<id>": { n, pct, lo, hi } } } } }
      (pct / lo / hi: 14 numbers in ROI order)

Enriched = lo above the cohort share (the CSV's `above`); depleted = hi below it: the page marks both.

    python make_roi_bars_json.py            # v20, v20smooth, v20_ng
"""
import datetime as dt
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FS = HERE / "outputs" / "250_recon" / "fsaverage"
CACHES = ("v20", "v20smooth", "v20_ng")


def bars_json(cache: str) -> Path:
    rois = json.loads((FS / "activity_viz" / "rois.json").read_text(encoding="utf-8"))
    names = [r["name"] for r in rois["regions"].values()]
    t = pd.read_csv(HERE / "member_measures" / f"out_{cache}" / "region_bars" / "percent_in_roi_by_k.csv")
    assert set(t.region) == set(names), set(t.region) ^ set(names)
    cohort = [round(float(t[t.region == n].cohort_percent.iloc[0]), 3) for n in names]
    runs: dict = {}
    for (method, fset, stamp, k), g in t.groupby(["method", "fset", "run", "K"]):
        entry = runs.setdefault(f"{method}__{fset}__{stamp}", {}).setdefault(str(int(k)), {"passes": bool(g.passes.iloc[0]), "clusters": {}})
        for cid, gc in g.groupby("cluster"):
            by = gc.set_index("region")
            entry["clusters"][str(int(cid))] = {
                "n": int(by.n_cluster.iloc[0]),
                "pct": [round(float(by.loc[n].percent), 2) if n in by.index else None for n in names],
                "lo": [round(float(by.loc[n].ci_low), 2) if n in by.index else None for n in names],
                "hi": [round(float(by.loc[n].ci_high), 2) if n in by.index else None for n in names],
            }
    doc = {"generated": dt.date.today().isoformat(), "cache": f"concat_source_{cache}",
           "source": "member_measures/19_region_bars.py --rois --all-k (argmax members, 1000 patient bootstraps)",
           "rois": names, "cohort_percent": cohort, "runs": runs}
    text = json.dumps(doc, separators=(",", ":"))
    out = FS / f"coverage_viz_{cache}" / "roi_bars.json"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as fh:   # written locally, then copied: the share truncates
        fh.write(text); tmp = Path(fh.name)
    shutil.copyfile(tmp, out); tmp.unlink()
    assert out.read_text(encoding="utf-8") == text, "the share copy differs"
    n_k = sum(len(ks) for ks in runs.values())
    print(f"{cache}: {len(runs)} runs, {n_k} run-K cells, {len(text) / 1e6:.2f} MB -> {out.relative_to(HERE)}")
    return out


if __name__ == "__main__":
    for c in CACHES:
        bars_json(c)
