"""Lora's 14 ROIs on fsaverage, for the cluster visualizer's ROI balloons (cluster_visualizer*.html, key b) and the
exploded view's ellipsoids (cluster_exploded.html, key r). 2026-12-08.

    python make_roi_fill.py   ->  outputs/250_recon/fsaverage/activity_viz/
        roi_fill_{lh,rh}_u8.bin    per pial vertex (the order of meshes/fsaverage_{lh,rh}.gii) the ROI id 1-14, 0 = none
        roi_layer_{lh,rh}_u8.bin   per vertex 0 / 1 / 2: the quarter of its ROI's vertices closest to the ROI's centre
                                   (Mahalanobis distance), the next 40 %, the rest - the inner, middle and outer
                                   ring the page draws at falling opacity ("more transparent away from the centre")
        rois.json                  per ROI: id, name, DK labels, aseg structures, colour, and per hemisphere the
                                   centre, the three principal axes and the SD along each, in mm (the ellipsoid of
                                   the exploded view)

The ROI table is functions/lf_anatomy.ROI_LABELS / ROI_ASEG (her grouping of the Desikan-Killiany labels; the
hippocampus and amygdala belong to medial temporal). Surfaces and labels: fsaverage lh/rh.pial + lh/rh.aparc.annot,
and mri/aseg.mgz for the hippocampus and amygdala (tkr RAS, the surface frame), of the Bern reconstruction folder.
The gii meshes the pages draw are lh/rh.pial in the same vertex order (checked 2026-12-08, max difference 0 mm).
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fsio
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from functions.lf_anatomy import ROI_ORDER, ROI_LABELS, ROI_ASEG, ROI_COLOURS   # noqa: E402

FS = Path(r"S:\HumanNeuronLab\DATARAW\SEEG_EXPERIMENTS_BERN\Reconstruction\fsaverage")
OUT = HERE / "outputs" / "250_recon" / "fsaverage" / "activity_viz"
ASEG_ID = {("lh", "Hippocampus"): 17, ("lh", "Amygdala"): 18, ("rh", "Hippocampus"): 53, ("rh", "Amygdala"): 54}
RINGS = (0.25, 0.65)                    # the inner ring = the quarter of a ROI's vertices closest to its centre (in
                                        # Mahalanobis distance), the middle ring up to 65 %, the outer ring the rest

aseg = nib.load(FS / "mri" / "aseg.mgz")
seg = np.asarray(aseg.dataobj).astype(int)
vox2tkr = aseg.header.get_vox2ras_tkr()


def aseg_points(h, structure):
    ijk = np.argwhere(seg == ASEG_ID[(h, structure)])
    return (vox2tkr @ np.c_[ijk, np.ones(len(ijk))].T).T[:, :3]


regions = {}
for h in ("lh", "rh"):
    v, _ = fsio.read_geometry(FS / "surf" / f"{h}.pial")
    lab, _, names = fsio.read_annot(FS / "label" / f"{h}.aparc.annot")
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
    fill = np.zeros(len(v), np.uint8)
    layer = np.full(len(v), 2, np.uint8)
    for num, roi in enumerate(ROI_ORDER, start=1):
        idx = [names.index(l) for l in ROI_LABELS[roi]]
        sel = np.isin(lab, idx)
        fill[sel] = num
        pts = np.vstack([v[sel]] + [aseg_points(h, s) for s in ROI_ASEG.get(roi, [])])
        c = pts.mean(0)
        w, U = np.linalg.eigh(np.cov(pts.T))
        sd = np.sqrt(np.maximum(w, 1e-9))
        d = np.sqrt(((((v[sel] - c) @ U) / sd) ** 2).sum(1))          # Mahalanobis distance of each vertex to the centre
        q1, q2 = np.quantile(d, RINGS)                                 # the same share of every ROI in each ring
        layer[sel] = np.where(d <= q1, 0, np.where(d <= q2, 1, 2))
        entry = regions.setdefault(str(num), dict(id=num, name=roi, dk_labels=ROI_LABELS[roi],
                                                  aseg_structures=ROI_ASEG.get(roi, []), colour=ROI_COLOURS[roi]))
        entry[h] = dict(centre_mm=[round(float(x), 1) for x in c], n_points=int(len(pts)),
                        axes_mm=[[round(float(x), 2) for x in U[:, k]] for k in range(3)],
                        sd_mm=[round(float(x), 1) for x in sd],
                        ring_share=[round(float((layer[sel] == k).mean()), 2) for k in range(3)])
    (OUT / f"roi_fill_{h}_u8.bin").write_bytes(fill.tobytes())
    (OUT / f"roi_layer_{h}_u8.bin").write_bytes(layer.tobytes())
    print(f"{h}: {len(v)} vertices, {(fill > 0).sum()} in a ROI, rings "
          f"{[int((layer[fill > 0] == k).sum()) for k in range(3)]}")

doc = {"space": "fsaverage pial / aseg, tkr RAS mm (x right, y anterior, z superior)",
       "source": "functions/lf_anatomy.ROI_LABELS (Lora's grouping of the Desikan-Killiany labels, 2026-12-08); "
                 "make_roi_fill.py", "rings_mahalanobis": list(RINGS), "regions": regions}
(OUT / "rois.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
back = json.loads((OUT / "rois.json").read_text(encoding="utf-8"))
assert back == doc, "rois.json read-back differs"
for h in ("lh", "rh"):
    assert len((OUT / f"roi_fill_{h}_u8.bin").read_bytes()) == 163842 == len((OUT / f"roi_layer_{h}_u8.bin").read_bytes())
print("wrote", OUT / "rois.json", "and the four u8 files")
