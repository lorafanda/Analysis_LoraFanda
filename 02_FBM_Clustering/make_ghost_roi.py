"""Lora's 14 ROIs on the ghost surfaces of the exploded view (lorafanda.github.io/cluster_exploded.html, key r;
2026-12-10, "ROIs not as spheres but as outlines of the region, like the cluster visualizer").

For each vertex of the decimated pial surfaces the page draws (meshes/fsaverage_{lh,rh}.ghost.bin, written by
make_ghost_meshes.py) the ROI id and the ring of its nearest full-resolution pial vertex, as make_roi_fill.py wrote
them per fsaverage vertex (activity_viz/roi_fill_{lh,rh}_u8.bin: 1-14, 0 = none; roi_layer_{lh,rh}_u8.bin: 0 inner
quarter, 1 next 40 %, 2 rest, by Mahalanobis distance from the ROI's centre). One flat binary per hemisphere:

    meshes/fsaverage_{lh,rh}.ghost.roi.bin   uint32 n_vertices, uint8 roi * n, uint8 ring * n

    python make_ghost_roi.py
"""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

FS = Path(__file__).resolve().parent / "outputs" / "250_recon" / "fsaverage"


def ghost_roi(hemi: str) -> Path:
    raw = (FS / "meshes" / f"fsaverage_{hemi}.ghost.bin").read_bytes()
    n_v, n_t = (int(x) for x in np.frombuffer(raw[:8], dtype="<u4"))
    ghost = np.frombuffer(raw[8:8 + 12 * n_v], dtype="<f4").reshape(n_v, 3)
    full = np.asarray(nib.load(FS / "meshes" / f"fsaverage_{hemi}.gii").darrays[0].data, dtype=np.float32)
    roi = np.fromfile(FS / "activity_viz" / f"roi_fill_{hemi}_u8.bin", dtype=np.uint8)
    ring = np.fromfile(FS / "activity_viz" / f"roi_layer_{hemi}_u8.bin", dtype=np.uint8)
    assert len(roi) == len(full) == len(ring), (len(roi), len(full), len(ring))
    dist, idx = cKDTree(full).query(ghost)
    out = FS / "meshes" / f"fsaverage_{hemi}.ghost.roi.bin"
    out.write_bytes(np.array([n_v], dtype="<u4").tobytes() + roi[idx].tobytes() + ring[idx].tobytes())
    back = out.read_bytes()
    assert len(back) == 4 + 2 * n_v and int(np.frombuffer(back[:4], dtype="<u4")[0]) == n_v
    counts = np.bincount(roi[idx], minlength=15).tolist()
    print(f"{hemi}: {n_v:,} ghost vertices, nearest pial vertex at most {dist.max():.2f} mm away; "
          f"{int((roi[idx] > 0).sum()):,} in a ROI; per ROI id 1-14: {counts[1:]} -> {out.name}")
    return out


if __name__ == "__main__":
    for h in ("lh", "rh"):
        ghost_roi(h)
