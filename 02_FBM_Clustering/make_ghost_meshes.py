"""Ghost surfaces for the exploded cluster view (lorafanda.github.io/cluster_exploded.html, 2026-12-07).

Each fsaverage pial hemisphere, decimated to a fifth of its triangles (vtkQuadricDecimation through pyvista),
written as one flat little-endian binary the page reads with typed arrays:

    uint32 n_vertices, uint32 n_triangles, float32 xyz * n_vertices, uint32 abc * n_triangles

The page draws one ghost per cluster layer, so a fifth of 327,680 triangles per hemisphere keeps K layers
light. Same frame as the .gii (identity transform) and as contacts.json.

    python make_ghost_meshes.py      ->  outputs/250_recon/fsaverage/meshes/fsaverage_{lh,rh}.ghost.bin
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pyvista as pv

MESHES = Path(__file__).resolve().parent / "outputs" / "250_recon" / "fsaverage" / "meshes"
KEEP = 0.2                      # fraction of the triangles kept


def ghost(hemi: str) -> Path:
    gii = nib.load(MESHES / f"fsaverage_{hemi}.gii")
    pts = np.asarray(gii.darrays[0].data, dtype=np.float32)
    tri = np.asarray(gii.darrays[1].data, dtype=np.int64)
    faces = np.c_[np.full(len(tri), 3, dtype=np.int64), tri].ravel()
    dec = pv.PolyData(pts, faces).decimate(1 - KEEP)
    v = np.asarray(dec.points, dtype="<f4")
    f = np.asarray(dec.faces).reshape(-1, 4)[:, 1:].astype("<u4")
    out = MESHES / f"fsaverage_{hemi}.ghost.bin"
    with open(out, "wb") as fh:
        fh.write(np.array([len(v), len(f)], dtype="<u4").tobytes())
        fh.write(v.tobytes())
        fh.write(f.tobytes())
    # read back: the header and the last triangle must match what was written
    raw = out.read_bytes()
    n_v, n_f = np.frombuffer(raw[:8], dtype="<u4")
    assert (n_v, n_f) == (len(v), len(f)) and len(raw) == 8 + 12 * n_v + 12 * n_f
    assert np.array_equal(np.frombuffer(raw[-12:], dtype="<u4"), f[-1])
    print(f"{hemi}: {len(tri):,} -> {len(f):,} triangles, {len(v):,} vertices, {len(raw) / 1e6:.2f} MB -> {out.name}")
    return out


if __name__ == "__main__":
    for h in ("lh", "rh"):
        ghost(h)
