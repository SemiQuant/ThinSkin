"""
Core analysis for ThinSkin
==========================
Analyses an STL file and identifies regions where the local geometry is
thinner than a specified diameter threshold.

Method
------
For every vertex in the mesh we estimate the local "inscribed diameter"
using two complementary approaches:
  1. Ray-cast thickness  - cast rays inward along the inverted vertex normal
     and find the nearest opposing surface hit.
  2. Local curvature radius  - computed from the mean curvature at each
     vertex via the cotangent-weighted Laplacian.

The minimum of both estimates is used as the effective local diameter.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    import trimesh
except ImportError:  # pragma: no cover
    sys.exit("ERROR: trimesh not found.  Run:  pip install trimesh numpy scipy rtree")


# -- thickness / curvature -----------------------------------------------------

def estimate_thickness_raycasting(mesh: "trimesh.Trimesh") -> np.ndarray:
    """Estimate per-vertex wall thickness by casting rays inward."""
    vertices = mesh.vertices
    normals = mesh.vertex_normals
    thickness = np.full(len(vertices), np.inf)
    ray_origins = vertices - normals * 1e-4
    ray_directions = -normals

    locations, index_ray, _ = mesh.ray.intersects_location(
        ray_origins=ray_origins,
        ray_directions=ray_directions,
        multiple_hits=False,
    )
    if len(index_ray):
        dists = np.linalg.norm(locations - ray_origins[index_ray], axis=1)
        thickness[index_ray] = dists
    return thickness


def estimate_curvature_radius(mesh: "trimesh.Trimesh") -> np.ndarray:
    """Estimate per-vertex curvature radius via the cotangent Laplacian."""
    vertices = mesh.vertices
    faces = mesh.faces
    n = len(vertices)
    area = np.zeros(n)
    Lv = np.zeros((n, 3))

    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        vi = vertices[faces[:, i]]
        vj = vertices[faces[:, j]]
        vk = vertices[faces[:, k]]
        u = vi - vk
        v = vj - vk
        cos_k = np.einsum('ij,ij->i', u, v)
        cross_k = np.cross(u, v)
        sin_k = np.linalg.norm(cross_k, axis=1)
        cot_k = np.where(sin_k > 1e-10, cos_k / sin_k, 0.0)
        face_area = 0.5 * sin_k
        for fi in range(3):
            np.add.at(area, faces[:, fi], face_area / 3.0)
        np.add.at(Lv, faces[:, i], cot_k[:, None] * (vi - vj))
        np.add.at(Lv, faces[:, j], cot_k[:, None] * (vj - vi))

    safe_area = np.where(area > 1e-12, area, 1e-12)
    H = np.linalg.norm(Lv, axis=1) / (2.0 * safe_area)
    return np.where(H > 1e-6, 1.0 / H, np.inf)


# -- OBJ export ----------------------------------------------------------------

def export_coloured_obj(mesh, eff_diam, threshold, path):
    """Write the full mesh with red=narrow / green=OK vertex colours."""
    verts = mesh.vertices
    faces = mesh.faces
    normals = mesh.vertex_normals
    d_norm = np.clip(eff_diam / threshold, 0.0, 1.0)
    with open(path, "w") as f:
        f.write("# ThinSkin - colour-coded OBJ\n")
        f.write(f"# Red vertices are below {threshold} mm effective diameter\n\n")
        for v, d in zip(verts, d_norm):
            r = 1.0 - d
            g = d
            b = 0.0
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {r:.3f} {g:.3f} {b:.3f}\n")
        for vn in normals:
            f.write(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}\n")
        for face in faces:
            i0, i1, i2 = face + 1
            f.write(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}\n")


# Backwards-compatible private alias (kept so existing imports keep working).
_export_coloured_obj = export_coloured_obj


def diameter_breakdown(eff_diam, threshold):
    """Return a list of (label, count, is_narrow) rows for the histogram."""
    finite = eff_diam[np.isfinite(eff_diam)]
    rows = []
    if not len(finite):
        return rows
    bins = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, np.inf]
    labels = ["<0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "3-5", "5-10", ">10"]
    for lo, hi, lbl in zip(bins[:-1], bins[1:], labels):
        count = int(((finite >= lo) & (finite < hi)).sum())
        rows.append((lbl, count, hi <= threshold))
    return rows


# -- result container ----------------------------------------------------------

@dataclass
class AnalysisResult:
    """Container for the outputs of :func:`analyse_mesh`."""
    mesh: "trimesh.Trimesh"
    eff_diam: np.ndarray
    thickness: np.ndarray
    curv_radius: np.ndarray
    threshold: float
    narrow_mask: np.ndarray
    n_narrow: int
    pct_narrow: float
    stl_path: Optional[str] = None
    obj_path: Optional[str] = None
    png_path: Optional[str] = None
    written: list = field(default_factory=list)


def load_mesh(input_path: str) -> "trimesh.Trimesh":
    """Load and validate an STL into a single Trimesh."""
    try:
        mesh = trimesh.load_mesh(input_path)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"loading STL: {e}") from e
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError("loaded object is not a single Trimesh.")
    return mesh


def compute_effective_diameter(mesh: "trimesh.Trimesh"):
    """Return (eff_diam, thickness, curv_radius) per vertex."""
    thickness = estimate_thickness_raycasting(mesh)
    curv_radius = estimate_curvature_radius(mesh)
    eff_diam = np.minimum(thickness, 2.0 * curv_radius)
    return eff_diam, thickness, curv_radius
