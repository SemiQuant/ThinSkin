"""
Annotated CAD-style report rendering for ThinSkin.

Produces a 2x2 grid of annotated orthographic views saved as a PNG:
  *_annotated_views.png - CAD-style multi-view annotated report image
"""

from __future__ import annotations

import sys

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError:  # pragma: no cover
    sys.exit("ERROR: matplotlib not found.  Run:  pip install matplotlib")


# -- projection helpers --------------------------------------------------------

def project_vertices(vertices, view: str) -> np.ndarray:
    """Return (N,2) 2-D projection for a named orthographic view."""
    x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    if view == "top":
        return np.column_stack([x, y])
    if view == "front":
        return np.column_stack([x, z])
    if view == "side":
        return np.column_stack([y, z])
    if view == "isometric":
        a = np.radians(30)
        xi = x * np.cos(a) - y * np.cos(a)
        yi = x * np.sin(a) + y * np.sin(a) + z
        return np.column_stack([xi, yi])
    raise ValueError(f"Unknown view: {view}")


def _face_projected_depth(vertices, faces, view):
    """Return per-face depth for painter's-algorithm sorting."""
    tri = vertices[faces]
    cx, cy, cz = tri[:, :, 0].mean(1), tri[:, :, 1].mean(1), tri[:, :, 2].mean(1)
    if view == "top":
        return -cy
    if view == "front":
        return -cy
    if view == "side":
        return cx
    if view == "isometric":
        return -(cx + cy - cz)
    return np.zeros(len(faces))


# -- annotated view renderer ---------------------------------------------------

VIEWS = ["isometric", "top", "front", "side"]
VIEW_LABELS = {
    "isometric": "Isometric",
    "top": "Top (XY)",
    "front": "Front (XZ)",
    "side": "Side (YZ)",
}

# CAD-style colour palette
BG_COLOR = "#dff0f7"
PANEL_BG = "#e8f4f8"
MESH_OK = "#c8860a"
MESH_NARROW = "#cc2222"
EDGE_COLOR = "#7a5500"
GRID_COLOR = "#b0cdd8"
ANNOT_BOX_BG = "#ffffcc"
ANNOT_BOX_ED = "#333333"
AXIS_X = "#cc2222"
AXIS_Y = "#228822"
AXIS_Z = "#2255cc"


def _render_view(ax, mesh, eff_diam, threshold, view, show_grid=True):
    """Render one orthographic view onto a matplotlib Axes."""
    verts = mesh.vertices
    faces = mesh.faces

    proj = project_vertices(verts, view)
    depths = _face_projected_depth(verts, faces, view)
    order = np.argsort(depths)

    narrow_v = eff_diam < threshold

    polys_ok = []
    polys_narrow = []
    for fi in order:
        tri2d = proj[faces[fi]]
        is_narrow = narrow_v[faces[fi]].any()
        if is_narrow:
            polys_narrow.append(tri2d)
        else:
            polys_ok.append(tri2d)

    from matplotlib.collections import PolyCollection

    if polys_ok:
        pc_ok = PolyCollection(polys_ok, facecolor=MESH_OK,
                               edgecolor=EDGE_COLOR, linewidth=0.15, alpha=0.85)
        ax.add_collection(pc_ok)

    if polys_narrow:
        pc_n = PolyCollection(polys_narrow, facecolor=MESH_NARROW,
                              edgecolor="#880000", linewidth=0.2, alpha=0.95, zorder=3)
        ax.add_collection(pc_n)

    ax.set_facecolor(BG_COLOR)
    if show_grid:
        ax.grid(True, color=GRID_COLOR, linewidth=0.5, linestyle="--", alpha=0.6)

    pad = (proj.max() - proj.min()) * 0.12 + 0.5
    ax.set_xlim(proj[:, 0].min() - pad, proj[:, 0].max() + pad)
    ax.set_ylim(proj[:, 1].min() - pad, proj[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6, color=GRID_COLOR)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)

    _draw_axis_indicator(ax, view)
    _annotate_narrow_regions(ax, proj, narrow_v, eff_diam, threshold, view)

    ax.set_title(VIEW_LABELS[view], fontsize=8, fontweight="bold",
                 color="#223344", pad=3)


def _draw_axis_indicator(ax, view):
    """Draw a small WCS triad in the bottom-left corner."""
    xl, xr = ax.get_xlim()
    yb, yt = ax.get_ylim()
    ox = xl + (xr - xl) * 0.07
    oy = yb + (yt - yb) * 0.07
    L = (xr - xl) * 0.08

    labels = {
        "top": [("X", L, 0, AXIS_X), ("Y", 0, L, AXIS_Y)],
        "front": [("X", L, 0, AXIS_X), ("Z", 0, L, AXIS_Z)],
        "side": [("Y", L, 0, AXIS_Y), ("Z", 0, L, AXIS_Z)],
        "isometric": [("X", L * 0.87, -L * 0.5, AXIS_X),
                      ("Y", -L * 0.87, -L * 0.5, AXIS_Y),
                      ("Z", 0, L, AXIS_Z)],
    }
    arrs = labels.get(view, [])
    for lbl, dx, dy, col in arrs:
        ax.annotate("", xy=(ox + dx, oy + dy), xytext=(ox, oy),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2),
                    zorder=10)
        ax.text(ox + dx * 1.25, oy + dy * 1.25, lbl, fontsize=5, color=col,
                ha="center", va="center", fontweight="bold", zorder=10)
    ax.plot(ox, oy, "o", color="#334455", markersize=2, zorder=11)


# module-level stash so cluster fn can access it
_eff_diam_global = None


def eff_diam_for_cluster(indices):
    if _eff_diam_global is None:
        return 0.0
    vals = _eff_diam_global[indices]
    finite = vals[np.isfinite(vals)]
    return float(finite.min()) if len(finite) else 0.0


def _cluster_narrow_points(proj_narrow, max_annotations=6):
    """Group nearby narrow vertices into clusters so we don't spam annotations."""
    if len(proj_narrow) == 0:
        return []
    from scipy.spatial import cKDTree
    tree = cKDTree(proj_narrow)
    radius = (proj_narrow.max() - proj_narrow.min()) * 0.08 + 0.5
    visited = np.zeros(len(proj_narrow), bool)
    clusters = []
    for i in range(len(proj_narrow)):
        if visited[i]:
            continue
        idxs = tree.query_ball_point(proj_narrow[i], radius)
        for idx in idxs:
            visited[idx] = True
        clusters.append(idxs)
    clusters.sort(key=len, reverse=True)
    result = []
    for cl in clusters[:max_annotations]:
        pts = proj_narrow[cl]
        result.append((pts[:, 0].mean(), pts[:, 1].mean(),
                       len(cl), eff_diam_for_cluster(cl)))
    return result


def _annotate_narrow_regions(ax, proj, narrow_v, eff_diam, threshold, view):
    """Place leader-line callouts on each cluster of narrow vertices."""
    global _eff_diam_global
    _eff_diam_global = eff_diam

    proj_narrow = proj[narrow_v]
    if len(proj_narrow) == 0:
        return

    clusters = _cluster_narrow_points(proj_narrow)
    if not clusters:
        return

    xl, xr = ax.get_xlim()
    yb, yt = ax.get_ylim()
    w = xr - xl
    h = yt - yb

    offsets = [
        (0.22, 0.22), (-0.22, 0.22),
        (0.22, -0.22), (-0.22, -0.22),
        (0.30, 0.05), (-0.30, 0.05),
    ]

    for idx, (cx, cy, count, min_d) in enumerate(clusters):
        odx, ody = offsets[idx % len(offsets)]
        tx = cx + w * odx
        ty = cy + h * ody

        tx = np.clip(tx, xl + w * 0.05, xr - w * 0.05)
        ty = np.clip(ty, yb + h * 0.05, yt - h * 0.05)

        label = f"\u00d8 {min_d:.2f} mm"

        ax.annotate(
            label,
            xy=(cx, cy),
            xytext=(tx, ty),
            fontsize=6.5,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.3", fc=ANNOT_BOX_BG,
                      ec=ANNOT_BOX_ED, lw=0.8, alpha=0.92),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#cc2222",
                lw=1.0,
                connectionstyle="arc3,rad=0.15",
            ),
            zorder=20,
        )

        ax.plot(cx, cy, "o", color="#cc2222", markersize=3,
                markeredgecolor="#880000", markeredgewidth=0.5, zorder=21)


# -- main annotated report -----------------------------------------------------

def generate_annotated_report(mesh, eff_diam, threshold, base_path: str,
                              progress_each=None):
    """Produce a 2x2 grid of annotated orthographic views saved as a PNG.

    ``progress_each`` is an optional callable invoked once per rendered view,
    used by the CLI to drive a progress bar without coupling to ``click``.
    """
    fig = plt.figure(figsize=(16, 12), facecolor=PANEL_BG)
    fig.patch.set_facecolor(PANEL_BG)

    narrow_count = int((eff_diam < threshold).sum())
    finite = eff_diam[np.isfinite(eff_diam)]
    min_d = float(finite.min()) if len(finite) else 0.0
    title = (f"ThinSkin Narrow Region Analysis  -  threshold: \u00d8 {threshold:.2f} mm  "
             f"|  {narrow_count:,} flagged vertices  |  min \u00d8 {min_d:.3f} mm")
    fig.suptitle(title, fontsize=11, fontweight="bold", color="#223344", y=0.97)

    axes_positions = [
        (0.02, 0.50, 0.46, 0.44),
        (0.52, 0.50, 0.46, 0.44),
        (0.02, 0.04, 0.46, 0.44),
        (0.52, 0.04, 0.46, 0.44),
    ]

    for view, pos in zip(VIEWS, axes_positions):
        ax = fig.add_axes(pos)
        _render_view(ax, mesh, eff_diam, threshold, view)
        if progress_each is not None:
            progress_each()

    legend_ax = fig.add_axes([0.02, 0.945, 0.96, 0.03])
    legend_ax.set_axis_off()
    legend_ax.set_facecolor(PANEL_BG)

    handles = [
        mpatches.Patch(color=MESH_OK, label=f"OK  (\u00d8 \u2265 {threshold:.2f} mm)"),
        mpatches.Patch(color=MESH_NARROW, label=f"NARROW  (\u00d8 < {threshold:.2f} mm)"),
    ]
    legend_ax.legend(handles=handles, loc="center", ncol=2,
                     fontsize=8, frameon=True,
                     facecolor=ANNOT_BOX_BG, edgecolor=ANNOT_BOX_ED)

    png_path = base_path.replace(".stl", "_annotated_views.png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight",
                facecolor=PANEL_BG, edgecolor="none")
    plt.close(fig)
    return png_path
