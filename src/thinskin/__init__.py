"""ThinSkin - identify thin (narrow) regions in STL meshes."""

from __future__ import annotations

__version__ = "0.1.0"

from .core import (
    AnalysisResult,
    compute_effective_diameter,
    diameter_breakdown,
    estimate_curvature_radius,
    estimate_thickness_raycasting,
    export_coloured_obj,
    load_mesh,
)
from .report import generate_annotated_report

__all__ = [
    "__version__",
    "AnalysisResult",
    "compute_effective_diameter",
    "diameter_breakdown",
    "estimate_curvature_radius",
    "estimate_thickness_raycasting",
    "export_coloured_obj",
    "load_mesh",
    "generate_annotated_report",
]
