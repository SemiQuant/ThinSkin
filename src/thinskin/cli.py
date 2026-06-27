"""Command-line interface for ThinSkin (built on click)."""

from __future__ import annotations

import os

import click
import numpy as np

from . import __version__
from .core import (
    AnalysisResult,
    compute_effective_diameter,
    diameter_breakdown,
    export_coloured_obj,
    load_mesh,
)
from .report import generate_annotated_report


# -- small table helper --------------------------------------------------------

def _render_table(rows, headers=None, aligns=None):
    """Render a simple, dependency-free aligned text table as a string."""
    cols = list(zip(*([headers] + rows))) if headers else list(zip(*rows))
    widths = [max(len(str(c)) for c in col) for col in cols]
    aligns = aligns or [">"] * len(widths)

    def fmt_row(cells):
        return "  ".join(
            f"{str(c):{a}{w}}" for c, w, a in zip(cells, widths, aligns)
        )

    lines = []
    if headers:
        lines.append(fmt_row(headers))
        lines.append("  ".join("-" * w for w in widths))
    for r in rows:
        lines.append(fmt_row(r))
    return "\n".join("  " + ln for ln in lines)


def _echo_table(rows, headers=None, aligns=None):
    click.echo(_render_table(rows, headers=headers, aligns=aligns))


# -- analysis orchestration ----------------------------------------------------

def run_analysis(input_path: str, diameter_threshold: float,
                 output_path: str) -> AnalysisResult:
    """Run the full pipeline, emitting click progress/table output."""
    click.echo()
    click.secho("=" * 60, fg="cyan")
    click.secho("  ThinSkin - STL Narrow Region Analyser", fg="cyan", bold=True)
    click.secho("=" * 60, fg="cyan")
    _echo_table(
        [["Input", input_path], ["Threshold", f"\u00d8 {diameter_threshold} mm"]],
        aligns=["<", "<"],
    )

    with click.progressbar(length=1, label="Loading mesh        ") as bar:
        mesh = load_mesh(input_path)
        bar.update(1)

    click.echo()
    click.secho("  Mesh info", bold=True)
    bbox = mesh.bounding_box.extents
    _echo_table(
        [
            ["Vertices", f"{len(mesh.vertices):,}"],
            ["Faces", f"{len(mesh.faces):,}"],
            ["Bbox (mm)", f"{bbox[0]:.2f} x {bbox[1]:.2f} x {bbox[2]:.2f}"],
            ["Watertight", str(mesh.is_watertight)],
        ],
        aligns=["<", "<"],
    )
    click.echo()

    with click.progressbar(length=2, label="Estimating thickness") as bar:
        from .core import estimate_thickness_raycasting, estimate_curvature_radius
        thickness = estimate_thickness_raycasting(mesh)
        bar.update(1)
        curv_radius = estimate_curvature_radius(mesh)
        bar.update(1)
    eff_diam = np.minimum(thickness, 2.0 * curv_radius)

    narrow_mask = eff_diam < diameter_threshold
    n_narrow = int(narrow_mask.sum())
    pct = 100.0 * n_narrow / len(mesh.vertices)
    finite_vals = eff_diam[np.isfinite(eff_diam)]

    result = AnalysisResult(
        mesh=mesh, eff_diam=eff_diam, thickness=thickness,
        curv_radius=curv_radius, threshold=diameter_threshold,
        narrow_mask=narrow_mask, n_narrow=n_narrow, pct_narrow=pct,
    )

    click.echo()
    click.secho("  Results", bold=True)
    res_rows = [["Flagged vertices", f"{n_narrow:,} ({pct:.1f}%)"]]
    if finite_vals.size:
        res_rows += [
            ["Min \u00d8", f"{finite_vals.min():.3f} mm"],
            ["Mean \u00d8", f"{finite_vals.mean():.3f} mm"],
            ["Max \u00d8", f"{finite_vals.max():.3f} mm"],
        ]
    _echo_table(res_rows, aligns=["<", "<"])

    # -- STL / OBJ export ------------------------------------------------------
    if n_narrow == 0:
        click.echo()
        click.secho(f"  \u2713 No regions below {diameter_threshold} mm found.",
                    fg="green")
    else:
        face_flags = narrow_mask[mesh.faces]
        narrow_faces = np.where(face_flags.all(axis=1))[0]
        if len(narrow_faces) == 0:
            narrow_faces = np.where(face_flags.any(axis=1))[0]
        highlight = mesh.submesh([narrow_faces], append=True)
        highlight.export(output_path)
        result.stl_path = output_path
        result.written.append(output_path)

        obj_path = output_path.replace(".stl", "_coloured.obj")
        export_coloured_obj(mesh, eff_diam, diameter_threshold, obj_path)
        result.obj_path = obj_path
        result.written.append(obj_path)

        click.echo()
        click.secho(
            f"  \u2713 Highlight STL \u2192 {output_path}  "
            f"({len(narrow_faces):,} faces)", fg="green")
        click.secho(f"  \u2713 Colour OBJ    \u2192 {obj_path}", fg="green")

    # -- annotated PNG ---------------------------------------------------------
    click.echo()
    with click.progressbar(length=4, label="Rendering views     ") as bar:
        png_path = generate_annotated_report(
            mesh, eff_diam, diameter_threshold, output_path,
            progress_each=lambda: bar.update(1),
        )
    result.png_path = png_path
    result.written.append(png_path)
    click.secho(f"  \u2713 Annotated PNG \u2192 {png_path}", fg="green")

    # -- diameter histogram ----------------------------------------------------
    rows = diameter_breakdown(eff_diam, diameter_threshold)
    if rows:
        click.echo()
        click.secho("  Diameter distribution (mm)", bold=True)
        total = max(1, int(np.isfinite(eff_diam).sum()))
        table_rows = []
        for lbl, count, is_narrow in rows:
            bar_len = min(40, count // max(1, total // 40)) if total else 0
            bar_str = "\u2588" * bar_len
            marker = " <- NARROW" if is_narrow else ""
            table_rows.append([f"{lbl} mm", f"{count:,}", bar_str + marker])
        _echo_table(table_rows, headers=["range", "count", "histogram"],
                    aligns=[">", ">", "<"])

    click.echo()
    click.secho("=" * 60, fg="cyan")
    click.echo()
    return result


# -- click entry point ---------------------------------------------------------

@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("input_stl", type=click.Path(exists=True, dir_okay=False))
@click.option("--diameter", "-d", "diameter", type=float, default=2.0,
              show_default=True,
              help="Minimum diameter threshold in mm.")
@click.option("--output", "-o", "output", type=click.Path(dir_okay=False),
              default=None,
              help="Output STL path (default: <input>_narrow.stl).")
@click.version_option(__version__, "-V", "--version", prog_name="thinskin")
def main(input_stl, diameter, output):
    """Analyse an STL and highlight regions thinner than a given diameter.

    \b
    Outputs:
      *_narrow.stl           Mesh of only the flagged faces
      *_narrow_coloured.obj  Full mesh with red=narrow / green=OK colours
      *_annotated_views.png  CAD-style multi-view annotated report
    """
    if output is None:
        for ext in (".stl", ".STL"):
            if input_stl.endswith(ext):
                output = input_stl[: -len(ext)] + "_narrow.stl"
                break
        else:
            output = input_stl + "_narrow.stl"
    if os.path.abspath(output) == os.path.abspath(input_stl):
        output = input_stl + "_narrow.stl"

    try:
        run_analysis(input_stl, diameter, output)
    except RuntimeError as e:
        raise click.ClickException(str(e))


if __name__ == "__main__":
    main()
