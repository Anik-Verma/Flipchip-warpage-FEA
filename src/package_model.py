"""3D quarter-symmetry flip-chip warpage model (constant properties)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pyvista as pv

from src.mesh_package import (
    PACKAGE_LEVELS,
    PACKAGE_MATERIALS,
    PackageGeometry,
    build_package_mesh,
    write_package_inp,
)
from src.mesh_strip import MeshData
from src.run_ccx import parse_frd_displacements, run_ccx

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "work" / "package_3a"
RESULTS_CSV = ROOT / "results" / "warpage.csv"
CONTOUR_PNG = ROOT / "results" / "uz_contour.png"


def compute_warpages(
    mesh: MeshData,
    displacements: dict[int, np.ndarray],
    geom: PackageGeometry | None = None,
    tol: float = 1e-6,
) -> tuple[float, float]:
    """Compute (package_warpage, die_warpage) in mm from nodal displacements.

    - package_warpage = max(uz) - min(uz) over bottom face z = 0.
    - die_warpage = uz(0, 0, z_die_top) - uz(l_die, l_die, z_die_top), signed.
    """
    g = geom or PackageGeometry()
    z_top = g.z_die_top

    bot_uz = [
        float(displacements[nid][2])
        for nid, c in mesh.nodes.items()
        if abs(c[2]) < tol
    ]
    if not bot_uz:
        raise RuntimeError("No nodes found on bottom face z = 0")
    package_warpage = max(bot_uz) - min(bot_uz)

    center_candidates = [
        nid
        for nid, c in mesh.nodes.items()
        if abs(c[0]) < tol and abs(c[1]) < tol and abs(c[2] - z_top) < tol
    ]
    corner_candidates = [
        nid
        for nid, c in mesh.nodes.items()
        if abs(c[0] - g.l_die) < tol
        and abs(c[1] - g.l_die) < tol
        and abs(c[2] - z_top) < tol
    ]
    if len(center_candidates) != 1 or len(corner_candidates) != 1:
        raise RuntimeError(
            f"Expected 1 die-center and 1 die-corner node at z={z_top}; "
            f"found {len(center_candidates)} and {len(corner_candidates)}"
        )

    uz_center = float(displacements[center_candidates[0]][2])
    uz_corner = float(displacements[corner_candidates[0]][2])
    die_warpage = uz_center - uz_corner
    return package_warpage, die_warpage


def plot_uz_contour(
    mesh: MeshData,
    displacements: dict[int, np.ndarray],
    out_path: Path,
    title: str,
    scale: float = 20.0,
) -> None:
    """Render an off-screen PyVista contour plot of uz on the deformed hex mesh."""
    sorted_nids = sorted(mesh.nodes)
    nid_to_idx = {nid: i for i, nid in enumerate(sorted_nids)}

    base_pts = np.array([mesh.nodes[nid] for nid in sorted_nids], dtype=np.float64)
    disp_arr = np.array([displacements[nid] for nid in sorted_nids], dtype=np.float64)
    def_pts = base_pts + scale * disp_arr

    # Use VTK_HEXAHEDRON (type 12) with the 8 corner nodes (matching CalculiX corners 0..7)
    cells: list[int] = []
    celltypes: list[int] = []
    for elems in mesh.elsets.values():
        for _eid, conn in elems:
            cells.append(8)
            cells.extend(nid_to_idx[n] for n in conn[:8])
            celltypes.append(pv.CellType.HEXAHEDRON)

    grid = pv.UnstructuredGrid(
        np.asarray(cells, dtype=np.int64),
        np.asarray(celltypes, dtype=np.uint8),
        def_pts,
    )
    # Convert uz to micrometers for readability
    grid.point_data["uz (um)"] = disp_arr[:, 2] * 1000.0

    surface = grid.extract_surface(algorithm="dataset_surface")

    plotter = pv.Plotter(off_screen=True, window_size=(1200, 900))
    plotter.set_background("white")
    plotter.add_mesh(
        surface,
        scalars="uz (um)",
        cmap="coolwarm",
        show_edges=False,
        scalar_bar_args={
            "title": "uz (um)",
            "vertical": True,
            "position_x": 0.85,
            "position_y": 0.15,
            "height": 0.65,
            "width": 0.04,
            "title_font_size": 16,
            "label_font_size": 14,
            "color": "black",
        },
    )
    plotter.add_text(
        f"{title}\nDeformation scale: {scale:g}x",
        position="upper_left",
        font_size=14,
        color="black",
    )
    plotter.show_axes()
    plotter.camera_position = [(24.0, -22.0, 14.0), (4.5, 4.5, 0.5), (0.0, 0.0, 1.0)]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(out_path))
    plotter.close()


def run_level(
    level: str,
    geom: PackageGeometry | None = None,
    t_initial: float = 165.0,
    t_final: float = 25.0,
) -> tuple[dict[str, object], MeshData, dict[int, np.ndarray]]:
    spec = PACKAGE_LEVELS[level]
    mesh = build_package_mesh(spec, geom=geom)
    case_dir = WORK_DIR / level
    inp_path = case_dir / "package.inp"
    write_package_inp(
        mesh,
        inp_path,
        t_initial=t_initial,
        t_final=t_final,
        materials=PACKAGE_MATERIALS,
        write_frd=True,
    )
    solve_time = run_ccx(inp_path, omp_num_threads=4, require_frd=True)
    disp = parse_frd_displacements(case_dir / "package.frd")
    pkg_w, die_w = compute_warpages(mesh, disp, geom=geom)
    row = {
        "level": level,
        "elements": mesh.num_elements,
        "nodes": mesh.num_nodes,
        "package_warpage_mm": pkg_w,
        "die_warpage_mm": die_w,
        "solve_time_s": solve_time,
    }
    return row, mesh, disp


def main() -> None:
    rows: list[dict[str, object]] = []
    fine_mesh: MeshData | None = None
    fine_disp: dict[int, np.ndarray] | None = None

    for level in ("coarse", "medium", "fine"):
        row, mesh, disp = run_level(level)
        rows.append(row)
        print(
            f"{level:6s} | elems={row['elements']:6d} | nodes={row['nodes']:6d} | "
            f"pkg_w={row['package_warpage_mm']*1000:7.3f} um | "
            f"die_w={row['die_warpage_mm']*1000:7.3f} um | "
            f"t={row['solve_time_s']:.2f}s"
        )
        if level == "fine":
            fine_mesh = mesh
            fine_disp = disp

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "level",
                "elements",
                "nodes",
                "package_warpage_mm",
                "die_warpage_mm",
                "solve_time_s",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "level": r["level"],
                "elements": r["elements"],
                "nodes": r["nodes"],
                "package_warpage_mm": f"{r['package_warpage_mm']:.8e}",
                "die_warpage_mm": f"{r['die_warpage_mm']:.8e}",
                "solve_time_s": f"{r['solve_time_s']:.3f}",
            })

    pkg_chg = 100.0 * abs(rows[2]["package_warpage_mm"] - rows[1]["package_warpage_mm"]) / abs(rows[2]["package_warpage_mm"])
    die_chg = 100.0 * abs(rows[2]["die_warpage_mm"] - rows[1]["die_warpage_mm"]) / abs(rows[2]["die_warpage_mm"])
    print(f"Medium -> fine change: pkg={pkg_chg:.4f}%, die={die_chg:.4f}%")

    if fine_mesh is not None and fine_disp is not None:
        plot_uz_contour(
            fine_mesh,
            fine_disp,
            CONTOUR_PNG,
            title="Flip-Chip uz Displacement (Constant Properties, Fine Mesh)",
            scale=20.0,
        )
        print(f"Saved contour plot: {CONTOUR_PNG}")

    die_fine = float(rows[2]["die_warpage_mm"])
    if die_fine <= 0.0:
        raise RuntimeError(f"Package model FAIL: fine-mesh die warpage must be positive, got {die_fine}")
    if pkg_chg >= 2.0:
        raise RuntimeError(
            f"Package model FAIL: medium->fine package warpage change {pkg_chg:.4f}% >= 2.0%"
        )
    if die_chg >= 2.0:
        raise RuntimeError(
            f"Package model FAIL: medium->fine die warpage change {die_chg:.4f}% >= 2.0%"
        )


if __name__ == "__main__":
    main()
