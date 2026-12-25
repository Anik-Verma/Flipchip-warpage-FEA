"""Run the 3D CalculiX bi-material strip benchmark across three mesh levels."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.mesh_strip import (
    SILICON_PROPS,
    STRIP_LEVELS,
    SUBSTRATE_PROPS,
    build_strip_mesh,
    write_strip_inp,
)
from src.run_ccx import parse_frd_displacements, run_ccx
from src.timoshenko import curvature

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "work" / "strip"
RESULTS_CSV = ROOT / "results" / "benchmark.csv"


def fit_bottom_centerline_curvature(
    nodes: dict[int, np.ndarray],
    displacements: dict[int, np.ndarray],
    x_max: float = 7.0,
    tol: float = 1e-6,
) -> float:
    """Fit uz = a + c * x^2 along y = 0, z = 0 for 0 <= x <= x_max and return 2c."""
    xs: list[float] = []
    uzs: list[float] = []
    for nid, coord in nodes.items():
        if abs(coord[1]) < tol and abs(coord[2]) < tol and -tol <= coord[0] <= x_max + tol:
            xs.append(float(coord[0]))
            uzs.append(float(displacements[nid][2]))

    if len(xs) < 3:
        raise RuntimeError(f"Too few nodes ({len(xs)}) on centerline y=0, z=0, x<={x_max}")

    x_arr = np.asarray(xs, dtype=np.float64)
    uz_arr = np.asarray(uzs, dtype=np.float64)
    design = np.column_stack([np.ones_like(x_arr), x_arr**2])
    (_a, c), *_ = np.linalg.lstsq(design, uz_arr, rcond=None)
    return 2.0 * float(c)


def run_benchmark_level(
    level: str,
    nx: int,
    ny: int,
    nz_per_layer: int,
    t_initial: float = 165.0,
    t_final: float = 25.0,
) -> dict[str, object]:
    """Mesh, solve, and post-process one strip refinement level."""
    mesh = build_strip_mesh(nx=nx, ny=ny, nz_per_layer=nz_per_layer)
    case_dir = WORK_DIR / level
    inp_path = case_dir / "strip.inp"
    write_strip_inp(mesh, inp_path, t_initial=t_initial, t_final=t_final)

    solve_time = run_ccx(inp_path, omp_num_threads=4, require_frd=True)
    disp = parse_frd_displacements(case_dir / "strip.frd")
    fea_k = fit_bottom_centerline_curvature(mesh.nodes, disp, x_max=7.0)

    # Layer 1 = silicon, Layer 2 = substrate -> negative curvature on cool-down.
    ana_k = curvature(
        0.5,
        SILICON_PROPS["E"],
        SILICON_PROPS["alpha"],
        0.8,
        SUBSTRATE_PROPS["E"],
        SUBSTRATE_PROPS["alpha"],
        t_final - t_initial,
    )
    error_pct = 100.0 * (fea_k - ana_k) / abs(ana_k)
    return {
        "level": level,
        "elements": mesh.num_elements,
        "nodes": mesh.num_nodes,
        "fea_curvature": fea_k,
        "analytical_curvature": ana_k,
        "error_pct": error_pct,
        "solve_time_s": solve_time,
    }


def main() -> None:
    rows: list[dict[str, object]] = []
    for level in ("coarse", "medium", "fine"):
        nx, ny, nz = STRIP_LEVELS[level]
        row = run_benchmark_level(level, nx, ny, nz)
        rows.append(row)
        print(
            f"{level:6s} | elems={row['elements']:5d} | nodes={row['nodes']:6d} | "
            f"k_fea={row['fea_curvature']:+.8f} | k_ana={row['analytical_curvature']:+.8f} | "
            f"err={row['error_pct']:+.4f}% | t={row['solve_time_s']:.2f}s"
        )

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "level",
                "elements",
                "nodes",
                "fea_curvature",
                "analytical_curvature",
                "error_pct",
                "solve_time_s",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "level": r["level"],
                "elements": r["elements"],
                "nodes": r["nodes"],
                "fea_curvature": f"{r['fea_curvature']:.8e}",
                "analytical_curvature": f"{r['analytical_curvature']:.8e}",
                "error_pct": f"{r['error_pct']:.4f}",
                "solve_time_s": f"{r['solve_time_s']:.3f}",
            })

    k_med = float(rows[1]["fea_curvature"])
    k_fine = float(rows[2]["fea_curvature"])
    fine_err_pct = abs(float(rows[2]["error_pct"]))
    rel_change = 100.0 * abs(k_fine - k_med) / abs(k_fine)
    print(f"Medium -> fine curvature change: {rel_change:.4f}%")

    if k_fine >= 0.0:
        raise RuntimeError(f"Strip benchmark FAIL: fine-mesh curvature must be negative, got {k_fine}")
    if fine_err_pct >= 2.0:
        raise RuntimeError(
            f"Strip benchmark FAIL: fine-mesh curvature error {fine_err_pct:.4f}% >= 2.0%"
        )
    if rel_change >= 0.5:
        raise RuntimeError(
            f"Strip benchmark FAIL: medium->fine curvature change {rel_change:.4f}% >= 0.5%"
        )


if __name__ == "__main__":
    main()
