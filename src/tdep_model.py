"""Temperature-dependent underfill via incremental superposition."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv

from src.mesh_package import (
    PACKAGE_LEVELS,
    PACKAGE_MATERIALS,
    PackageGeometry,
    PackageMeshSpec,
    build_package_mesh,
    write_package_inp,
)
from src.mesh_strip import MeshData, format_elset_c3d20r, format_nset
from src.package_model import compute_warpages
from src.run_ccx import (
    parse_dat_strains,
    parse_dat_stresses,
    parse_frd_displacements,
    run_ccx,
)

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "work" / "package_3b"
STEP3A_CSV = ROOT / "results" / "warpage.csv"
RESULTS_CSV = ROOT / "results" / "warpage_tdep.csv"
CONTOUR_PNG = ROOT / "results" / "uz_contour_tdep.png"
FINE_NPZ = WORK_DIR / "fine_tdep_results.npz"


@dataclass(frozen=True)
class ThermalInterval:
    """Single linear-elastic temperature interval with constant properties."""

    name: str
    t_start: float
    t_end: float
    uf_E: float
    uf_nu: float
    uf_alpha: float


# Default two-interval cool-down schedule (assumed underfill properties around Tg = 120 C)
TDEP_INTERVALS: tuple[ThermalInterval, ...] = (
    ThermalInterval("above_tg", 165.0, 120.0, uf_E=300.0, uf_nu=0.33, uf_alpha=100.0e-6),
    ThermalInterval("below_tg", 120.0, 25.0, uf_E=9000.0, uf_nu=0.33, uf_alpha=30.0e-6),
)

# Cold-only two-interval schedule (must reproduce constant-property solve)
CONSTANT_TWO_INTERVALS: tuple[ThermalInterval, ...] = (
    ThermalInterval("const_1", 165.0, 120.0, uf_E=9000.0, uf_nu=0.33, uf_alpha=30.0e-6),
    ThermalInterval("const_2", 120.0, 25.0, uf_E=9000.0, uf_nu=0.33, uf_alpha=30.0e-6),
)

# Split schedule (120 -> 25 split into two intervals; must match TDEP_INTERVALS)
SPLIT_THREE_INTERVALS: tuple[ThermalInterval, ...] = (
    ThermalInterval("above_tg", 165.0, 120.0, uf_E=300.0, uf_nu=0.33, uf_alpha=100.0e-6),
    ThermalInterval("below_tg_a", 120.0, 72.5, uf_E=9000.0, uf_nu=0.33, uf_alpha=30.0e-6),
    ThermalInterval("below_tg_b", 72.5, 25.0, uf_E=9000.0, uf_nu=0.33, uf_alpha=30.0e-6),
)


def make_interval_materials(interval: ThermalInterval) -> dict[str, dict[str, float]]:
    """Build material property dict for one temperature interval."""
    return {
        "SUBSTRATE": dict(PACKAGE_MATERIALS["SUBSTRATE"]),
        "SILICON": dict(PACKAGE_MATERIALS["SILICON"]),
        "UNDERFILL": {
            "E": interval.uf_E,
            "nu": interval.uf_nu,
            "alpha": interval.uf_alpha,
        },
    }


def _single_cube_c3d20r() -> tuple[dict[int, np.ndarray], list[int]]:
    """Return node dict and connectivity for a 1x1x1 C3D20R unit cube in CCX order."""
    # Corners (0..7)
    coords = {
        1: np.array([0.0, 0.0, 0.0]),
        2: np.array([1.0, 0.0, 0.0]),
        3: np.array([1.0, 1.0, 0.0]),
        4: np.array([0.0, 1.0, 0.0]),
        5: np.array([0.0, 0.0, 1.0]),
        6: np.array([1.0, 0.0, 1.0]),
        7: np.array([1.0, 1.0, 1.0]),
        8: np.array([0.0, 1.0, 1.0]),
        # Bottom mid-sides (8..11)
        9: np.array([0.5, 0.0, 0.0]),
        10: np.array([1.0, 0.5, 0.0]),
        11: np.array([0.5, 1.0, 0.0]),
        12: np.array([0.0, 0.5, 0.0]),
        # Top mid-sides (12..15)
        13: np.array([0.5, 0.0, 1.0]),
        14: np.array([1.0, 0.5, 1.0]),
        15: np.array([0.5, 1.0, 1.0]),
        16: np.array([0.0, 0.5, 1.0]),
        # Vertical mid-sides (16..19)
        17: np.array([0.0, 0.0, 0.5]),
        18: np.array([1.0, 0.0, 0.5]),
        19: np.array([1.0, 1.0, 0.5]),
        20: np.array([0.0, 1.0, 0.5]),
    }
    conn = list(range(1, 21))
    return coords, conn


def run_single_element_checks(
    workdir: Path = WORK_DIR / "single_element",
    intervals: tuple[ThermalInterval, ...] = TDEP_INTERVALS,
) -> dict[str, object]:
    """Run free-expansion strain and fully-constrained stress checks on one C3D20R cube."""
    nodes, conn = _single_cube_c3d20r()
    tol = 1e-9
    x0 = [n for n, c in nodes.items() if abs(c[0]) < tol]
    y0 = [n for n, c in nodes.items() if abs(c[1]) < tol]
    z0 = [n for n, c in nodes.items() if abs(c[2]) < tol]

    def _solve_one(mode: str, iv: ThermalInterval) -> tuple[list[str], np.ndarray]:
        case_dir = workdir / f"{mode}_{iv.name}"
        inp_path = case_dir / "cube.inp"
        lines = [
            "*HEADING",
            f"Single C3D20R underfill check ({mode}, {iv.name})",
            "*NODE",
        ]
        for nid in sorted(nodes):
            x, y, z = nodes[nid]
            lines.append(f"{nid}, {x:.12g}, {y:.12g}, {z:.12g}")
        lines.extend(format_elset_c3d20r("CUBE", [(1, conn)]))
        lines.extend(format_nset("NALL", nodes.keys()))
        lines.extend(format_nset("NX0", x0))
        lines.extend(format_nset("NY0", y0))
        lines.extend(format_nset("NZ0", z0))
        lines.extend([
            "*SOLID SECTION, ELSET=CUBE, MATERIAL=UNDERFILL",
            "*MATERIAL, NAME=UNDERFILL",
            "*ELASTIC",
            f"{iv.uf_E:.12g}, {iv.uf_nu:.12g}",
            f"*EXPANSION, ZERO={iv.t_start:.12g}",
            f"{iv.uf_alpha:.12g}",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
            f"NALL, {iv.t_start:.12g}",
            "*STEP",
            "*STATIC",
            "*BOUNDARY",
        ])
        if mode == "free":
            lines.extend(["NX0, 1, 1, 0.0", "NY0, 2, 2, 0.0", "NZ0, 3, 3, 0.0"])
        elif mode == "fixed":
            lines.extend(["NALL, 1, 3, 0.0"])
        else:
            raise ValueError(f"Unknown mode: {mode}")

        lines.extend([
            "*TEMPERATURE",
            f"NALL, {iv.t_end:.12g}",
            "*EL PRINT, ELSET=CUBE",
            "S" if mode == "fixed" else "E",
            "*END STEP",
        ])
        inp_path.parent.mkdir(parents=True, exist_ok=True)
        inp_path.write_text("\n".join(lines) + "\n", encoding="ascii")
        run_ccx(inp_path, omp_num_threads=1, require_frd=False, require_dat=True)
        dat_path = case_dir / "cube.dat"
        if mode == "free":
            hdr, data = parse_dat_strains(dat_path)
        else:
            hdr, data = parse_dat_stresses(dat_path)
        # Average across the 8 integration points (all identical on a uniform cube)
        arr = np.mean(list(data.values()), axis=0)
        return hdr, arr

    free_hdr: list[str] | None = None
    free_sum: np.ndarray | None = None
    fixed_hdr: list[str] | None = None
    fixed_sum: np.ndarray | None = None

    for iv in intervals:
        fh, fa = _solve_one("free", iv)
        sh, sa = _solve_one("fixed", iv)
        if free_sum is None:
            free_hdr = fh
            free_sum = fa.copy()
        else:
            assert fh == free_hdr
            free_sum += fa
        if fixed_sum is None:
            fixed_hdr = sh
            fixed_sum = sa.copy()
        else:
            assert sh == fixed_hdr
            fixed_sum += sa

    assert free_hdr is not None and free_sum is not None
    assert fixed_hdr is not None and fixed_sum is not None

    strain_map = dict(zip(free_hdr, free_sum))
    stress_map = dict(zip(fixed_hdr, fixed_sum))
    return {
        "strain_header": free_hdr,
        "strain": strain_map,
        "stress_header": fixed_hdr,
        "stress": stress_map,
    }


def run_superposition_case(
    case_name: str,
    mesh: MeshData,
    intervals: tuple[ThermalInterval, ...],
    workdir: Path,
    geom: PackageGeometry | None = None,
    output_el_stress: bool = False,
    stress_elset: str = "UNDERFILL",
    omp_num_threads: int = 4,
) -> tuple[
    dict[int, np.ndarray],
    list[str] | None,
    dict[tuple[int, int], np.ndarray] | None,
    float,
]:
    """Run one linear static solve per interval and superpose displacements & stresses."""
    sum_disp: dict[int, np.ndarray] | None = None
    stress_header: list[str] | None = None
    sum_stress: dict[tuple[int, int], np.ndarray] | None = None
    total_time = 0.0

    for iv in intervals:
        iv_dir = workdir / case_name / iv.name
        inp_path = iv_dir / "package.inp"
        mats = make_interval_materials(iv)
        write_package_inp(
            mesh,
            inp_path,
            t_initial=iv.t_start,
            t_final=iv.t_end,
            materials=mats,
            output_el_stress=output_el_stress,
            stress_elset=stress_elset,
            write_frd=True,
        )
        t_iv = run_ccx(
            inp_path,
            omp_num_threads=omp_num_threads,
            require_frd=True,
            require_dat=output_el_stress,
        )
        total_time += t_iv

        disp_iv = parse_frd_displacements(iv_dir / "package.frd")
        if sum_disp is None:
            sum_disp = {nid: val.copy() for nid, val in disp_iv.items()}
        else:
            for nid, val in disp_iv.items():
                sum_disp[nid] += val

        if output_el_stress:
            hdr_iv, stress_iv = parse_dat_stresses(iv_dir / "package.dat")
            if sum_stress is None:
                stress_header = hdr_iv
                sum_stress = {k: v.copy() for k, v in stress_iv.items()}
            else:
                if hdr_iv != stress_header:
                    raise RuntimeError(
                        f"Stress header mismatch across intervals: {hdr_iv} vs {stress_header}"
                    )
                for k, v in stress_iv.items():
                    sum_stress[k] += v

    assert sum_disp is not None
    return sum_disp, stress_header, sum_stress, total_time


def save_superposed_npz(
    path: Path,
    mesh: MeshData,
    disp: dict[int, np.ndarray],
    stress_header: list[str] | None,
    stresses: dict[tuple[int, int], np.ndarray] | None,
) -> None:
    """Save summed nodal displacements and integration-point stresses to .npz."""
    nids = np.array(sorted(disp), dtype=np.int64)
    disp_arr = np.array([disp[int(n)] for n in nids], dtype=np.float64)
    coords_arr = np.array([mesh.nodes[int(n)] for n in nids], dtype=np.float64)

    payload: dict[str, np.ndarray] = {
        "node_ids": nids,
        "node_coords": coords_arr,
        "displacements": disp_arr,
    }
    if stress_header is not None and stresses is not None:
        keys = sorted(stresses)
        payload["stress_header"] = np.array(stress_header, dtype=str)
        payload["stress_elem_ids"] = np.array([k[0] for k in keys], dtype=np.int64)
        payload["stress_int_pts"] = np.array([k[1] for k in keys], dtype=np.int64)
        payload["stresses"] = np.array([stresses[k] for k in keys], dtype=np.float64)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def plot_uz_contour_clean(
    mesh: MeshData,
    displacements: dict[int, np.ndarray],
    out_path: Path,
    title: str,
    scale: float = 20.0,
) -> None:
    """Render an off-screen PyVista uz contour plot with non-overlapping title & colorbar."""
    sorted_nids = sorted(mesh.nodes)
    nid_to_idx = {nid: i for i, nid in enumerate(sorted_nids)}

    base_pts = np.array([mesh.nodes[nid] for nid in sorted_nids], dtype=np.float64)
    disp_arr = np.array([displacements[nid] for nid in sorted_nids], dtype=np.float64)
    def_pts = base_pts + scale * disp_arr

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
    grid.point_data["uz_um"] = disp_arr[:, 2] * 1000.0
    surface = grid.extract_surface(algorithm="dataset_surface")

    plotter = pv.Plotter(off_screen=True, window_size=(1280, 900))
    plotter.set_background("white")
    plotter.add_mesh(
        surface,
        scalars="uz_um",
        cmap="coolwarm",
        show_edges=False,
        scalar_bar_args={
            "title": "uz (um)\n",
            "vertical": True,
            "position_x": 0.85,
            "position_y": 0.14,
            "height": 0.62,
            "width": 0.035,
            "title_font_size": 16,
            "label_font_size": 14,
            "n_labels": 5,
            "fmt": "%.1f",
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


def _read_step3a_fine() -> tuple[float, float]:
    with STEP3A_CSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["level"] == "fine":
                return float(row["package_warpage_mm"]), float(row["die_warpage_mm"])
    raise RuntimeError(f"Fine-mesh row not found in {STEP3A_CSV}")


def main() -> None:
    print("=== Single-element checks (C3D20R cube) ===")
    se = run_single_element_checks()
    print("Free expansion strain header:", se["strain_header"])
    for comp in ("exx", "eyy", "ezz"):
        val = se["strain"][comp]
        err = abs(val - (-0.00735)) / 0.00735 * 100.0
        print(f"  {comp} = {val:+.7f} (expected -0.00735, err {err:.4f}%)")
        if abs(val - (-0.00735)) / 0.00735 > 0.005:
            raise RuntimeError(f"Single-element free strain check failed for {comp}: {val}")

    print("Fixed-node stress header:", se["stress_header"])
    for comp in ("sxx", "syy", "szz"):
        val = se["stress"][comp]
        err = abs(val - 79.41) / 79.41 * 100.0
        print(f"  {comp} = {val:+.4f} MPa (expected +79.41 MPa, err {err:.4f}%)")
        if abs(val - 79.41) / 79.41 > 0.005:
            raise RuntimeError(f"Single-element fixed stress check failed for {comp}: {val}")

    geom = PackageGeometry()
    med_mesh = build_package_mesh(PACKAGE_LEVELS["medium"], geom=geom)
    fine_mesh = build_package_mesh(PACKAGE_LEVELS["fine"], geom=geom)

    print("\n=== Package verification runs ===")
    # 1. Constant properties in two intervals vs constant-property fine mesh
    d_const_f, _, _, _ = run_superposition_case(
        "fine_const_2iv", fine_mesh, CONSTANT_TWO_INTERVALS, WORK_DIR, geom=geom
    )
    pkg_cf, die_cf = compute_warpages(fine_mesh, d_const_f, geom=geom)
    pkg_3a, die_3a = _read_step3a_fine()
    err_pkg_3a = abs(pkg_cf - pkg_3a) / abs(pkg_3a) * 100.0
    err_die_3a = abs(die_cf - die_3a) / abs(die_3a) * 100.0
    print(
        f"Cold 2-interval vs constant fine: pkg err={err_pkg_3a:.5f}%, die err={err_die_3a:.5f}%"
    )
    if err_pkg_3a >= 0.01 or err_die_3a >= 0.01:
        raise RuntimeError(
            f"Temperature-dependent model FAIL: cold 2-interval vs constant fine exceeded 0.01% "
            f"(pkg={err_pkg_3a:.5f}%, die={err_die_3a:.5f}%)"
        )

    # 2. Temperature-dependent on medium and fine
    d_tdep_m, _, _, t_m = run_superposition_case(
        "medium_tdep", med_mesh, TDEP_INTERVALS, WORK_DIR, geom=geom
    )
    pkg_tm, die_tm = compute_warpages(med_mesh, d_tdep_m, geom=geom)

    # Also run 3-interval split check on medium
    d_split_m, _, _, _ = run_superposition_case(
        "medium_split_3iv", med_mesh, SPLIT_THREE_INTERVALS, WORK_DIR, geom=geom
    )
    pkg_sm, die_sm = compute_warpages(med_mesh, d_split_m, geom=geom)
    split_err_pkg = abs(pkg_sm - pkg_tm) / abs(pkg_tm) * 100.0
    split_err_die = abs(die_sm - die_tm) / abs(die_tm) * 100.0
    print(
        f"Split 120->25 check (medium): pkg diff={split_err_pkg:.5f}%, die diff={split_err_die:.5f}%"
    )
    if split_err_pkg >= 0.01 or split_err_die >= 0.01:
        raise RuntimeError(
            f"Temperature-dependent model FAIL: medium split 120->25 check exceeded 0.01% "
            f"(pkg={split_err_pkg:.5f}%, die={split_err_die:.5f}%)"
        )

    # Fine temperature-dependent with stress output saved to disk for later reference
    d_tdep_f, hdr_f, stress_f, t_f = run_superposition_case(
        "fine_tdep",
        fine_mesh,
        TDEP_INTERVALS,
        WORK_DIR,
        geom=geom,
        output_el_stress=True,
        stress_elset="UNDERFILL",
    )
    pkg_tf, die_tf = compute_warpages(fine_mesh, d_tdep_f, geom=geom)
    save_superposed_npz(FINE_NPZ, fine_mesh, d_tdep_f, hdr_f, stress_f)

    # Also compute split check on fine
    d_split_f, _, _, _ = run_superposition_case(
        "fine_split_3iv", fine_mesh, SPLIT_THREE_INTERVALS, WORK_DIR, geom=geom
    )
    pkg_sf, die_sf = compute_warpages(fine_mesh, d_split_f, geom=geom)
    split_err_pkg_f = abs(pkg_sf - pkg_tf) / abs(pkg_tf) * 100.0
    split_err_die_f = abs(die_sf - die_tf) / abs(die_tf) * 100.0
    print(
        f"Split 120->25 check (fine):   pkg diff={split_err_pkg_f:.5f}%, die diff={split_err_die_f:.5f}%"
    )
    if split_err_pkg_f >= 0.01 or split_err_die_f >= 0.01:
        raise RuntimeError(
            f"Temperature-dependent model FAIL: fine split 120->25 check exceeded 0.01% "
            f"(pkg={split_err_pkg_f:.5f}%, die={split_err_die_f:.5f}%)"
        )

    # Constant medium from constant-property CSV for completeness
    with STEP3A_CSV.open("r", encoding="utf-8") as fh:
        rows_3a = {r["level"]: r for r in csv.DictReader(fh)}

    med_to_fine_pkg = abs(pkg_tf - pkg_tm) / abs(pkg_tf) * 100.0
    med_to_fine_die = abs(die_tf - die_tm) / abs(die_tf) * 100.0
    print(
        f"\nT-dep medium: pkg={pkg_tm*1000:.3f} um, die={die_tm*1000:.3f} um (t={t_m:.2f}s)"
    )
    print(
        f"T-dep fine:   pkg={pkg_tf*1000:.3f} um, die={die_tf*1000:.3f} um (t={t_f:.2f}s)"
    )
    print(f"T-dep medium -> fine change: pkg={med_to_fine_pkg:.4f}%, die={med_to_fine_die:.4f}%")
    if med_to_fine_pkg >= 2.0 or med_to_fine_die >= 2.0:
        raise RuntimeError(
            f"Temperature-dependent model FAIL: medium->fine warpage change exceeded 2.0% "
            f"(pkg={med_to_fine_pkg:.4f}%, die={med_to_fine_die:.4f}%)"
        )

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case", "mesh", "package_warpage_mm", "die_warpage_mm"])
        writer.writerow([
            "constant",
            "medium",
            f"{float(rows_3a['medium']['package_warpage_mm']):.8e}",
            f"{float(rows_3a['medium']['die_warpage_mm']):.8e}",
        ])
        writer.writerow([
            "constant",
            "fine",
            f"{float(rows_3a['fine']['package_warpage_mm']):.8e}",
            f"{float(rows_3a['fine']['die_warpage_mm']):.8e}",
        ])
        writer.writerow([
            "temperature-dependent",
            "medium",
            f"{pkg_tm:.8e}",
            f"{die_tm:.8e}",
        ])
        writer.writerow([
            "temperature-dependent",
            "fine",
            f"{pkg_tf:.8e}",
            f"{die_tf:.8e}",
        ])

    plot_uz_contour_clean(
        fine_mesh,
        d_tdep_f,
        CONTOUR_PNG,
        title="Flip-Chip uz Displacement (T-Dependent Underfill, Fine Mesh)",
        scale=20.0,
    )
    print(f"Saved {RESULTS_CSV}, {CONTOUR_PNG}, and {FINE_NPZ}")


if __name__ == "__main__":
    main()
