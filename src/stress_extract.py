"""Volume-averaged corner peel and shear stress at the die-underfill interface."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.mesh_package import (
    STRESS_LEVELS,
    PackageGeometry,
    PackageMeshSpec,
    build_package_mesh,
)
from src.mesh_strip import MeshData, hex_signed_volume_corners
from src.package_model import compute_warpages
from src.tdep_model import TDEP_INTERVALS, ThermalInterval, run_superposition_case

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "work" / "stress_3c"
STEP3B_CSV = ROOT / "results" / "warpage_tdep.csv"
RESULTS_CSV = ROOT / "results" / "corner_stress.csv"
CONVERGENCE_PNG = ROOT / "results" / "stress_convergence.png"


def _component_indices(header: list[str]) -> dict[str, int]:
    """Map stress component names from the .dat header to array indices."""
    idx_map = {name.strip().lower(): i for i, name in enumerate(header)}
    required = ("szz", "sxz", "syz")
    for name in required:
        if name not in idx_map:
            raise KeyError(f"Required stress component {name!r} missing from header {header}")
    return idx_map


def extract_corner_stress_metrics(
    mesh: MeshData,
    stress_header: list[str],
    stresses: dict[tuple[int, int], np.ndarray],
    a: float,
    geom: PackageGeometry | None = None,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Compute volume-averaged corner peel/shear stresses and peak underfill szz.

    Averaging region (whole underfill elements only):
      x, y in [l_die - a, l_die], z in [t_sub + 0.5*t_uf, t_sub + t_uf].
    C3D20R uses 8 equal-weight integration points per box element.
    """
    g = geom or PackageGeometry()
    idx = _component_indices(stress_header)
    iz = idx["szz"]
    ixz = idx["sxz"]
    iyz = idx["syz"]

    x_lo = g.l_die - a
    x_hi = g.l_die
    y_lo = g.l_die - a
    y_hi = g.l_die
    z_lo = g.z_uf_mid
    z_hi = g.z_uf_top

    selected_vol = 0.0
    sum_szz_v = 0.0
    sum_txz_v = 0.0
    sum_tyz_v = 0.0
    peak_szz = -math.inf
    n_selected = 0

    for eid, conn in mesh.elsets["UNDERFILL"]:
        ip_vals = [stresses[(eid, ipt)] for ipt in range(1, 9)]
        for v in ip_vals:
            if float(v[iz]) > peak_szz:
                peak_szz = float(v[iz])

        coords = np.array([mesh.nodes[n] for n in conn[:8]])
        cmin = coords.min(axis=0)
        cmax = coords.max(axis=0)

        inside = (
            cmin[0] >= x_lo - tol
            and cmax[0] <= x_hi + tol
            and cmin[1] >= y_lo - tol
            and cmax[1] <= y_hi + tol
            and cmin[2] >= z_lo - tol
            and cmax[2] <= z_hi + tol
        )
        if not inside:
            continue

        vol = hex_signed_volume_corners(coords)
        if vol <= 0.0:
            raise RuntimeError(f"Non-positive volume {vol} for underfill element {eid}")
        mean_ip = np.mean(ip_vals, axis=0)
        sum_szz_v += float(mean_ip[iz]) * vol
        sum_txz_v += float(mean_ip[ixz]) * vol
        sum_tyz_v += float(mean_ip[iyz]) * vol
        selected_vol += vol
        n_selected += 1

    expected_vol = a * a * (0.5 * g.t_uf)
    if n_selected == 0 or not math.isclose(selected_vol, expected_vol, rel_tol=1e-6):
        raise RuntimeError(
            f"Averaging region (a={a}) is not composed of whole elements: "
            f"selected_vol={selected_vol:.8e}, expected={expected_vol:.8e}, n_elems={n_selected}"
        )

    szz = sum_szz_v / selected_vol
    txz = sum_txz_v / selected_vol
    tyz = sum_tyz_v / selected_vol
    shear = math.hypot(txz, tyz)
    return {
        "a": a,
        "n_elems": float(n_selected),
        "volume_mm3": selected_vol,
        "szz": szz,
        "txz": txz,
        "tyz": tyz,
        "shear_resultant": shear,
        "peak_szz": peak_szz,
    }


def compute_force_balance(
    mesh: MeshData,
    stress_header: list[str],
    stresses: dict[tuple[int, int], np.ndarray],
    geom: PackageGeometry | None = None,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Verify vertical equilibrium int_A szz dA ≈ 0 over the top underfill element layer.

    Normalizes the net vertical force by the sum of |szz| * dA over the same layer
    (dimensionless residual; should be close to zero for a free-edged package).
    """
    g = geom or PackageGeometry()
    idx = _component_indices(stress_header)
    iz = idx["szz"]

    # Pick the topmost element layer in the underfill
    z_max_layer_lo = max(
        float(np.array([mesh.nodes[n][2] for n in conn[:8]]).min())
        for _eid, conn in mesh.elsets["UNDERFILL"]
    )

    net_fz = 0.0
    abs_fz = 0.0
    total_area = 0.0

    for eid, conn in mesh.elsets["UNDERFILL"]:
        coords = np.array([mesh.nodes[n] for n in conn[:8]])
        zmin = float(coords[:, 2].min())
        if abs(zmin - z_max_layer_lo) > tol:
            continue
        dx = float(coords[:, 0].max() - coords[:, 0].min())
        dy = float(coords[:, 1].max() - coords[:, 1].min())
        area = dx * dy
        szz_mean = float(np.mean([stresses[(eid, ipt)][iz] for ipt in range(1, 9)]))
        net_fz += szz_mean * area
        abs_fz += abs(szz_mean) * area
        total_area += area

    expected_area = g.l_die * g.l_die
    if not math.isclose(total_area, expected_area, rel_tol=1e-6):
        raise RuntimeError(f"Top underfill layer area mismatch: {total_area} vs {expected_area}")

    rel_pct = 100.0 * abs(net_fz) / abs_fz if abs_fz > 0.0 else 0.0
    return {
        "net_fz_N": net_fz,
        "abs_fz_N": abs_fz,
        "rel_residual_pct": rel_pct,
    }


def run_stress_mesh(
    level: str,
    spec: PackageMeshSpec | None = None,
    geom: PackageGeometry | None = None,
    intervals: tuple[ThermalInterval, ...] = TDEP_INTERVALS,
    a_values: tuple[float, ...] = (0.2, 0.1),
    workdir: Path = WORK_DIR,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Build, solve, and extract corner stress metrics for one stress mesh level."""
    g = geom or PackageGeometry()
    mesh_spec = spec or STRESS_LEVELS[level]
    mesh = build_package_mesh(mesh_spec, geom=g)
    disp, hdr, stresses, solve_time = run_superposition_case(
        level,
        mesh,
        intervals,
        workdir,
        geom=g,
        output_el_stress=True,
        stress_elset="UNDERFILL",
    )
    assert hdr is not None and stresses is not None

    pkg_w, die_w = compute_warpages(mesh, disp, geom=g)
    fb = compute_force_balance(mesh, hdr, stresses, geom=g)

    rows: list[dict[str, object]] = []
    for a in a_values:
        m = extract_corner_stress_metrics(mesh, hdr, stresses, a=a, geom=g)
        rows.append({
            "mesh": level,
            "a": a,
            "elements": mesh.num_elements,
            "nodes": mesh.num_nodes,
            "szz": m["szz"],
            "txz": m["txz"],
            "tyz": m["tyz"],
            "shear_resultant": m["shear_resultant"],
            "peak_szz": m["peak_szz"],
            "package_warpage": pkg_w,
            "die_warpage": die_w,
            "force_balance_pct": fb["rel_residual_pct"],
            "solve_time_s": solve_time,
        })
    return rows, fb


def plot_stress_convergence(rows: list[dict[str, object]], out_path: Path) -> None:
    """Plot volume-averaged corner szz and peak integration-point szz vs mesh level."""
    levels: list[str] = []
    for r in rows:
        lvl = str(r["mesh"])
        if lvl not in levels:
            levels.append(lvl)

    x = np.arange(len(levels))
    avg_02 = [float(r["szz"]) for r in rows if math.isclose(float(r["a"]), 0.2)]
    avg_01 = [float(r["szz"]) for r in rows if math.isclose(float(r["a"]), 0.1)]
    peak = [float(r["peak_szz"]) for r in rows if math.isclose(float(r["a"]), 0.2)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    ax1.plot(x, avg_02, marker="o", linewidth=2, label="Averaged szz (a = 0.2 mm)")
    ax1.plot(x, avg_01, marker="s", linewidth=2, label="Averaged szz (a = 0.1 mm)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(levels)
    ax1.set_xlabel("Mesh level")
    ax1.set_ylabel("Peel stress szz (MPa)")
    ax1.set_title("Volume-Averaged Corner Peel Stress")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(x, peak, marker="^", color="tab:red", linewidth=2, label="Peak IP szz (underfill)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(levels)
    ax2.set_xlabel("Mesh level")
    ax2.set_ylabel("Peak szz (MPa)")
    ax2.set_title("Peak Integration-Point Peel Stress")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("Corner Peel Stress Mesh Convergence (Die-Underfill Interface)", fontsize=13)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _read_step3b_fine_die_warpage() -> float:
    with STEP3B_CSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["case"] == "temperature-dependent" and row["mesh"] == "fine":
                return float(row["die_warpage_mm"])
    raise RuntimeError(f"Temperature-dependent fine-mesh row not found in {STEP3B_CSV}")


def main() -> None:
    all_rows: list[dict[str, object]] = []
    for level in ("S1", "S2", "S3"):
        rows, fb = run_stress_mesh(level)
        all_rows.extend(rows)
        for r in rows:
            sym_diff = (
                100.0 * abs(float(r["txz"]) - float(r["tyz"])) / max(abs(float(r["txz"])), abs(float(r["tyz"])))
            )
            print(
                f"{level} a={r['a']:.1f} | elems={int(r['elements']):5d} | "
                f"szz={float(r['szz']):+.4f} MPa | txz={float(r['txz']):+.4f} | "
                f"tyz={float(r['tyz']):+.4f} (sym {sym_diff:.4f}%) | "
                f"shear={float(r['shear_resultant']):.4f} | peak={float(r['peak_szz']):+.3f} | "
                f"die_w={float(r['die_warpage'])*1000:.3f} um | "
                f"fb={fb['rel_residual_pct']:.3f}% | t={float(r['solve_time_s']):.1f}s"
            )

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "mesh",
            "a",
            "szz",
            "txz",
            "tyz",
            "shear_resultant",
            "peak_szz",
            "die_warpage",
        ])
        for r in all_rows:
            writer.writerow([
                r["mesh"],
                f"{float(r['a']):.1f}",
                f"{float(r['szz']):.6f}",
                f"{float(r['txz']):.6f}",
                f"{float(r['tyz']):.6f}",
                f"{float(r['shear_resultant']):.6f}",
                f"{float(r['peak_szz']):.6f}",
                f"{float(r['die_warpage']):.8e}",
            ])

    # Summary checks
    by_key = {(str(r["mesh"]), round(float(r["a"]), 2)): r for r in all_rows}
    r_s2 = by_key[("S2", 0.2)]
    r_s3 = by_key[("S3", 0.2)]
    szz_chg = 100.0 * abs(float(r_s3["szz"]) - float(r_s2["szz"])) / abs(float(r_s3["szz"]))
    shr_chg = (
        100.0
        * abs(float(r_s3["shear_resultant"]) - float(r_s2["shear_resultant"]))
        / abs(float(r_s3["shear_resultant"]))
    )
    die_3b = _read_step3b_fine_die_warpage()
    die_diff = 100.0 * abs(float(r_s3["die_warpage"]) - die_3b) / abs(die_3b)
    print(f"\nS2 -> S3 (a=0.2): szz change={szz_chg:.3f}%, shear change={shr_chg:.3f}%")
    print(f"S3 die warpage vs temperature-dependent fine: {die_diff:.4f}%")

    plot_stress_convergence(all_rows, CONVERGENCE_PNG)
    print(f"Saved {RESULTS_CSV} and {CONVERGENCE_PNG}")

    # Enforce corner stress convergence and symmetry pass criteria
    if szz_chg >= 5.0:
        raise RuntimeError(
            f"Corner stress FAIL: S2->S3 szz change (a=0.2) {szz_chg:.3f}% >= 5.0%"
        )
    if shr_chg >= 5.0:
        raise RuntimeError(
            f"Corner stress FAIL: S2->S3 shear change (a=0.2) {shr_chg:.3f}% >= 5.0%"
        )
    for r in all_rows:
        sym_diff = (
            100.0
            * abs(float(r["txz"]) - float(r["tyz"]))
            / max(abs(float(r["txz"])), abs(float(r["tyz"])))
        )
        if sym_diff >= 0.5:
            raise RuntimeError(
                f"Corner stress FAIL: {r['mesh']} a={r['a']} txz/tyz diff {sym_diff:.4f}% >= 0.5%"
            )
    if die_diff >= 1.0:
        raise RuntimeError(
            f"Corner stress FAIL: S3 die warpage vs temperature-dependent fine diff {die_diff:.4f}% >= 1.0%"
        )


if __name__ == "__main__":
    main()
