"""12-case full-factorial DOE (die thickness x underfill CTE below Tg)."""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.mesh_package import STRESS_LEVELS, PackageGeometry, build_package_mesh
from src.package_model import compute_warpages
from src.stress_extract import compute_force_balance, extract_corner_stress_metrics
from src.tdep_model import ThermalInterval, run_superposition_case

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "work" / "doe_4"
STEP3C_CSV = ROOT / "results" / "corner_stress.csv"
DOE_CSV = ROOT / "results" / "doe.csv"
CHECKS_JSON = ROOT / "results" / "doe_checks.json"
MAIN_EFFECTS_PNG = ROOT / "results" / "main_effects.png"
INTERACTION_PNG = ROOT / "results" / "interaction.png"
PARETO_PNG = ROOT / "results" / "pareto.png"

DIE_THICKNESSES: tuple[float, ...] = (0.2, 0.35, 0.5, 0.7)
UF_CTE_BELOW_TG: tuple[float, ...] = (25.0e-6, 30.0e-6, 40.0e-6)
A_REGION = 0.2

CSV_FIELDNAMES = [
    "die_thickness_mm",
    "uf_cte_below_tg",
    "package_warpage_mm",
    "die_warpage_mm",
    "szz_mpa",
    "txz_mpa",
    "tyz_mpa",
    "shear_mpa",
    "force_balance_pct",
    "sym_diff_pct",
    "solve_time_s",
]


def _make_intervals(uf_cte_below_tg: float) -> tuple[ThermalInterval, ThermalInterval]:
    return (
        ThermalInterval("above_tg", 165.0, 120.0, uf_E=300.0, uf_nu=0.33, uf_alpha=100.0e-6),
        ThermalInterval("below_tg", 120.0, 25.0, uf_E=9000.0, uf_nu=0.33, uf_alpha=uf_cte_below_tg),
    )


def _case_key(t_die: float, cte_below: float) -> tuple[float, float]:
    return (round(t_die, 6), round(cte_below * 1e6, 6))


def _load_existing_rows(csv_path: Path) -> dict[tuple[float, float], dict[str, float]]:
    if not csv_path.is_file():
        return {}
    existing: dict[tuple[float, float], dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t_die = float(row["die_thickness_mm"])
            cte = float(row["uf_cte_below_tg"])
            existing[_case_key(t_die, cte)] = {k: float(v) for k, v in row.items()}
    return existing


def _write_doe_csv(csv_path: Path, rows: list[dict[str, float]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "die_thickness_mm": f"{r['die_thickness_mm']:.2f}",
                "uf_cte_below_tg": f"{r['uf_cte_below_tg']:.6e}",
                "package_warpage_mm": f"{r['package_warpage_mm']:.8e}",
                "die_warpage_mm": f"{r['die_warpage_mm']:.8e}",
                "szz_mpa": f"{r['szz_mpa']:.6f}",
                "txz_mpa": f"{r['txz_mpa']:.6f}",
                "tyz_mpa": f"{r['tyz_mpa']:.6f}",
                "shear_mpa": f"{r['shear_mpa']:.6f}",
                "force_balance_pct": f"{r['force_balance_pct']:.6e}",
                "sym_diff_pct": f"{r['sym_diff_pct']:.6e}",
                "solve_time_s": f"{r['solve_time_s']:.3f}",
            })


def _run_single_doe_case(
    t_die: float,
    cte_below: float,
    mesh_level: str = "S2",
) -> dict[str, float]:
    geom = PackageGeometry(t_die=t_die)
    spec = STRESS_LEVELS[mesh_level]
    mesh = build_package_mesh(spec, geom=geom)
    intervals = _make_intervals(cte_below)
    case_name = f"{mesh_level}_t{t_die:.2f}_a{cte_below*1e6:.0f}"

    case_dir = WORK_DIR / case_name
    try:
        disp, hdr, stresses, solve_time = run_superposition_case(
            case_name,
            mesh,
            intervals,
            WORK_DIR,
            geom=geom,
            output_el_stress=True,
            stress_elset="UNDERFILL",
        )
        assert hdr is not None and stresses is not None

        pkg_w, die_w = compute_warpages(mesh, disp, geom=geom)
        metrics = extract_corner_stress_metrics(mesh, hdr, stresses, a=A_REGION, geom=geom)
        fb = compute_force_balance(mesh, hdr, stresses, geom=geom)

        txz = metrics["txz"]
        tyz = metrics["tyz"]
        sym_diff = 100.0 * abs(txz - tyz) / max(abs(txz), abs(tyz))

        return {
            "die_thickness_mm": t_die,
            "uf_cte_below_tg": cte_below,
            "package_warpage_mm": pkg_w,
            "die_warpage_mm": die_w,
            "szz_mpa": metrics["szz"],
            "txz_mpa": txz,
            "tyz_mpa": tyz,
            "shear_mpa": metrics["shear_resultant"],
            "force_balance_pct": fb["rel_residual_pct"],
            "sym_diff_pct": sym_diff,
            "solve_time_s": solve_time,
        }
    finally:
        # Remove large solver files immediately after extracting results
        if case_dir.exists():
            shutil.rmtree(case_dir, ignore_errors=True)


def two_way_ss_shares(
    rows: list[dict[str, float]],
    response_key: str,
) -> dict[str, float]:
    """Compute exact two-way sum-of-squares variance shares (deterministic DOE, no p-values)."""
    t_levels = sorted({round(r["die_thickness_mm"], 6) for r in rows})
    c_levels = sorted({round(r["uf_cte_below_tg"], 12) for r in rows})
    na, nb = len(t_levels), len(c_levels)

    mat = np.zeros((na, nb), dtype=np.float64)
    for r in rows:
        i = t_levels.index(round(r["die_thickness_mm"], 6))
        j = c_levels.index(round(r["uf_cte_below_tg"], 12))
        mat[i, j] = r[response_key]

    grand = float(mat.mean())
    row_means = mat.mean(axis=1)
    col_means = mat.mean(axis=0)

    ss_total = float(np.sum((mat - grand) ** 2))
    ss_die = float(nb * np.sum((row_means - grand) ** 2))
    ss_cte = float(na * np.sum((col_means - grand) ** 2))
    ss_inter = float(ss_total - ss_die - ss_cte)

    return {
        "ss_total": ss_total,
        "die_thickness_pct": 100.0 * ss_die / ss_total,
        "uf_cte_pct": 100.0 * ss_cte / ss_total,
        "interaction_pct": 100.0 * ss_inter / ss_total,
    }


def pareto_front_indices(rows: list[dict[str, float]]) -> set[int]:
    """Return indices of non-dominated points (minimize die_warpage_mm and shear_mpa)."""
    nd: set[int] = set()
    for i, ri in enumerate(rows):
        dominated = False
        for j, rj in enumerate(rows):
            if i == j:
                continue
            if (
                rj["die_warpage_mm"] <= ri["die_warpage_mm"]
                and rj["shear_mpa"] <= ri["shear_mpa"]
                and (
                    rj["die_warpage_mm"] < ri["die_warpage_mm"]
                    or rj["shear_mpa"] < ri["shear_mpa"]
                )
            ):
                dominated = True
                break
        if not dominated:
            nd.add(i)
    return nd


def plot_main_effects(rows: list[dict[str, float]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    t_vals = list(DIE_THICKNESSES)
    c_vals_ppm = [c * 1e6 for c in UF_CTE_BELOW_TG]

    def _mean_by_t(key: str, scale: float = 1.0) -> list[float]:
        return [
            float(np.mean([r[key] * scale for r in rows if math.isclose(r["die_thickness_mm"], t)]))
            for t in t_vals
        ]

    def _mean_by_c(key: str, scale: float = 1.0) -> list[float]:
        return [
            float(np.mean([r[key] * scale for r in rows if math.isclose(r["uf_cte_below_tg"], c)]))
            for c in UF_CTE_BELOW_TG
        ]

    # Row 0: die warpage (um)
    axes[0, 0].plot(t_vals, _mean_by_t("die_warpage_mm", 1000.0), marker="o", linewidth=2)
    axes[0, 0].set_ylabel("Mean die warpage (um)")
    axes[0, 0].set_xlabel("Die thickness (mm)")
    axes[0, 0].set_title("Die Warpage vs Die Thickness")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(c_vals_ppm, _mean_by_c("die_warpage_mm", 1000.0), marker="s", color="tab:orange", linewidth=2)
    axes[0, 1].set_ylabel("Mean die warpage (um)")
    axes[0, 1].set_xlabel("Underfill CTE below Tg (ppm/K)")
    axes[0, 1].set_title("Die Warpage vs Underfill CTE")
    axes[0, 1].grid(True, alpha=0.3)

    # Row 1: averaged corner shear (MPa)
    axes[1, 0].plot(t_vals, _mean_by_t("shear_mpa"), marker="o", linewidth=2)
    axes[1, 0].set_ylabel("Mean corner shear (MPa)")
    axes[1, 0].set_xlabel("Die thickness (mm)")
    axes[1, 0].set_title("Corner Shear vs Die Thickness")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(c_vals_ppm, _mean_by_c("shear_mpa"), marker="s", color="tab:orange", linewidth=2)
    axes[1, 1].set_ylabel("Mean corner shear (MPa)")
    axes[1, 1].set_xlabel("Underfill CTE below Tg (ppm/K)")
    axes[1, 1].set_title("Corner Shear vs Underfill CTE")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("DOE Main Effects (S2 Mesh, a = 0.2 mm)", fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_interaction(rows: list[dict[str, float]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    t_vals = list(DIE_THICKNESSES)

    for c in UF_CTE_BELOW_TG:
        label = f"CTE = {c*1e6:.0f} ppm/K"
        dw = [
            next(r["die_warpage_mm"] * 1000.0 for r in rows if math.isclose(r["die_thickness_mm"], t) and math.isclose(r["uf_cte_below_tg"], c))
            for t in t_vals
        ]
        sh = [
            next(r["shear_mpa"] for r in rows if math.isclose(r["die_thickness_mm"], t) and math.isclose(r["uf_cte_below_tg"], c))
            for t in t_vals
        ]
        ax1.plot(t_vals, dw, marker="o", linewidth=2, label=label)
        ax2.plot(t_vals, sh, marker="o", linewidth=2, label=label)

    ax1.set_xlabel("Die thickness (mm)")
    ax1.set_ylabel("Die warpage (um)")
    ax1.set_title("Die Warpage Interaction")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_xlabel("Die thickness (mm)")
    ax2.set_ylabel("Averaged corner shear (MPa)")
    ax2.set_title("Corner Shear Interaction")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("DOE Factor Interaction (S2 Mesh, a = 0.2 mm)", fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pareto(rows: list[dict[str, float]], out_path: Path) -> set[int]:
    nd = pareto_front_indices(rows)
    fig, ax = plt.subplots(figsize=(8.8, 6.2))

    # Plot dominated and non-dominated points
    dom_x = [rows[i]["shear_mpa"] for i in range(len(rows)) if i not in nd]
    dom_y = [rows[i]["die_warpage_mm"] * 1000.0 for i in range(len(rows)) if i not in nd]
    nd_idx = sorted(nd, key=lambda i: rows[i]["shear_mpa"])
    nd_x = [rows[i]["shear_mpa"] for i in nd_idx]
    nd_y = [rows[i]["die_warpage_mm"] * 1000.0 for i in nd_idx]

    ax.scatter(dom_x, dom_y, s=75, color="tab:blue", alpha=0.8, label="Dominated designs", zorder=3)
    ax.plot(nd_x, nd_y, color="tab:red", linestyle="--", linewidth=1.4, zorder=2)
    ax.scatter(nd_x, nd_y, s=110, color="tab:red", marker="D", label="Pareto front (non-dominated)", zorder=4)

    # Label all 12 points with compact offsets to reduce overlap
    for i, r in enumerate(rows):
        label = f"({r['die_thickness_mm']:.2f}, {r['uf_cte_below_tg']*1e6:.0f})"
        dy = 6 if (i % 2 == 0) else -13
        dx = 5
        ax.annotate(
            label,
            (r["shear_mpa"], r["die_warpage_mm"] * 1000.0),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            color="black" if i not in nd else "darkred",
        )

    ax.set_xlabel("Averaged corner shear resultant (MPa)  [lower is better]")
    ax.set_ylabel("Die warpage (um)  [lower is better]")
    ax.set_title("Pareto Trade-Off: Die Warpage vs Corner Shear (t_die mm, CTE ppm/K)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return nd


def _read_step3c_s2_baseline() -> dict[str, float]:
    with STEP3C_CSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["mesh"] == "S2" and math.isclose(float(row["a"]), 0.2):
                return {
                    "szz_mpa": float(row["szz"]),
                    "shear_mpa": float(row["shear_resultant"]),
                    "die_warpage_mm": float(row["die_warpage"]),
                }
    raise RuntimeError(f"S2 a=0.2 row not found in {STEP3C_CSV}")


def main() -> None:
    existing = _load_existing_rows(DOE_CSV)
    rows: list[dict[str, float]] = []

    print("=== Running 12-case DOE (S2 mesh, a = 0.2 mm) ===")
    for t_die in DIE_THICKNESSES:
        for cte in UF_CTE_BELOW_TG:
            key = _case_key(t_die, cte)
            if key in existing:
                r = existing[key]
                print(f"SKIP  t={t_die:.2f} mm, CTE={cte*1e6:.0f} ppm/K (already in doe.csv)")
            else:
                r = _run_single_doe_case(t_die, cte, mesh_level="S2")
                print(
                    f"DONE  t={t_die:.2f} mm, CTE={cte*1e6:.0f} ppm/K | "
                    f"pkg_w={r['package_warpage_mm']*1000:.3f} um | "
                    f"die_w={r['die_warpage_mm']*1000:.3f} um | "
                    f"szz={r['szz_mpa']:+.4f} | shear={r['shear_mpa']:.4f} | "
                    f"fb={r['force_balance_pct']:.2e}% | sym={r['sym_diff_pct']:.4f}% | "
                    f"t={r['solve_time_s']:.1f}s"
                )
            rows.append(r)
            existing[key] = r
            _write_doe_csv(DOE_CSV, rows)

    # Check 1: Baseline (0.5 mm, 30e-6) vs corner-stress S2 reference
    ref = _read_step3c_s2_baseline()
    base = next(
        r for r in rows
        if math.isclose(r["die_thickness_mm"], 0.5) and math.isclose(r["uf_cte_below_tg"], 30.0e-6)
    )
    base_diffs = {
        "szz_pct": 100.0 * abs(base["szz_mpa"] - ref["szz_mpa"]) / abs(ref["szz_mpa"]),
        "shear_pct": 100.0 * abs(base["shear_mpa"] - ref["shear_mpa"]) / abs(ref["shear_mpa"]),
        "die_warpage_pct": 100.0 * abs(base["die_warpage_mm"] - ref["die_warpage_mm"]) / abs(ref["die_warpage_mm"]),
    }
    print(f"\nBaseline vs reference S2: {base_diffs}")

    # Check 2: Force balance and symmetry across all 12 cases
    max_fb = max(r["force_balance_pct"] for r in rows)
    max_sym = max(r["sym_diff_pct"] for r in rows)
    print(f"Max force balance residual: {max_fb:.3e}% | Max txz/tyz diff: {max_sym:.4f}%")

    # Check 3: S3L mesh checks on extremes (0.2, 40e-6) and (0.7, 25e-6)
    print("\n=== S3L corner mesh checks ===")
    s3l_checks: list[dict[str, object]] = []
    for t_die, cte in ((0.2, 40.0e-6), (0.7, 25.0e-6)):
        r_s2 = next(
            r for r in rows
            if math.isclose(r["die_thickness_mm"], t_die) and math.isclose(r["uf_cte_below_tg"], cte)
        )
        r_s3l = _run_single_doe_case(t_die, cte, mesh_level="S3L")
        die_diff = 100.0 * abs(r_s3l["die_warpage_mm"] - r_s2["die_warpage_mm"]) / abs(r_s3l["die_warpage_mm"])
        szz_diff = 100.0 * abs(r_s3l["szz_mpa"] - r_s2["szz_mpa"]) / abs(r_s3l["szz_mpa"])
        shr_diff = 100.0 * abs(r_s3l["shear_mpa"] - r_s2["shear_mpa"]) / abs(r_s3l["shear_mpa"])
        rec = {
            "die_thickness_mm": t_die,
            "uf_cte_below_tg": cte,
            "s2": r_s2,
            "s3l": r_s3l,
            "die_warpage_diff_pct": die_diff,
            "szz_diff_pct": szz_diff,
            "shear_diff_pct": shr_diff,
        }
        s3l_checks.append(rec)
        print(
            f"S3L ({t_die:.2f} mm, {cte*1e6:.0f} ppm/K): "
            f"die diff={die_diff:.3f}%, szz diff={szz_diff:.3f}%, shear diff={shr_diff:.3f}%, "
            f"fb={r_s3l['force_balance_pct']:.2e}%, sym={r_s3l['sym_diff_pct']:.4f}%"
        )

    # Variance shares (two-way SS)
    ss_die_w = two_way_ss_shares(rows, "die_warpage_mm")
    ss_shear = two_way_ss_shares(rows, "shear_mpa")
    ss_szz = two_way_ss_shares(rows, "szz_mpa")
    print("\n=== Two-way SS shares (%) ===")
    print("Die warpage:", ss_die_w)
    print("Shear:      ", ss_shear)
    print("Peel szz:   ", ss_szz)

    # Plots & Pareto
    plot_main_effects(rows, MAIN_EFFECTS_PNG)
    plot_interaction(rows, INTERACTION_PNG)
    nd = plot_pareto(rows, PARETO_PNG)
    pareto_points = [
        {
            "die_thickness_mm": rows[i]["die_thickness_mm"],
            "uf_cte_below_tg": rows[i]["uf_cte_below_tg"],
            "die_warpage_um": rows[i]["die_warpage_mm"] * 1000.0,
            "shear_mpa": rows[i]["shear_mpa"],
        }
        for i in sorted(nd, key=lambda i: rows[i]["shear_mpa"])
    ]
    print("\nPareto non-dominated points:")
    for p in pareto_points:
        print(
            f"  t={p['die_thickness_mm']:.2f} mm, CTE={p['uf_cte_below_tg']*1e6:.0f} ppm/K | "
            f"die_w={p['die_warpage_um']:.3f} um | shear={p['shear_mpa']:.4f} MPa"
        )

    summary = {
        "baseline_vs_step3c_s2_pct": base_diffs,
        "max_force_balance_pct": max_fb,
        "max_symmetry_diff_pct": max_sym,
        "s3l_checks": s3l_checks,
        "ss_shares": {
            "die_warpage": ss_die_w,
            "shear": ss_shear,
            "szz": ss_szz,
        },
        "pareto_points": pareto_points,
    }
    CHECKS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {DOE_CSV}, {CHECKS_JSON}, and DOE figures.")

    # Enforce DOE pass criteria
    failures: list[str] = []
    for k, v in base_diffs.items():
        if v >= 0.01:
            failures.append(f"Baseline vs reference S2 {k}={v:.5f}% >= 0.01%")
    for r in rows:
        if r["force_balance_pct"] >= 0.5:
            failures.append(
                f"Case (t={r['die_thickness_mm']:.2f}, CTE={r['uf_cte_below_tg']*1e6:.0f}) "
                f"force balance {r['force_balance_pct']:.4f}% >= 0.5%"
            )
        if r["sym_diff_pct"] >= 0.5:
            failures.append(
                f"Case (t={r['die_thickness_mm']:.2f}, CTE={r['uf_cte_below_tg']*1e6:.0f}) "
                f"txz/tyz diff {r['sym_diff_pct']:.4f}% >= 0.5%"
            )
    for rec in s3l_checks:
        tag = f"S3L ({rec['die_thickness_mm']:.2f}, {rec['uf_cte_below_tg']*1e6:.0f})"
        if rec["die_warpage_diff_pct"] >= 5.0:
            failures.append(f"{tag} die warpage diff {rec['die_warpage_diff_pct']:.3f}% >= 5.0%")
        if rec["szz_diff_pct"] >= 5.0:
            failures.append(f"{tag} szz diff {rec['szz_diff_pct']:.3f}% >= 5.0%")
        if rec["shear_diff_pct"] >= 5.0:
            failures.append(f"{tag} shear diff {rec['shear_diff_pct']:.3f}% >= 5.0%")
        if rec["s3l"]["force_balance_pct"] >= 0.5:
            failures.append(f"{tag} force balance {rec['s3l']['force_balance_pct']:.4f}% >= 0.5%")
        if rec["s3l"]["sym_diff_pct"] >= 0.5:
            failures.append(f"{tag} txz/tyz diff {rec['s3l']['sym_diff_pct']:.4f}% >= 0.5%")
    if failures:
        raise RuntimeError("DOE FAIL:\n  - " + "\n  - ".join(failures))


if __name__ == "__main__":
    main()
