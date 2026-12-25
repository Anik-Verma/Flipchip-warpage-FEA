"""Tests for Step 3A 3D quarter-symmetry flip-chip mesh and package model."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from src.mesh_package import (
    PACKAGE_LEVELS,
    PackageGeometry,
    build_package_mesh,
    write_package_inp,
)
from src.mesh_strip import hex_signed_volume_corners
from src.package_model import compute_warpages
from src.run_ccx import parse_frd_displacements, run_ccx


def test_package_mesh_integrity_and_volumes() -> None:
    geom = PackageGeometry()
    mesh = build_package_mesh(PACKAGE_LEVELS["coarse"], geom=geom)

    # No duplicate node coordinates
    coords = np.array(list(mesh.nodes.values()))
    rounded = {tuple(np.round(c, 9)) for c in coords}
    assert len(rounded) == len(coords)

    # Positive element volumes and exact part volumes
    expected_vols = {
        "SUBSTRATE": geom.l_sub * geom.l_sub * geom.t_sub,
        "UNDERFILL": geom.l_die * geom.l_die * geom.t_uf,
        "SILICON": geom.l_die * geom.l_die * geom.t_die,
    }
    for part, expected in expected_vols.items():
        part_vol = 0.0
        for _eid, conn in mesh.elsets[part]:
            c = np.array([mesh.nodes[n] for n in conn])
            v = hex_signed_volume_corners(c)
            assert v > 0.0
            part_vol += v
        assert math.isclose(part_vol, expected, rel_tol=1e-9)


def test_package_mesh_lateral_refinement_toward_die_edge() -> None:
    geom = PackageGeometry()
    mesh = build_package_mesh(PACKAGE_LEVELS["coarse"], geom=geom)

    # Collect x-coordinates of corner nodes along y=0, z=0
    xs = sorted({round(float(c[0]), 9) for c in mesh.nodes.values() if abs(c[1]) < 1e-9 and abs(c[2]) < 1e-9})
    # Note: mid-side nodes are included too; take every other node starting at 0
    xs_corners = xs[::2]
    # On 0..5, spacing near 5 should be smaller than near 0
    left_dx = xs_corners[1] - xs_corners[0]
    inner_near_edge_dx = 5.0 - max(x for x in xs_corners if x < 5.0 - 1e-9)
    assert inner_near_edge_dx < left_dx
    # On 5..10, spacing near 5 should be smaller than near 10
    outer_near_edge_dx = min(x for x in xs_corners if x > 5.0 + 1e-9) - 5.0
    right_dx = xs_corners[-1] - xs_corners[-2]
    assert outer_near_edge_dx < right_dx


@pytest.mark.skipif(not os.environ.get("CCX_PATH"), reason="CCX_PATH not set")
def test_equal_cte_gives_zero_warpage(tmp_path: Path) -> None:
    alpha = 10.0e-6
    t_initial = 165.0
    t_final = 25.0
    dt = t_final - t_initial

    mats = {
        "SUBSTRATE": {"E": 25000.0, "nu": 0.30, "alpha": alpha},
        "UNDERFILL": {"E": 9000.0, "nu": 0.33, "alpha": alpha},
        "SILICON": {"E": 130000.0, "nu": 0.28, "alpha": alpha},
    }
    mesh = build_package_mesh(PACKAGE_LEVELS["coarse"])
    inp = tmp_path / "equal_cte.inp"
    write_package_inp(mesh, inp, t_initial=t_initial, t_final=t_final, materials=mats)
    run_ccx(inp, omp_num_threads=4, require_frd=True)
    disp = parse_frd_displacements(tmp_path / "equal_cte.frd")

    # Subtract uniform free thermal expansion (alpha * dT * z) before checking warpage
    residual_disp = {
        nid: np.array([
            u[0] - alpha * dt * mesh.nodes[nid][0],
            u[1] - alpha * dt * mesh.nodes[nid][1],
            u[2] - alpha * dt * mesh.nodes[nid][2],
        ])
        for nid, u in disp.items()
    }
    max_residual = max(float(np.linalg.norm(v)) for v in residual_disp.values())
    assert max_residual < 1e-7

    pkg_w, die_w = compute_warpages(mesh, residual_disp)
    assert abs(pkg_w) < 1e-7
    assert abs(die_w) < 1e-7
