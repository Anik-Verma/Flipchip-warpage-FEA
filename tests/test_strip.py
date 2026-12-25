"""Tests for the Step 2 3D bi-material strip mesh and CalculiX benchmark."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from src.benchmark import fit_bottom_centerline_curvature
from src.mesh_strip import (
    CCX_HEX20_EDGE_PAIRS,
    SILICON_PROPS,
    STRIP_LEVELS,
    SUBSTRATE_PROPS,
    build_strip_mesh,
    hex_signed_volume_corners,
    write_strip_inp,
)
from src.run_ccx import parse_frd_displacements, run_ccx
from src.timoshenko import curvature


def test_signed_analytical_curvature() -> None:
    k = curvature(
        0.5,
        SILICON_PROPS["E"],
        SILICON_PROPS["alpha"],
        0.8,
        SUBSTRATE_PROPS["E"],
        SUBSTRATE_PROPS["alpha"],
        25.0 - 165.0,
    )
    assert k < 0.0
    assert math.isclose(k, -0.0020996, rel_tol=1e-3)


def test_hex20_midside_node_ordering_and_volumes() -> None:
    mesh = build_strip_mesh(nx=4, ny=1, nz_per_layer=1)
    assert mesh.num_elements == 8

    # Check shared interface nodes between substrate and silicon
    sub_nodes = {n for _, conn in mesh.elsets["SUBSTRATE"] for n in conn}
    si_nodes = {n for _, conn in mesh.elsets["SILICON"] for n in conn}
    shared = sub_nodes & si_nodes
    assert len(shared) > 0
    for nid in shared:
        assert math.isclose(mesh.nodes[nid][2], 0.8, abs_tol=1e-9)

    for elems in mesh.elsets.values():
        for _eid, conn in elems:
            coords = np.array([mesh.nodes[n] for n in conn])
            assert hex_signed_volume_corners(coords) > 0.0
            for mid_idx, (a_idx, b_idx) in CCX_HEX20_EDGE_PAIRS.items():
                expected_mid = 0.5 * (coords[a_idx] + coords[b_idx])
                assert np.allclose(coords[mid_idx], expected_mid, atol=1e-9)


@pytest.mark.skipif(not os.environ.get("CCX_PATH"), reason="CCX_PATH not set")
def test_strip_solver_coarse(tmp_path: Path) -> None:
    nx, ny, nz = STRIP_LEVELS["coarse"]
    mesh = build_strip_mesh(nx=nx, ny=ny, nz_per_layer=nz)
    inp_path = tmp_path / "strip.inp"
    write_strip_inp(mesh, inp_path)
    run_ccx(inp_path, omp_num_threads=4, require_frd=True)
    disp = parse_frd_displacements(tmp_path / "strip.frd")
    k_fea = fit_bottom_centerline_curvature(mesh.nodes, disp, x_max=7.0)
    k_ana = curvature(
        0.5,
        SILICON_PROPS["E"],
        SILICON_PROPS["alpha"],
        0.8,
        SUBSTRATE_PROPS["E"],
        SUBSTRATE_PROPS["alpha"],
        -140.0,
    )
    assert k_fea < 0.0
    assert abs(k_fea - k_ana) / abs(k_ana) < 0.02
