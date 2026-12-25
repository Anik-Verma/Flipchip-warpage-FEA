"""Tests for Step 3B single-element incremental superposition checks."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from src.tdep_model import run_single_element_checks


@pytest.mark.skipif(not os.environ.get("CCX_PATH"), reason="CCX_PATH not set")
def test_single_element_free_expansion_and_fixed_stress(tmp_path: Path) -> None:
    res = run_single_element_checks(workdir=tmp_path / "single_element")

    for comp in ("exx", "eyy", "ezz"):
        val = res["strain"][comp]
        assert math.isclose(val, -0.00735, rel_tol=5e-3)

    for comp in ("sxx", "syy", "szz"):
        val = res["stress"][comp]
        assert math.isclose(val, 79.41, rel_tol=5e-3)
