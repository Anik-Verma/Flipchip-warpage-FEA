"""Tests for the Timoshenko (1925) analytical bi-material strip benchmark."""

from __future__ import annotations

import math

from src.timoshenko import curvature


def test_zero_cte_mismatch_gives_zero_curvature() -> None:
    k = curvature(0.5, 130000.0, 5.0e-6, 0.8, 25000.0, 5.0e-6, -140.0)
    assert math.isclose(k, 0.0, abs_tol=1e-15)


def test_equal_modulus_and_thickness() -> None:
    h = 0.6
    e = 50000.0
    alpha1 = 3.0e-6
    alpha2 = 15.0e-6
    delta_t = -100.0

    k = curvature(h, e, alpha1, h, e, alpha2, delta_t)
    expected_mag = 3.0 * abs((alpha2 - alpha1) * delta_t) / (4.0 * h)
    assert math.isclose(abs(k), expected_mag, rel_tol=1e-12)


def test_silicon_substrate_strip() -> None:
    # Layer 1: silicon, Layer 2: substrate, dT = 25 - 165 = -140 K
    k = curvature(0.5, 130000.0, 2.6e-6, 0.8, 25000.0, 16.0e-6, -140.0)
    assert math.isclose(abs(k), 0.0020996, rel_tol=1e-3)
