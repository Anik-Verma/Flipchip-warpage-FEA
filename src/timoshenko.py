"""Analytical bi-material strip curvature (Timoshenko, 1925)."""

from __future__ import annotations


def curvature(
    t1: float,
    e1: float,
    alpha1: float,
    t2: float,
    e2: float,
    alpha2: float,
    delta_t: float,
) -> float:
    """Return curvature (1/mm) of a free bi-material strip under uniform ΔT.

    Units: thicknesses in mm, Young's moduli in MPa, CTEs in 1/K, delta_t in K.
    Sign convention: positive when layer 2 expands more than layer 1, i.e.
    (alpha2 - alpha1) * delta_t > 0.

    Reference: S. Timoshenko, "Analysis of Bi-Metal Thermostats",
    J. Opt. Soc. Am. 11(3), 233-255 (1925), Eq. (7).
    """
    if t1 <= 0 or t2 <= 0:
        raise ValueError("Layer thicknesses t1 and t2 must be positive.")
    if e1 <= 0 or e2 <= 0:
        raise ValueError("Young's moduli e1 and e2 must be positive.")

    h = t1 + t2
    m = t1 / t2
    n = e1 / e2
    numerator = 6.0 * (alpha2 - alpha1) * delta_t * (1.0 + m) ** 2
    denominator = h * (
        3.0 * (1.0 + m) ** 2 + (1.0 + m * n) * (m**2 + 1.0 / (m * n))
    )
    return numerator / denominator
