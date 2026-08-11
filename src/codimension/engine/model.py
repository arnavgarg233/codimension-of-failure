"""Ninarello-Berthier-Coslovich continuously polydisperse soft-sphere model (2D).

Potential, with x = r / sigma_ij and cutoff xc:

    v(r) = x**-12 + c0 + c2*x**2 + c4*x**4   for x <= xc, else 0

The coefficients are the unique solution of v(xc) = v'(xc) = v''(xc) = 0.
"""

from __future__ import annotations

import numpy as np

XC = 1.25
NONADDITIVITY = 0.2
DIAMETER_RATIO = 2.219


def potential_coeffs(xc: float = XC) -> tuple[float, float, float]:
    """Return (c0, c2, c4) making v, v' and v'' vanish at x = xc."""
    c0 = -28.0 * xc**-12
    c2 = 48.0 * xc**-14
    c4 = -21.0 * xc**-16
    return c0, c2, c4


C0, C2, C4 = potential_coeffs()


def pair_sigma(si: float, sj: float) -> float:
    """Non-additive mixing rule that suppresses fractionation."""
    return 0.5 * (si + sj) * (1.0 - NONADDITIVITY * abs(si - sj))


def diameter_support(ratio: float = DIAMETER_RATIO) -> tuple[float, float]:
    """Return (sigma_min, sigma_max) for P(sigma) ~ sigma**-3 with <sigma> = 1."""
    smin = (ratio + 1.0) / (2.0 * ratio)
    return smin, ratio * smin


def sample_diameters(
    n: int, ratio: float = DIAMETER_RATIO, seed: int = 0
) -> np.ndarray:
    """Exact inverse-CDF sampling of P(sigma) ~ sigma**-3, mean 1 by construction."""
    smin, smax = diameter_support(ratio)
    u = np.random.default_rng(seed).random(n)
    a, b = smin**-2, smax**-2
    return np.asarray((a - u * (a - b)) ** -0.5, dtype=np.float64)


def box_length(n: int, rho: float = 1.0) -> float:
    """Square-box side length for N particles at 2D number density rho."""
    return float(np.sqrt(n / rho))
