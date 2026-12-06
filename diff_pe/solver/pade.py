"""Split-Step Padé rational approximant coefficients for exp(i * kappa * (sqrt(1 + X) - 1))."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.interpolate import pade as scipy_pade


def _sqrt1px_taylor(order: int) -> np.ndarray:
    """Taylor coefficients of (sqrt(1 + x) - 1) up to degree `order`."""
    c = np.zeros(order + 1, dtype=np.complex128)
    # (1 + x)^{1/2} = sum_{n=0}^order binom(1/2, n) x^n
    b = 1.0
    for n in range(1, order + 1):
        b *= (0.5 - (n - 1)) / n
        c[n] = b
    return c


def _exp_power_series(poly: np.ndarray, order: int) -> np.ndarray:
    """Compute Taylor series of exp(poly(x)) where poly[0] == 0 up to `order`."""
    # Let f(x) = exp(g(x)) with g(0)=0 -> f'(x) = g'(x) f(x)
    # n * f_n = sum_{k=1}^n k * g_k * f_{n-k}
    f = np.zeros(order + 1, dtype=np.complex128)
    f[0] = 1.0 + 0.0j
    for n in range(1, order + 1):
        acc = 0.0 + 0.0j
        for k in range(1, n + 1):
            acc += k * poly[k] * f[n - k]
        f[n] = acc / n
    return f


def compute_pade_coefficients(
    kappa: float,
    n_pade: int = 4,
    theta_rot: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute factored Split-Step Padé pairs (a_l, b_l) for prop step.

    Approximates:
        exp(i * kappa * (sqrt(1 + X) - 1)) approx prod_{l=1}^{n_pade} (1 + a_l X) / (1 + b_l X)

    Optional Collins/Milinazzo branch-cut rotation (theta_rot > 0, e.g. pi/6)
    places poles slightly off the negative real axis to damp evanescent modes cleanly.
    With rotation:
        sqrt(1 + X) = e^{i*theta/2} sqrt(1 + Y),  Y = e^{-i*theta}(1 + X) - 1
    Wait: for small branch-cut rotation in f(X), we construct the rational approximant
    in the rotated variable around X0 = e^{i*theta} - 1 and re-expand around X = 0, OR
    apply rotation directly to the Taylor expansion of sqrt(1+X) shifted onto rotated branch.
    When theta_rot == 0, uses exact centered Padé at X=0.

    Args:
        kappa: k0 * dr (dimensionless range step in wavelengths * 2*pi).
        n_pade: Padé order [n_pade / n_pade]. Typical values: 4, 6, 8.
        theta_rot: Branch-cut rotation angle in radians (0.0 for exact real-axis Padé,
            or e.g. 0.05..0.5 rad to move poles off [-inf, -1]).

    Returns:
        a_coeffs, b_coeffs: Complex128 arrays of shape (n_pade,).
    """
    order = 2 * n_pade
    if abs(theta_rot) < 1e-12:
        g = 1j * kappa * _sqrt1px_taylor(order)
        c = _exp_power_series(g, order)
        p_poly, q_poly = scipy_pade(c, n_pade)
        # scipy.interpolate.pade returns numpy.poly1d ordered from highest power to constant
        # Normalize so constant term == 1
        p_coeffs = np.asarray(p_poly.c, dtype=np.complex128)
        q_coeffs = np.asarray(q_poly.c, dtype=np.complex128)
        p_coeffs = p_coeffs / p_coeffs[-1]
        q_coeffs = q_coeffs / q_coeffs[-1]

        p_roots = np.roots(p_coeffs)
        q_roots = np.roots(q_coeffs)
        a = -1.0 / p_roots
        b = -1.0 / q_roots
    else:
        # Milinazzo / Collins branch-cut rotation:
        # sqrt(1 + x) = e^{i*theta/2} sqrt(1 + (e^{-i*theta}(1+x) - 1))
        # Padé approximation in y = e^{-i*theta}(1+x) - 1 around y=0, then substitute y(x)!
        # Let s(y) = e^{i*theta/2} sqrt(1 + y) - 1, and exp(i*kappa*s(y)).
        # Note s(0) = e^{i*theta/2} - 1 != 0! So factor out exp(i*kappa*(e^{i*theta/2}-1)).
        rot = np.exp(-1j * theta_rot)
        half_rot = np.exp(0.5j * theta_rot)
        s0 = half_rot - 1.0
        sqrt1py_m1 = _sqrt1px_taylor(order)  # sqrt(1+y) - 1
        g_y = 1j * kappa * half_rot * sqrt1py_m1
        f_y = np.exp(1j * kappa * s0) * _exp_power_series(g_y, order)
        p_poly_y, q_poly_y = scipy_pade(f_y, n_pade)

        # Now map roots y_r back to x_r via y_r = rot*(1 + x_r) - 1 => x_r = (1 + y_r)/rot - 1
        p_roots_y = np.roots(np.asarray(p_poly_y.c, dtype=np.complex128))
        q_roots_y = np.roots(np.asarray(q_poly_y.c, dtype=np.complex128))
        p_roots_x = (1.0 + p_roots_y) / rot - 1.0
        q_roots_x = (1.0 + q_roots_y) / rot - 1.0

        # Ensure overall scale at x=0 equals 1 (since f(0)=1)
        a = -1.0 / p_roots_x
        b = -1.0 / q_roots_x

    # Pair each a_l with closest b_l so (1 + a_l X)/(1 + b_l X) is close to identity
    # and well-conditioned at every sub-step
    b_list = list(b)
    paired_b = []
    for a_val in a:
        dists = [abs(a_val - b_val) for b_val in b_list]
        idx = int(np.argmin(dists))
        paired_b.append(b_list.pop(idx))
    return np.asarray(a, dtype=np.complex128), np.asarray(paired_b, dtype=np.complex128)
