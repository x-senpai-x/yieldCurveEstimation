"""Nelson-Siegel loading and factor helpers."""

from __future__ import annotations

import numpy as np


def nelson_siegel_loadings(maturities_months: np.ndarray, decay: float) -> np.ndarray:
    """Return the Nelson-Siegel loading matrix for maturities in months."""

    tau = np.asarray(maturities_months, dtype=float)
    if tau.ndim != 1:
        raise ValueError("maturities_months must be one-dimensional")
    if np.any(tau < 0):
        raise ValueError("maturities must be non-negative")

    lambda_value = max(float(decay), 1e-12)
    x = lambda_value * tau
    slope = np.ones_like(tau, dtype=float)
    nonzero = x != 0
    slope[nonzero] = (1.0 - np.exp(-x[nonzero])) / x[nonzero]
    curvature = slope - np.exp(-x)

    loadings = np.column_stack([np.ones_like(tau), slope, curvature])
    return loadings


def nelson_siegel_curve(
    maturities_months: np.ndarray,
    factors: np.ndarray,
    decay: float,
) -> np.ndarray:
    """Evaluate yields from Nelson-Siegel factors."""

    factor_vector = np.asarray(factors, dtype=float)
    if factor_vector.shape != (3,):
        raise ValueError("factors must have shape (3,)")
    return nelson_siegel_loadings(maturities_months, decay) @ factor_vector


def fit_nelson_siegel_factors(
    yields: np.ndarray,
    maturities_months: np.ndarray,
    decay: float,
) -> np.ndarray:
    """Estimate factors period-by-period by ordinary least squares."""

    y = np.asarray(yields, dtype=float)
    if y.ndim == 1:
        y = y.reshape(1, -1)
    if y.ndim != 2:
        raise ValueError("yields must be a one- or two-dimensional array")
    if np.isnan(y).any():
        raise ValueError("yields contains NaN values")

    loadings = nelson_siegel_loadings(maturities_months, decay)
    if y.shape[1] != loadings.shape[0]:
        raise ValueError("yield columns must match maturities")
    return np.linalg.lstsq(loadings, y.T, rcond=None)[0].T
