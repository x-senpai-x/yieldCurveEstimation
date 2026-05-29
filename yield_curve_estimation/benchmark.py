"""Baseline Dynamic Nelson-Siegel benchmark without regime switching."""

from __future__ import annotations

import numpy as np

from .nelson_siegel import fit_nelson_siegel_factors, nelson_siegel_curve


class DynamicNelsonSiegelVAR:
    """OLS Nelson-Siegel factors followed by a VAR(p) factor forecast."""

    def __init__(self, *, decay: float = 0.0609, lags: int = 1) -> None:
        if lags < 1:
            raise ValueError("lags must be positive")
        self.decay = float(decay)
        self.lags = int(lags)
        self.maturities_months: np.ndarray | None = None
        self.factors_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.coefficients_: np.ndarray | None = None
        self.is_fitted = False

    def fit(self, yields: np.ndarray, maturities_months: np.ndarray) -> "DynamicNelsonSiegelVAR":
        y = np.asarray(yields, dtype=float)
        if y.ndim != 2:
            raise ValueError("yields must be two-dimensional")
        if np.isnan(y).any():
            raise ValueError("yields contains NaN values")
        self.maturities_months = np.asarray(maturities_months, dtype=float)
        factors = fit_nelson_siegel_factors(y, self.maturities_months, self.decay)
        if len(factors) <= self.lags:
            raise ValueError("not enough observations for requested lags")

        design_rows = []
        targets = []
        for t in range(self.lags, len(factors)):
            lagged = [factors[t - lag] for lag in range(1, self.lags + 1)]
            design_rows.append(np.concatenate([np.ones(1), *lagged]))
            targets.append(factors[t])

        coefficients = np.linalg.lstsq(np.asarray(design_rows), np.asarray(targets), rcond=None)[0]
        self.intercept_ = coefficients[0]
        self.coefficients_ = coefficients[1:].reshape(self.lags, 3, 3)
        self.factors_ = factors
        self.is_fitted = True
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before forecasting")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        history = [factor.copy() for factor in self.factors_[-self.lags :]]
        forecast_yields = np.zeros((horizon, len(self.maturities_months)))
        for step in range(horizon):
            next_factor = self.intercept_.copy()
            for lag in range(1, self.lags + 1):
                next_factor += self.coefficients_[lag - 1].T @ history[-lag]
            forecast_yields[step] = nelson_siegel_curve(
                self.maturities_months, next_factor, self.decay
            )
            history.append(next_factor)
        return forecast_yields
