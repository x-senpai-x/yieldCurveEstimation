"""Backtesting and reporting metrics for yield forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd


def rmse(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    return np.sqrt(np.nanmean((np.asarray(actual) - np.asarray(forecast)) ** 2, axis=0))


def mae(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    return np.nanmean(np.abs(np.asarray(actual) - np.asarray(forecast)), axis=0)


def directional_accuracy(
    actual: np.ndarray,
    forecast: np.ndarray,
    origin: np.ndarray | None = None,
) -> np.ndarray:
    actual = np.asarray(actual)
    forecast = np.asarray(forecast)
    if origin is not None:
        origin = np.asarray(origin)
        if origin.ndim == 1:
            origin = np.broadcast_to(origin, actual.shape)
        if origin.shape != actual.shape:
            raise ValueError("origin must have the same shape as actual or one maturity row")
        actual_direction = actual - origin > 0
        forecast_direction = forecast - origin > 0
        return np.mean(actual_direction == forecast_direction, axis=0)
    if len(actual) < 2:
        return np.full(actual.shape[1], np.nan)
    actual_direction = np.diff(actual, axis=0) > 0
    forecast_direction = np.diff(forecast, axis=0) > 0
    return np.mean(actual_direction == forecast_direction, axis=0)


def confusion_rate(
    actual: np.ndarray,
    forecast: np.ndarray,
    origin: np.ndarray | None = None,
) -> np.ndarray:
    accuracy = directional_accuracy(actual, forecast, origin=origin)
    return 1.0 - accuracy


@dataclass(frozen=True)
class BacktestResult:
    forecasts: dict[int, np.ndarray]
    actuals: dict[int, np.ndarray]
    origins: dict[int, np.ndarray]
    dates: dict[int, pd.DatetimeIndex]
    metrics: pd.DataFrame


class BacktestRunner:
    """Expanding-window recursive backtest for model objects with fit/forecast."""

    def __init__(
        self,
        model_factory: Callable[[], object],
        *,
        horizons: Iterable[int] = (1, 3, 6, 12),
        n_simulations: int = 250,
        fit_kwargs: dict | None = None,
        forecast_kwargs: dict | None = None,
        step: int = 1,
    ) -> None:
        self.model_factory = model_factory
        self.horizons = tuple(sorted(set(int(h) for h in horizons)))
        if any(h <= 0 for h in self.horizons):
            raise ValueError("horizons must be positive")
        self.n_simulations = int(n_simulations)
        self.fit_kwargs = fit_kwargs or {}
        self.forecast_kwargs = forecast_kwargs or {}
        self.step = int(step)
        if self.step <= 0:
            raise ValueError("step must be positive")

    def run(
        self,
        train_yields: np.ndarray,
        test_yields: np.ndarray,
        maturities_months: np.ndarray,
        *,
        test_dates: pd.DatetimeIndex | None = None,
        max_origins: int | None = None,
    ) -> BacktestResult:
        train = np.asarray(train_yields, dtype=float)
        test = np.asarray(test_yields, dtype=float)
        maturities = np.asarray(maturities_months, dtype=float)
        if train.ndim != 2 or test.ndim != 2:
            raise ValueError("train_yields and test_yields must be two-dimensional")
        if train.shape[1] != test.shape[1] or train.shape[1] != len(maturities):
            raise ValueError("yield columns must match maturities")

        max_horizon = max(self.horizons)
        origin_count = max(0, len(test) - max_horizon + 1)
        origins = list(range(0, origin_count, self.step))
        if max_origins is not None:
            origins = origins[:max_origins]
        if not origins:
            raise ValueError("not enough test observations for requested horizons")

        forecasts = {horizon: [] for horizon in self.horizons}
        actuals = {horizon: [] for horizon in self.horizons}
        origins_by_horizon = {horizon: [] for horizon in self.horizons}
        dates = {horizon: [] for horizon in self.horizons}

        for origin in origins:
            history = np.vstack([train, test[:origin]])
            origin_yield = history[-1]
            model = self.model_factory()
            model.fit(history, maturities, **self.fit_kwargs)
            forecast_object = model.forecast(max_horizon, **self._forecast_call_kwargs(model))
            forecast_matrix = _forecast_to_matrix(forecast_object)

            for horizon in self.horizons:
                forecasts[horizon].append(forecast_matrix[horizon - 1])
                actuals[horizon].append(test[origin + horizon - 1])
                origins_by_horizon[horizon].append(origin_yield)
                if test_dates is not None:
                    dates[horizon].append(test_dates[origin + horizon - 1])

        forecast_arrays = {horizon: np.asarray(values) for horizon, values in forecasts.items()}
        actual_arrays = {horizon: np.asarray(values) for horizon, values in actuals.items()}
        origin_arrays = {
            horizon: np.asarray(values) for horizon, values in origins_by_horizon.items()
        }
        date_indexes = {
            horizon: pd.DatetimeIndex(values) if values else pd.DatetimeIndex([])
            for horizon, values in dates.items()
        }
        metrics = _metrics_frame(actual_arrays, forecast_arrays, origin_arrays)
        return BacktestResult(
            forecasts=forecast_arrays,
            actuals=actual_arrays,
            origins=origin_arrays,
            dates=date_indexes,
            metrics=metrics,
        )

    def _forecast_call_kwargs(self, model: object) -> dict:
        kwargs = dict(self.forecast_kwargs)
        if model.__class__.__name__ == "MSDNSModel":
            kwargs.setdefault("n_simulations", self.n_simulations)
        return kwargs


def _forecast_to_matrix(forecast_object: object) -> np.ndarray:
    if isinstance(forecast_object, np.ndarray):
        return forecast_object
    if hasattr(forecast_object, "mean"):
        return np.asarray(forecast_object.mean)
    if isinstance(forecast_object, dict) and "forecast_mean" in forecast_object:
        return np.asarray(forecast_object["forecast_mean"])
    raise TypeError("Unsupported forecast output")


def _metrics_frame(
    actuals: dict[int, np.ndarray],
    forecasts: dict[int, np.ndarray],
    origins: dict[int, np.ndarray] | None = None,
) -> pd.DataFrame:
    rows = []
    for horizon in sorted(actuals):
        actual = actuals[horizon]
        forecast = forecasts[horizon]
        for metric_name, values in (
            ("rmse", rmse(actual, forecast)),
            ("mae", mae(actual, forecast)),
            (
                "directional_accuracy",
                directional_accuracy(
                    actual,
                    forecast,
                    origin=None if origins is None else origins[horizon],
                ),
            ),
            (
                "confusion_rate",
                confusion_rate(
                    actual,
                    forecast,
                    origin=None if origins is None else origins[horizon],
                ),
            ),
        ):
            for maturity_index, value in enumerate(values):
                rows.append(
                    {
                        "horizon": horizon,
                        "maturity_index": maturity_index,
                        "metric": metric_name,
                        "value": float(value),
                    }
                )
    return pd.DataFrame(rows)
