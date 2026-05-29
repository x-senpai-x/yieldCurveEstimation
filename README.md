# Yield Curve Estimation

This repository uses a package-first implementation of the Markov Switching
Dynamic Nelson-Siegel model described by Hevia, Gonzalez-Rozada, Sola, and
Spagnolo. The model code lives in `yield_curve_estimation/`.

## Project Direction

The canonical model is the paper model:

- Observation equation: `y_t = Lambda_{x_t} f_t + epsilon_{x_t,t}`
- State equation: `f_t = mu_{x_t} + A_{x_t} f_{t-1} + eta_{x_t,t}`
- Hidden Markov regimes with a transition matrix.
- Approximate Bayesian/Kalman filtering with Gaussian-mixture collapse.
- Maximum-likelihood estimation and Monte Carlo forecasting under regime
  uncertainty.

The prior Savitzky-Golay smoothing experiment is intentionally not part of the
final project. It was useful as an experiment, but it is not the paper model
because it smooths observed yields/factors before estimation and can leak future
information into state estimates.

## Repository Layout

- `yield_curve_estimation/data.py` loads CSV data, samples month-end rows, and
  creates chronological train/test splits.
- `yield_curve_estimation/nelson_siegel.py` contains Nelson-Siegel loadings,
  curve evaluation, and OLS factor extraction.
- `yield_curve_estimation/msdns.py` contains the canonical MSDNS model.
- `yield_curve_estimation/benchmark.py` contains a Dynamic Nelson-Siegel VAR
  benchmark that does not require `statsmodels`.
- `yield_curve_estimation/backtest.py` contains recursive backtesting metrics.
- `docs/model.md` summarizes the paper model and implementation choices.
- `docs/dataset.md` explains what the included dataset is suitable for.
- `tests/` contains unit and smoke tests for the refactored package.
- `yield-curve-rates-1990-2024.csv` is the local Treasury yield dataset used by
  the examples and tests.
- `Estimating and Forecasting the Yield Curve Using a Markov Switching Dynamic
  Nelson and Siegel Model.pdf` is the project reference paper.

## Quick Start

```python
from yield_curve_estimation import (
    MSDNSModel,
    load_yield_curve_csv,
    make_month_end_dataset,
)

df = load_yield_curve_csv("yield-curve-rates-1990-2024.csv")
dataset = make_month_end_dataset(df)

model = MSDNSModel(n_regimes=2, seed=42)
model.fit(
    dataset.train_yields,
    dataset.maturities_months,
    optimization_method="multi_stage",
    max_iterations=300,
)

summary = model.summary()
forecast = model.forecast(horizon=12, n_simulations=1000)
```

For fast smoke checks during development, use `optimization_method="none"` or a
small `max_iterations` value. Full maximum-likelihood estimation is intentionally
more expensive.

## Backtesting

```python
from yield_curve_estimation import DynamicNelsonSiegelVAR
from yield_curve_estimation.backtest import BacktestRunner

runner = BacktestRunner(
    lambda: DynamicNelsonSiegelVAR(lags=1),
    horizons=(1, 3, 6, 12),
)

result = runner.run(
    dataset.train_yields,
    dataset.test_yields,
    dataset.maturities_months,
    test_dates=dataset.test_dates,
)

print(result.metrics)
```

The same runner can be used with `MSDNSModel`, but repeated recursive refits are
computationally expensive. Use `max_origins` for a bounded evaluation run.

## Verification

The current test suite uses only dependencies listed in `pyproject.toml`:

```bash
python3 -m unittest discover -s tests -v
```

## Notes

The default maturity set excludes sparse columns such as `1 Mo`, `2 Mo`, `4 Mo`,
`20 Yr`, and `30 Yr` so the default month-end dataset is chronological and
complete from 1990 through 2024. Use `FULL_AVAILABLE_COLUMNS` when you want to
include `20 Yr`; that will drop early rows with missing values.

The included data is suitable for validating and improving the implementation,
but it is not the exact paper dataset. See `docs/dataset.md` before interpreting
results as a replication.

## References

1. Hevia, C., Gonzalez-Rozada, M., Sola, M., & Spagnolo, F. (2012). Estimating
   and Forecasting the Yield Curve Using a Markov Switching Dynamic Nelson and
   Siegel Model. Journal of Forecasting, 31(1), 57-79.
2. Diebold, F.X., & Li, C. (2006). Forecasting the Term Structure of Government
   Bond Yields. Journal of Econometrics, 130(2), 337-364.
