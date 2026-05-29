# Dataset Notes

The included `yield-curve-rates-1990-2024.csv` file is suitable for developing
and validating the implementation, but it should be treated as a baseline
dataset rather than a replication dataset for the paper.

## Current Dataset

- Frequency in source file: daily.
- Cleaned modeling frequency: month-end observations.
- Date range after month-end sampling: 1990-01 through 2024-12.
- Default maturities: 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y.
- Sparse maturities are excluded by default to avoid missing values.

This is enough to test whether the model, filter, forecast path, and backtest
pipeline work end to end.

## Paper Replication Dataset

The paper used U.S. zero-coupon yields from January 1972 through December 2000,
with maturities from 3 months through 120 months. It describes the data as
un-smoothed Fama-Bliss zero-coupon yields from Diebold and Li's dataset.

To replicate the paper's empirical tables and forecast comparisons, use that
zero-coupon dataset rather than the included Treasury yield-curve-rate CSV.

## Recommendation

Keep the current dataset for engineering and model-development baselines. Add a
separate zero-coupon dataset or fetch script later if the goal becomes direct
paper replication.
