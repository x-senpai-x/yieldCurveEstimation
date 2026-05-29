# Model Notes

## Canonical Model

The implemented model is the Markov Switching Dynamic Nelson-Siegel model from
Hevia, Gonzalez-Rozada, Sola, and Spagnolo.

For each month `t`, observed yields are represented by three latent factors:
level, slope, and curvature. A hidden Markov regime controls the Nelson-Siegel
decay parameter, factor drift, factor dynamics, state covariance, observation
covariance, and transition probabilities.

The observation equation is:

```text
y_t = Lambda_{x_t}(lambda_{x_t}) f_t + epsilon_{x_t,t}
```

The state equation is:

```text
f_t = mu_{x_t} + A_{x_t} f_{t-1} + eta_{x_t,t}
```

`MSDNSModel` evaluates the likelihood with an approximate Bayesian/Kalman filter.
The filter updates each regime-specific Gaussian state estimate and then
collapses the posterior mixture back into a single Gaussian by matching the
mixture mean and covariance.

## Current Implementation Choices

- The default `MSDNSModel()` is a two-regime switching model for exploratory
  use.
- `paper_model_specs()` returns the five paper specifications:
  `model_1_dns`, `model_2_switch_lambda_full`,
  `model_3_switch_lambda_diagonal`, `model_4_switch_lambda_mu_full`, and
  `model_5_switch_lambda_mu_a_diagonal`.
- `fit_model_suite()` fits those specifications and returns an AIC/BIC
  comparison table.
- Full state covariance matrices are parameterized by Cholesky factors.
  Diagonal covariance variants use positive variance parameters.
- The observation covariance `Q` is diagonal in the current implementation;
  the paper model specifications keep it common across regimes.
- State transition matrices are kept stationary by likelihood penalties when
  the spectral radius reaches the admissible boundary.
- Forecasts can be generated either by Monte Carlo simulation or by the exact
  finite Gaussian mixture over future regime paths. With two regimes and a
  12-month horizon, `forecast_mixture(12)` keeps the paper's 4096 components.
- Maturities are measured in months, matching the paper's Nelson-Siegel decay
  convention.
- The default dataset excludes sparse maturities so the month-end matrix is
  complete and chronological.

## Paper Replication Surface

The package exposes the main workflow needed for a paper-style replication:

```python
from yield_curve_estimation import fit_model_suite, paper_model_specs

suite = fit_model_suite(
    train_yields,
    maturities_months,
    specs=paper_model_specs(),
    fit_kwargs={"optimization_method": "multi_stage", "max_iterations": 300},
)

print(suite.comparison)
model_5 = suite.models["model_5_switch_lambda_mu_a_diagonal"]
forecast = model_5.forecast_mixture(12)
```

The approximate filter is initialized from each regime's stationary long-run
state mean `(I - A_j)^-1 mu_j` and stationary covariance from the discrete
Lyapunov equation. This follows the paper's likelihood setup and avoids using
future observations at the start of the sample.

Forecast evaluation helpers are in `yield_curve_estimation.backtest` and are
also exported from the package root:

- `confusion_rate()` computes the directional error rate used in Tables 10-13.
- `hln_diebold_mariano()` implements the Harvey-Leybourne-Newbold corrected
  Diebold-Mariano test for non-nested comparisons such as Models 3 or 5 versus
  Model 1.
- `clark_west()` implements the adjusted MSE test for nested comparisons such
  as Models 2 or 4 versus Model 1.

`BacktestRunner` accepts `forecast_method="forecast_mixture"` so recursive
MSDNS backtests can use the analytic mixture forecast instead of Monte Carlo
simulation.

## Removed Experiment

The earlier Savitzky-Golay notebook smoothed yields and extracted smoothed
factors before regime estimation. That approach is not the paper model and can
use future observations when estimating current states. It has been removed from
the final project so the repository has a single canonical implementation.
