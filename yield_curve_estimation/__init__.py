"""Yield curve estimation tools.

The package exposes a faithful Markov Switching Dynamic Nelson-Siegel
implementation as the canonical model. Legacy notebooks in the repository are
kept as historical references only.
"""

from .benchmark import DynamicNelsonSiegelVAR
from .backtest import (
    BacktestResult,
    BacktestRunner,
    clark_west,
    confusion_rate,
    directional_accuracy,
    hln_diebold_mariano,
    mae,
    rmse,
)
from .data import (
    DEFAULT_MODEL_COLUMNS,
    FULL_AVAILABLE_COLUMNS,
    MATURITY_COLUMNS,
    YieldCurveDataset,
    load_yield_curve_csv,
    make_month_end_dataset,
    maturity_months_for_columns,
)
from .msdns import (
    FilterResult,
    ForecastResult,
    MixtureForecastResult,
    ModelSpec,
    ModelSuiteResult,
    MSDNSModel,
    fit_model_suite,
    paper_model_specs,
)
from .nelson_siegel import fit_nelson_siegel_factors, nelson_siegel_curve, nelson_siegel_loadings

__all__ = [
    "DEFAULT_MODEL_COLUMNS",
    "FULL_AVAILABLE_COLUMNS",
    "MATURITY_COLUMNS",
    "YieldCurveDataset",
    "load_yield_curve_csv",
    "make_month_end_dataset",
    "maturity_months_for_columns",
    "nelson_siegel_loadings",
    "nelson_siegel_curve",
    "fit_nelson_siegel_factors",
    "BacktestResult",
    "BacktestRunner",
    "rmse",
    "mae",
    "directional_accuracy",
    "confusion_rate",
    "hln_diebold_mariano",
    "clark_west",
    "MSDNSModel",
    "FilterResult",
    "ForecastResult",
    "MixtureForecastResult",
    "ModelSpec",
    "ModelSuiteResult",
    "fit_model_suite",
    "paper_model_specs",
    "DynamicNelsonSiegelVAR",
]
