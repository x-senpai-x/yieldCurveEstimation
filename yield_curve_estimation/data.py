"""Data loading and chronological train/test preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


MATURITY_COLUMNS: tuple[str, ...] = (
    "1 Mo",
    "2 Mo",
    "3 Mo",
    "4 Mo",
    "6 Mo",
    "1 Yr",
    "2 Yr",
    "3 Yr",
    "5 Yr",
    "7 Yr",
    "10 Yr",
    "20 Yr",
    "30 Yr",
)

# Complete across the repository's 1990-2024 daily file after month-end sampling.
DEFAULT_MODEL_COLUMNS: tuple[str, ...] = (
    "3 Mo",
    "6 Mo",
    "1 Yr",
    "2 Yr",
    "3 Yr",
    "5 Yr",
    "7 Yr",
    "10 Yr",
)

# Useful when matching the exploratory MSDNS notebooks; it starts later because
# the 20-year maturity has missing early observations.
FULL_AVAILABLE_COLUMNS: tuple[str, ...] = DEFAULT_MODEL_COLUMNS + ("20 Yr",)


@dataclass(frozen=True)
class YieldCurveDataset:
    """Chronological matrices and metadata for model fitting/evaluation."""

    train: pd.DataFrame
    test: pd.DataFrame
    maturity_columns: tuple[str, ...]
    maturities_months: np.ndarray

    @property
    def train_yields(self) -> np.ndarray:
        return self.train.loc[:, self.maturity_columns].to_numpy(dtype=float)

    @property
    def test_yields(self) -> np.ndarray:
        return self.test.loc[:, self.maturity_columns].to_numpy(dtype=float)

    @property
    def train_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.train.index)

    @property
    def test_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.test.index)


def load_yield_curve_csv(path: str | Path) -> pd.DataFrame:
    """Load a Treasury yield CSV and return rows sorted by ascending date."""

    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError("CSV must contain a Date column")

    raw_dates = df["Date"].astype(str)
    dates = pd.to_datetime(raw_dates, format="%m/%d/%y", errors="coerce")
    missing = dates.isna()
    if missing.any():
        parsed_fallback = pd.to_datetime(raw_dates[missing], errors="coerce")
        dates.loc[missing] = parsed_fallback

    if dates.isna().any():
        bad_values = raw_dates[dates.isna()].head(5).tolist()
        raise ValueError(f"Could not parse Date values: {bad_values}")

    df = df.copy()
    df["Date"] = dates
    for column in df.columns:
        if column != "Date":
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.sort_values("Date").reset_index(drop=True)


def maturity_months_for_columns(columns: Iterable[str]) -> np.ndarray:
    """Convert labels such as '3 Mo' and '10 Yr' to maturity in months."""

    months: list[float] = []
    for column in columns:
        value, unit = column.split()
        number = float(value)
        if unit == "Mo":
            months.append(number)
        elif unit == "Yr":
            months.append(number * 12.0)
        else:
            raise ValueError(f"Unsupported maturity unit in column {column!r}")
    return np.asarray(months, dtype=float)


def make_month_end_dataset(
    df: pd.DataFrame,
    *,
    maturity_columns: Sequence[str] = DEFAULT_MODEL_COLUMNS,
    train_end: str | pd.Timestamp = "2020-12-31",
    test_start: str | pd.Timestamp = "2021-01-01",
    drop_missing: bool = True,
) -> YieldCurveDataset:
    """Sample month-end observations and split them chronologically."""

    required = ["Date", *maturity_columns]
    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    monthly = df.loc[:, required].copy()
    monthly["Date"] = pd.to_datetime(monthly["Date"])
    monthly = monthly.sort_values("Date")
    monthly = monthly.groupby(monthly["Date"].dt.to_period("M"), group_keys=False).tail(1)
    monthly = monthly.set_index("Date").sort_index()

    for column in maturity_columns:
        monthly[column] = pd.to_numeric(monthly[column], errors="coerce")

    if drop_missing:
        monthly = monthly.dropna(subset=list(maturity_columns))

    train_end_ts = pd.Timestamp(train_end)
    test_start_ts = pd.Timestamp(test_start)
    train = monthly.loc[monthly.index <= train_end_ts].copy()
    test = monthly.loc[monthly.index >= test_start_ts].copy()

    if train.empty:
        raise ValueError("Training split is empty")
    if test.empty:
        raise ValueError("Test split is empty")

    columns_tuple = tuple(maturity_columns)
    return YieldCurveDataset(
        train=train,
        test=test,
        maturity_columns=columns_tuple,
        maturities_months=maturity_months_for_columns(columns_tuple),
    )
