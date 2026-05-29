import unittest
from pathlib import Path

import numpy as np

from yield_curve_estimation import (
    DEFAULT_MODEL_COLUMNS,
    load_yield_curve_csv,
    make_month_end_dataset,
    maturity_months_for_columns,
)


ROOT = Path(__file__).resolve().parents[1]


class DataPreparationTests(unittest.TestCase):
    def test_load_yield_curve_csv_sorts_dates_and_parses_numbers(self):
        df = load_yield_curve_csv(ROOT / "yield-curve-rates-1990-2024.csv")

        self.assertTrue(df["Date"].is_monotonic_increasing)
        self.assertTrue(np.issubdtype(df["3 Mo"].dtype, np.number))

    def test_make_month_end_dataset_is_chronological_and_numeric(self):
        df = load_yield_curve_csv(ROOT / "yield-curve-rates-1990-2024.csv")
        dataset = make_month_end_dataset(df)

        self.assertEqual(dataset.maturity_columns, DEFAULT_MODEL_COLUMNS)
        self.assertTrue(dataset.train.index.is_monotonic_increasing)
        self.assertTrue(dataset.test.index.is_monotonic_increasing)
        self.assertNotIn("Date", dataset.train.columns)
        self.assertEqual(dataset.train_yields.shape[1], len(DEFAULT_MODEL_COLUMNS))
        self.assertFalse(np.isnan(dataset.train_yields).any())
        self.assertFalse(np.isnan(dataset.test_yields).any())

    def test_maturity_months_for_columns(self):
        months = maturity_months_for_columns(["3 Mo", "1 Yr", "10 Yr"])
        np.testing.assert_allclose(months, np.array([3.0, 12.0, 120.0]))


if __name__ == "__main__":
    unittest.main()
