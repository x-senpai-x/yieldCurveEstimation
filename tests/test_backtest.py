import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from yield_curve_estimation import DynamicNelsonSiegelVAR, nelson_siegel_curve
from yield_curve_estimation.backtest import (
    BacktestRunner,
    clark_west,
    directional_accuracy,
    hln_diebold_mariano,
)


class MixtureOnlyModel:
    def fit(self, yields, maturities):
        self.last_yield = np.asarray(yields)[-1]
        self.n_maturities = len(maturities)
        return self

    def forecast_mixture(self, horizon):
        mean = np.tile(self.last_yield, (horizon, 1))
        return SimpleNamespace(mean=mean)


class BacktestTests(unittest.TestCase):
    def test_recursive_backtest_with_dns_var(self):
        maturities = np.array([3.0, 6.0, 12.0, 24.0, 60.0, 120.0])
        factors = np.array(
            [
                [2.0 + 0.03 * t, -0.8 + 0.01 * t, 0.4 - 0.005 * t]
                for t in range(24)
            ]
        )
        yields = np.vstack([nelson_siegel_curve(maturities, factor, 0.0609) for factor in factors])
        train = yields[:16]
        test = yields[16:]
        dates = pd.date_range("2021-01-31", periods=len(test), freq="ME")

        runner = BacktestRunner(
            lambda: DynamicNelsonSiegelVAR(lags=1),
            horizons=(1, 2),
        )
        result = runner.run(train, test, maturities, test_dates=dates, max_origins=3)

        self.assertEqual(set(result.forecasts), {1, 2})
        self.assertEqual(result.forecasts[1].shape, (3, len(maturities)))
        self.assertFalse(result.metrics.empty)
        self.assertIn("rmse", set(result.metrics["metric"]))
        self.assertIn("directional_accuracy", set(result.metrics["metric"]))
        self.assertEqual(result.origins[1].shape, (3, len(maturities)))

    def test_directional_accuracy_uses_forecast_origin_for_h_step_changes(self):
        origin = np.array([[1.0, 1.0], [2.0, 2.0]])
        actual = np.array([[2.0, 0.5], [1.0, 3.0]])
        forecast = np.array([[1.5, 0.75], [2.5, 2.5]])

        accuracy = directional_accuracy(actual, forecast, origin=origin)

        np.testing.assert_allclose(accuracy, np.array([0.5, 1.0]))

    def test_recursive_backtest_can_use_named_forecast_method(self):
        train = np.array([[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]])
        test = np.array([[1.3, 2.3], [1.4, 2.4], [1.5, 2.5]])
        maturities = np.array([3.0, 12.0])

        runner = BacktestRunner(
            MixtureOnlyModel,
            horizons=(1, 2),
            forecast_method="forecast_mixture",
        )
        result = runner.run(train, test, maturities, max_origins=1)

        self.assertEqual(result.forecasts[1].shape, (1, 2))
        np.testing.assert_allclose(result.forecasts[1][0], train[-1])

    def test_hln_diebold_mariano_reports_sign_and_labels(self):
        actual = np.column_stack(
            [
                np.linspace(1.0, 2.0, 12),
                np.linspace(2.0, 4.0, 12),
            ]
        )
        forecast_a = actual + np.column_stack(
            [
                np.linspace(0.05, 0.16, 12),
                -np.linspace(0.03, 0.14, 12),
            ]
        )
        forecast_b = actual + np.column_stack(
            [
                np.linspace(0.25, 0.47, 12),
                -np.linspace(0.20, 0.42, 12),
            ]
        )

        result = hln_diebold_mariano(
            actual,
            forecast_a,
            forecast_b,
            horizon=3,
            maturity_labels=["short", "long"],
        )

        self.assertEqual(set(result["test"]), {"dm_hln"})
        self.assertEqual(list(result["maturity"]), ["short", "long"])
        self.assertTrue((result["mean_difference"] < 0).all())
        self.assertTrue(np.isfinite(result["statistic"]).all())

    def test_clark_west_adjusted_difference_favors_larger_model(self):
        actual = np.column_stack(
            [
                np.linspace(1.0, 2.0, 12),
                np.linspace(2.0, 4.0, 12),
            ]
        )
        benchmark = actual + np.column_stack(
            [
                np.linspace(0.20, 0.42, 12),
                -np.linspace(0.18, 0.40, 12),
            ]
        )
        larger = actual + np.column_stack(
            [
                np.linspace(0.05, 0.16, 12),
                -np.linspace(0.04, 0.15, 12),
            ]
        )

        result = clark_west(
            actual,
            benchmark,
            larger,
            horizon=2,
            maturity_labels=["short", "long"],
        )

        self.assertEqual(set(result["test"]), {"clark_west"})
        self.assertTrue((result["mean_difference"] > 0).all())
        self.assertTrue(np.isfinite(result["p_value"]).all())


if __name__ == "__main__":
    unittest.main()
