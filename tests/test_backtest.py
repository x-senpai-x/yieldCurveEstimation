import unittest

import numpy as np
import pandas as pd

from yield_curve_estimation import DynamicNelsonSiegelVAR, nelson_siegel_curve
from yield_curve_estimation.backtest import BacktestRunner, directional_accuracy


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


if __name__ == "__main__":
    unittest.main()
