import unittest

import numpy as np
import pandas as pd

from yield_curve_estimation import DynamicNelsonSiegelVAR, nelson_siegel_curve
from yield_curve_estimation.backtest import BacktestRunner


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


if __name__ == "__main__":
    unittest.main()
