import unittest

import numpy as np

from yield_curve_estimation import MSDNSModel, nelson_siegel_curve


def synthetic_yields(periods=30):
    maturities = np.array([3.0, 6.0, 12.0, 24.0, 60.0, 120.0])
    factors = np.zeros((periods, 3))
    factors[0] = np.array([3.0, -1.0, 0.5])
    for t in range(1, periods):
        factors[t] = np.array([0.15, -0.05, 0.02]) + np.array([0.93, 0.85, 0.75]) * factors[t - 1]
    yields = np.vstack([nelson_siegel_curve(maturities, factor, 0.0609) for factor in factors])
    yields += np.linspace(0.0, 0.02, periods)[:, None]
    return yields, maturities


class MSDNSTests(unittest.TestCase):
    def test_fit_without_optimization_filters_and_summarizes(self):
        yields, maturities = synthetic_yields()
        model = MSDNSModel(seed=7)
        model.fit(yields, maturities, optimization_method="none")

        self.assertTrue(model.is_fitted)
        self.assertEqual(model.filter_result_.states.shape, (len(yields), 3))
        self.assertEqual(model.filter_result_.covariances.shape, (len(yields), 3, 3))
        self.assertEqual(model.filter_result_.regime_probabilities.shape, (len(yields), 2))
        np.testing.assert_allclose(
            model.filter_result_.regime_probabilities.sum(axis=1),
            np.ones(len(yields)),
            atol=1e-10,
        )
        self.assertTrue(np.isfinite(model.filter_result_.log_likelihood))

        summary = model.summary()
        np.testing.assert_allclose(summary["transition"].sum(axis=1), np.ones(2))
        self.assertEqual(summary["expected_durations"].shape, (2,))

    def test_forecast_shapes(self):
        yields, maturities = synthetic_yields()
        model = MSDNSModel(seed=7).fit(yields, maturities, optimization_method="none")

        forecast = model.forecast(4, n_simulations=20, seed=123)

        self.assertEqual(forecast.mean.shape, (4, len(maturities)))
        self.assertEqual(forecast.std.shape, (4, len(maturities)))
        self.assertEqual(forecast.percentiles.shape, (5, 4, len(maturities)))
        self.assertEqual(forecast.regime_probabilities.shape, (4, 2))
        self.assertEqual(forecast.raw_paths.shape, (4, len(maturities), 20))


if __name__ == "__main__":
    unittest.main()
