import unittest

import numpy as np

from yield_curve_estimation import (
    MSDNSModel,
    fit_model_suite,
    nelson_siegel_curve,
    paper_model_specs,
)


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
        self.assertTrue(summary["optimizer_success"])
        self.assertEqual(summary["optimizer_message"], "No optimization requested")

    def test_forecast_shapes(self):
        yields, maturities = synthetic_yields()
        model = MSDNSModel(seed=7).fit(yields, maturities, optimization_method="none")

        forecast = model.forecast(4, n_simulations=20, seed=123)

        self.assertEqual(forecast.mean.shape, (4, len(maturities)))
        self.assertEqual(forecast.std.shape, (4, len(maturities)))
        self.assertEqual(forecast.percentiles.shape, (5, 4, len(maturities)))
        self.assertEqual(forecast.regime_probabilities.shape, (4, 2))
        self.assertEqual(forecast.raw_paths.shape, (4, len(maturities), 20))

    def test_mixture_forecast_shapes_and_component_counts(self):
        yields, maturities = synthetic_yields()
        model = MSDNSModel(seed=7).fit(yields, maturities, optimization_method="none")

        forecast = model.forecast_mixture(4)

        self.assertEqual(forecast.mean.shape, (4, len(maturities)))
        self.assertEqual(forecast.covariance.shape, (4, len(maturities), len(maturities)))
        self.assertEqual(forecast.std.shape, (4, len(maturities)))
        self.assertEqual(forecast.regime_probabilities.shape, (4, 2))
        np.testing.assert_array_equal(forecast.component_counts, np.array([2, 4, 8, 16]))
        np.testing.assert_allclose(forecast.regime_probabilities.sum(axis=1), np.ones(4))
        transition = model.summary()["transition"]
        current_probs = model.filter_result_.regime_probabilities[-1]
        for horizon, probabilities in enumerate(forecast.regime_probabilities, start=1):
            expected = current_probs @ np.linalg.matrix_power(transition, horizon)
            np.testing.assert_allclose(probabilities, expected)
        for weights, means, covariances, count in zip(
            forecast.component_weights,
            forecast.component_means,
            forecast.component_covariances,
            forecast.component_counts,
        ):
            self.assertEqual(weights.shape, (count,))
            self.assertEqual(means.shape, (count, len(maturities)))
            self.assertEqual(covariances.shape, (count, len(maturities), len(maturities)))
            np.testing.assert_allclose(weights.sum(), 1.0)

        self.assertEqual(model.forecast_mixture(12).component_counts[-1], 4096)

    def test_paper_model_specs_fit_without_optimization(self):
        yields, maturities = synthetic_yields(periods=12)

        suite = fit_model_suite(
            yields,
            maturities,
            fit_kwargs={"optimization_method": "none"},
            seed=7,
        )

        expected_names = {spec.name for spec in paper_model_specs()}
        self.assertEqual(set(suite.models), expected_names)
        self.assertEqual(set(suite.comparison["model"]), expected_names)
        self.assertTrue((suite.comparison["n_params"] > 0).all())
        self.assertTrue(suite.comparison["optimizer_success"].all())
        expected_param_counts = {
            "model_1_dns": 25,
            "model_2_switch_lambda_full": 28,
            "model_3_switch_lambda_diagonal": 19,
            "model_4_switch_lambda_mu_full": 31,
            "model_5_switch_lambda_mu_a_diagonal": 25,
        }
        for name, expected_count in expected_param_counts.items():
            self.assertEqual(suite.models[name].n_params_, expected_count)

    def test_raise_on_optimizer_failure(self):
        yields, maturities = synthetic_yields(periods=8)

        with self.assertRaises(RuntimeError):
            MSDNSModel(seed=7).fit(
                yields,
                maturities,
                optimization_method="local",
                max_iterations=0,
                raise_on_failure=True,
            )

    def test_filter_initial_period_does_not_use_future_observations(self):
        maturities = np.array([3.0, 12.0, 60.0])
        first_row = np.array([1.0, 1.2, 1.5])
        yields_a = np.vstack([first_row, [1.1, 1.3, 1.6], [1.2, 1.4, 1.7]])
        yields_b = np.vstack([first_row, [5.0, 4.0, 3.0], [6.0, 5.0, 4.0]])

        lambdas = np.array([0.06, 0.10])
        mu = np.array([[0.1, -0.1, 0.05], [0.2, -0.2, 0.1]])
        a = np.array([np.eye(3) * 0.70, np.eye(3) * 0.80])
        h_diag = np.ones((2, 3)) * 0.02
        q_diag = np.ones((2, 3)) * 0.05
        logits = np.array([[1.0], [-1.0]])
        params = np.concatenate(
            [lambdas, mu.ravel(), a.ravel(), h_diag.ravel(), q_diag.ravel(), logits.ravel()]
        )

        model = MSDNSModel(seed=7)
        model.maturities_months = maturities
        result_a = model.filter(yields_a, params=params)
        result_b = model.filter(yields_b, params=params)

        np.testing.assert_allclose(result_a.states[0], result_b.states[0])
        np.testing.assert_allclose(
            result_a.regime_probabilities[0],
            result_b.regime_probabilities[0],
        )


if __name__ == "__main__":
    unittest.main()
