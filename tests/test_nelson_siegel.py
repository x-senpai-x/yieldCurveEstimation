import unittest

import numpy as np

from yield_curve_estimation import (
    fit_nelson_siegel_factors,
    nelson_siegel_curve,
    nelson_siegel_loadings,
)


class NelsonSiegelTests(unittest.TestCase):
    def test_loadings_are_finite_and_correct_shape(self):
        maturities = np.array([0.0, 3.0, 12.0, 120.0])
        loadings = nelson_siegel_loadings(maturities, 0.0609)

        self.assertEqual(loadings.shape, (4, 3))
        np.testing.assert_allclose(loadings[:, 0], 1.0)
        self.assertTrue(np.isfinite(loadings).all())
        self.assertAlmostEqual(loadings[0, 1], 1.0)
        self.assertAlmostEqual(loadings[0, 2], 0.0)

    def test_factor_fit_recovers_exact_curve(self):
        maturities = np.array([3.0, 6.0, 12.0, 24.0, 60.0, 120.0])
        factors = np.array([3.0, -1.2, 0.8])
        yields = nelson_siegel_curve(maturities, factors, 0.0609)

        fitted = fit_nelson_siegel_factors(yields, maturities, 0.0609)

        np.testing.assert_allclose(fitted[0], factors, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
