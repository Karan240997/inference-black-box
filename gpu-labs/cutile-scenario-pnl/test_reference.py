import unittest

import numpy as np

from reference import covariance_check, make_case, portfolio_covariance


class ScenarioReferenceTests(unittest.TestCase):
    def test_generator_shapes_types_and_seed(self):
        shocks, weights, covariance = make_case(129, 37, 19, 101)
        long_shocks, same_weights, same_covariance = make_case(257, 37, 19, 101)
        self.assertEqual((shocks.shape, weights.shape), ((129, 37), (37, 19)))
        for matrix in (shocks, weights):
            self.assertEqual(matrix.dtype, np.float32)
            self.assertTrue(matrix.flags.c_contiguous)
        self.assertEqual(covariance.dtype, np.float64)
        self.assertEqual(covariance.shape, (37, 37))
        np.testing.assert_allclose(long_shocks[:129], shocks, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(same_weights, weights)
        np.testing.assert_array_equal(same_covariance, covariance)

    def test_signed_and_offsetting_sensitivities(self):
        shocks = np.array([[10, -5], [-10, 5], [0, 0]])
        weights = np.array([[200, -200, 0], [100, -100, 0]])
        pnl = shocks @ weights
        np.testing.assert_array_equal(pnl, [[1500, -1500, 0], [-1500, 1500, 0], [0, 0, 0]])
        covariance = np.array([[100., 15.], [15., 25.]])
        cov_pnl = portfolio_covariance(weights, covariance)
        # w' C w = 200²(100) + 2(200)(100)(15) + 100²(25).
        var = 4_850_000.
        np.testing.assert_array_equal(cov_pnl, [[var, -var, 0], [-var, var, 0], [0, 0, 0]])

    def test_cholesky_risk_matches_direct_covariance(self):
        _, weights, covariance = make_case(4, 37, 19, 8)
        lower = np.linalg.cholesky(covariance)
        # Move the factor loading into the exposures instead of forming W' C W.
        risk_loadings = lower.T @ weights.astype(np.float64)
        expected = risk_loadings.T @ risk_loadings
        np.testing.assert_allclose(portfolio_covariance(weights, covariance), expected,
                                   rtol=1e-12, atol=1e-5)

    def test_sample_risk_is_close_to_population_risk(self):
        for seed in (616, 1235, 9917):
            with self.subTest(seed=seed):
                self.assertLess(covariance_check(seed=seed)["relative_frobenius_error"], .03)


if __name__ == "__main__":
    unittest.main()
