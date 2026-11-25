import unittest

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from portfolio_optimization.optimization import (
    efficient_frontier,
    maximum_return,
    maximum_sharpe,
    minimum_variance,
    portfolio_from_weights,
)


class OptimizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.names = ["A", "B"]
        self.mu = pd.Series([0.08, 0.10], index=self.names)
        self.cov = pd.DataFrame(
            [[0.04, 0.0], [0.0, 0.01]], index=self.names, columns=self.names
        )

    def test_two_asset_minimum_variance_matches_closed_form(self) -> None:
        result = minimum_variance(self.mu, self.cov)
        np.testing.assert_allclose(result.weights.to_numpy(), [0.2, 0.8], atol=1e-6)
        self.assertAlmostEqual(result.expected_return, 0.096, places=8)
        self.assertAlmostEqual(result.volatility**2, 0.008, places=8)
        self.assertIsNone(result.sharpe_ratio)

    def test_maximum_weight_is_enforced(self) -> None:
        result = minimum_variance(self.mu, self.cov, max_weight=0.60)
        np.testing.assert_allclose(result.weights.to_numpy(), [0.4, 0.6], atol=1e-6)
        self.assertLessEqual(result.weights.max(), 0.60 + 1e-8)

    def test_infeasible_maximum_weight_is_rejected(self) -> None:
        mu = pd.Series([0.08, 0.09, 0.10], index=["A", "B", "C"])
        cov = pd.DataFrame(np.eye(3) * 0.04, index=mu.index, columns=mu.index)
        with self.assertRaisesRegex(ValueError, "impossible"):
            minimum_variance(mu, cov, max_weight=0.30)

    def test_maximum_return_respects_cap(self) -> None:
        result = maximum_return(self.mu, self.cov, max_weight=0.60)
        np.testing.assert_allclose(result.weights.to_numpy(), [0.4, 0.6], atol=1e-7)
        self.assertAlmostEqual(result.expected_return, 0.092, places=8)

    def test_efficient_frontier_is_feasible_and_hits_targets(self) -> None:
        metrics, weights, minimum, maximum = efficient_frontier(
            self.mu, self.cov, points=7, risk_free_rate=0.02
        )
        self.assertEqual(len(metrics), 7)
        self.assertEqual(weights.shape, (7, 2))
        np.testing.assert_allclose(weights.sum(axis=1).to_numpy(), np.ones(7), atol=1e-6)
        np.testing.assert_allclose(
            metrics["expected_return"].to_numpy(), weights.index.to_numpy(), atol=1e-6
        )
        self.assertLessEqual(minimum.expected_return, maximum.expected_return)
        self.assertTrue((metrics["volatility"] > 0.0).all())
        self.assertTrue(metrics["sharpe_ratio"].notna().all())

    def test_transformed_maximum_sharpe_matches_direct_optimization(self) -> None:
        names = ["A", "B", "C"]
        mu = pd.Series([0.08, 0.12, 0.05], index=names)
        cov = pd.DataFrame(
            [[0.04, 0.006, 0.002], [0.006, 0.09, 0.003], [0.002, 0.003, 0.0225]],
            index=names,
            columns=names,
        )
        transformed = maximum_sharpe(mu, cov, risk_free_rate=0.02, max_weight=0.70)

        def negative_sharpe(weights: np.ndarray) -> float:
            volatility = np.sqrt(weights @ cov.to_numpy() @ weights)
            return -float((mu.to_numpy() @ weights - 0.02) / volatility)

        direct = minimize(
            negative_sharpe,
            x0=np.repeat(1.0 / 3.0, 3),
            method="SLSQP",
            bounds=[(0.0, 0.70)] * 3,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        self.assertTrue(direct.success)
        np.testing.assert_allclose(
            transformed.weights.to_numpy(), direct.x, atol=2e-4
        )
        self.assertAlmostEqual(transformed.sharpe_ratio, -direct.fun, places=5)
        self.assertAlmostEqual(transformed.weights.sum(), 1.0, places=8)

    def test_maximum_sharpe_rejects_nonpositive_excess_returns(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive expected excess"):
            maximum_sharpe(self.mu, self.cov, risk_free_rate=0.20)

    def test_fixed_weight_portfolio(self) -> None:
        result = portfolio_from_weights(
            "Equal weight",
            pd.Series([0.5, 0.5], index=self.names),
            self.mu,
            self.cov,
            risk_free_rate=0.02,
        )
        self.assertAlmostEqual(result.expected_return, 0.09, places=10)
        self.assertAlmostEqual(result.volatility**2, 0.0125, places=10)


if __name__ == "__main__":
    unittest.main()
