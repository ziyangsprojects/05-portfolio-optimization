import unittest

import numpy as np
import pandas as pd

from portfolio_optimization.allocation import allocate_budget
from portfolio_optimization.evaluation import performance_metrics, run_walk_forward


class AllocationTests(unittest.TestCase):
    def test_budget_and_whole_share_rounding(self) -> None:
        weights = pd.Series([0.5, 0.5], index=["A", "B"])
        prices = pd.Series([30.0, 300.0], index=["A", "B"])
        result = allocate_budget(weights, 1000.0, prices)
        self.assertEqual(result.table.loc["A", "whole_shares"], 16)
        self.assertEqual(result.table.loc["B", "whole_shares"], 1)
        self.assertAlmostEqual(result.whole_share_investment, 780.0)
        self.assertAlmostEqual(result.residual_cash, 220.0)
        self.assertAlmostEqual(result.table["target_allocation"].sum(), 1000.0)
        self.assertAlmostEqual(result.table["unallocated_vs_target"].sum(), 220.0)

    def test_invalid_budget_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            allocate_budget(pd.Series([1.0], index=["A"]), 0.0, pd.Series([10.0], index=["A"]))


class EvaluationTests(unittest.TestCase):
    def test_drawdown_includes_initial_capital(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=2)
        returns = pd.Series([-0.10, 0.10], index=dates)
        turnover = pd.Series([1.0, 0.0], index=dates)
        metrics = performance_metrics(returns, turnover, risk_free_rate=0.0, rebalance_count=1)
        self.assertAlmostEqual(metrics["max_drawdown"], -0.10)
        self.assertAlmostEqual(metrics["total_return"], -0.01)
        self.assertAlmostEqual(metrics["annualized_one_way_turnover"], 126.0)

    def test_walk_forward_outputs_and_initial_turnover(self) -> None:
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2020-01-01", periods=250)
        returns = pd.DataFrame(
            rng.normal([0.0004, 0.0003, 0.0002], [0.01, 0.015, 0.008], size=(250, 3)),
            index=dates,
            columns=["A", "B", "C"],
        )
        train = returns.iloc[:170]
        test = returns.iloc[170:]
        result = run_walk_forward(
            pd.concat([train, test]),
            test,
            max_weight=0.70,
            risk_free_rate=None,
            estimation_window=100,
            rebalance_interval=10,
        )
        self.assertEqual(list(result.daily_returns.columns), ["Minimum variance", "Equal weight"])
        self.assertEqual(len(result.daily_returns), len(test))
        self.assertTrue(np.isfinite(result.daily_returns.to_numpy()).all())
        np.testing.assert_allclose(result.turnover.iloc[0].to_numpy(), [1.0, 1.0])
        self.assertEqual(result.metrics.loc["Minimum variance", "rebalances"], 8)
        weight_rows = result.rebalance_weights[["A", "B", "C"]].to_numpy(dtype=float)
        np.testing.assert_allclose(weight_rows.sum(axis=1), np.ones(len(weight_rows)), atol=1e-6)
        self.assertLessEqual(weight_rows.max(), 0.70 + 1e-7)
        optimized = result.rebalance_weights["strategy"] == "Minimum variance"
        optimized_rows = result.rebalance_weights.loc[optimized]
        self.assertTrue((optimized_rows["estimation_end"] < optimized_rows["Date"]).all())
        self.assertTrue(result.metrics["sharpe_ratio"].isna().all())


if __name__ == "__main__":
    unittest.main()
