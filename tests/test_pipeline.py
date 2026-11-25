import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from portfolio_optimization.config import RunConfig
from portfolio_optimization.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "JPM", "JNJ", "XOM", "PG", "NVDA"]


class PipelineTests(unittest.TestCase):
    def make_config(self, output: Path, risk_free_rate: float | None) -> RunConfig:
        return RunConfig(
            tickers=TICKERS,
            start_date="2023-01-01",
            end_date="2024-12-31",
            training_end="2023-12-31",
            budget=100000.0,
            risk_free_rate=risk_free_rate,
            max_weight=0.30,
            frontier_points=5,
            min_observations=200,
            estimation_window=252,
            rebalance_interval=63,
            price_file=str(PROJECT_ROOT / "data/processed/adjusted_prices.csv"),
            data_metadata_file=str(PROJECT_ROOT / "data/demo_data_metadata.json"),
            output_dir=str(output),
        )

    def test_optional_risk_free_mode_and_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            first = Path(temporary) / "first"
            second = Path(temporary) / "second"
            first_summary = run_pipeline(self.make_config(first, None))
            second_summary = run_pipeline(self.make_config(second, None))

            weights = pd.read_csv(first / "optimal_weights.csv")
            self.assertNotIn("max_sharpe_weight", weights.columns)
            self.assertAlmostEqual(weights["min_variance_weight"].sum(), 1.0, places=8)
            self.assertLessEqual(weights["min_variance_weight"].max(), 0.30 + 1e-8)
            self.assertNotIn("max_sharpe", first_summary["full_sample_portfolios"])
            self.assertIsNone(first_summary["risk_free_rate"])
            for strategy in first_summary["out_of_sample_metrics"].values():
                self.assertIsNone(strategy["sharpe_ratio"])

            for name in [
                "optimal_weights.csv",
                "efficient_frontier.csv",
                "out_of_sample_metrics.csv",
                "budget_allocations.csv",
                "summary.json",
                "optimal_weights.png",
                "out_of_sample_performance.png",
            ]:
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
            for name in [
                "optimal_weights.png",
                "efficient_frontier.png",
                "correlation_heatmap.png",
                "out_of_sample_performance.png",
            ]:
                self.assertGreater((first / name).stat().st_size, 10000)

    def test_risk_free_rate_enables_maximum_sharpe(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            output = Path(temporary) / "with_rate"
            summary = run_pipeline(self.make_config(output, 0.02))
            weights = pd.read_csv(output / "optimal_weights.csv")
            self.assertIn("max_sharpe_weight", weights.columns)
            self.assertAlmostEqual(weights["max_sharpe_weight"].sum(), 1.0, places=8)
            self.assertLessEqual(weights["max_sharpe_weight"].max(), 0.30 + 1e-8)
            self.assertGreater(
                summary["full_sample_portfolios"]["max_sharpe"]["sharpe_ratio"],
                summary["full_sample_portfolios"]["min_variance"]["sharpe_ratio"],
            )
            self.assertTrue(np.isfinite(pd.read_csv(output / "out_of_sample_metrics.csv")["sharpe_ratio"]).all())
            allocation = pd.read_csv(output / "budget_allocations.csv")
            self.assertEqual(set(allocation["strategy"]), {"Minimum variance", "Maximum Sharpe"})

    def test_percentage_risk_free_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "annual decimal"):
            self.make_config(Path("unused"), 2.0).validate()


if __name__ == "__main__":
    unittest.main()
