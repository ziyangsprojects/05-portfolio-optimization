import unittest

import numpy as np
import pandas as pd

from portfolio_optimization.data import MarketDataError, clean_price_data, validate_tickers
from portfolio_optimization.estimation import (
    calculate_simple_returns,
    chronological_split,
    estimate_moments,
)


class DataValidationTests(unittest.TestCase):
    def test_ticker_normalization_and_duplicates(self) -> None:
        self.assertEqual(validate_tickers([" aapl ", "sap.de", "BRK-B"]), ["AAPL", "SAP.DE", "BRK-B"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_tickers(["AAPL", "aapl"])
        with self.assertRaisesRegex(ValueError, "At least two"):
            validate_tickers(["AAPL"])

    def test_complete_common_history_and_metadata(self) -> None:
        dates = pd.bdate_range("2020-01-01", periods=45)
        prices = pd.DataFrame({"A": np.arange(45) + 100.0, "B": np.arange(45) + 200.0}, index=dates)
        prices.iloc[:5, 0] = np.nan
        prices.iloc[10, 1] = np.nan
        result = clean_price_data(prices, ["A", "B"], min_observations=30)
        self.assertEqual(len(result.prices), 39)
        self.assertEqual(result.prices.index.min(), dates[5])
        self.assertNotIn(dates[10], result.prices.index)
        self.assertEqual(result.metadata["dropped_interior_dates"], 1)
        self.assertFalse(result.prices.isna().any().any())

    def test_empty_ticker_is_an_explicit_error(self) -> None:
        dates = pd.bdate_range("2020-01-01", periods=35)
        prices = pd.DataFrame({"A": np.arange(35) + 100.0, "B": np.nan}, index=dates)
        with self.assertRaisesRegex(MarketDataError, "No valid observations"):
            clean_price_data(prices, ["A", "B"], min_observations=30)

    def test_nonpositive_prices_are_rejected(self) -> None:
        dates = pd.bdate_range("2020-01-01", periods=35)
        prices = pd.DataFrame({"A": np.arange(35) + 100.0, "B": np.arange(35) + 200.0}, index=dates)
        prices.iloc[4, 1] = 0.0
        with self.assertRaisesRegex(MarketDataError, "strictly positive"):
            clean_price_data(prices, ["A", "B"], min_observations=30)


class EstimationTests(unittest.TestCase):
    def test_simple_returns(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=3)
        prices = pd.DataFrame({"A": [100.0, 110.0, 99.0], "B": [50.0, 55.0, 60.5]}, index=dates)
        returns = calculate_simple_returns(prices)
        np.testing.assert_allclose(returns["A"].to_numpy(), [0.10, -0.10], atol=1e-12)
        np.testing.assert_allclose(returns["B"].to_numpy(), [0.10, 0.10], atol=1e-12)

    def test_chronological_split_has_no_overlap(self) -> None:
        returns = pd.DataFrame(
            {"A": np.linspace(-0.01, 0.02, 250), "B": np.linspace(0.0, 0.01, 250)},
            index=pd.bdate_range("2023-01-02", periods=250),
        )
        train, test, metadata = chronological_split(returns, min_train=100, min_test=50)
        self.assertEqual(len(train), 175)
        self.assertEqual(len(test), 75)
        self.assertLess(train.index.max(), test.index.min())
        self.assertEqual(metadata["training_observations"], 175)

    def test_singular_covariance_is_regularized_and_reported(self) -> None:
        base = np.sin(np.arange(100) / 7.0) * 0.01 + np.linspace(-0.005, 0.005, 100)
        returns = pd.DataFrame({"A": base, "B": 2.0 * base})
        result = estimate_moments(returns, min_observations=60)
        self.assertGreater(result.diagnostics["diagonal_ridge_added"], 0.0)
        self.assertGreater(np.linalg.eigvalsh(result.covariance.to_numpy()).min(), 0.0)
        self.assertEqual(result.expected_returns.shape, (2,))
        np.testing.assert_allclose(np.diag(result.correlation), np.ones(2), atol=1e-12)

    def test_insufficient_split_is_rejected(self) -> None:
        returns = pd.DataFrame({"A": np.zeros(100), "B": np.zeros(100)}, index=pd.bdate_range("2023-01-01", periods=100))
        with self.assertRaisesRegex(ValueError, "Chronological split"):
            chronological_split(returns, min_train=80, min_test=30)


if __name__ == "__main__":
    unittest.main()
