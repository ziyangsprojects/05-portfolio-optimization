"""Download and freeze the real-price demonstration snapshot."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from portfolio_optimization.data import (  # noqa: E402
    fetch_market_data,
    save_metadata,
    save_price_snapshot,
)


TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "JPM", "JNJ", "XOM", "PG", "NVDA"]
START = "2023-01-01"
END_EXCLUSIVE = "2025-01-01"


def main() -> None:
    result = fetch_market_data(TICKERS, START, END_EXCLUSIVE, min_observations=200)
    save_price_snapshot(result, PROJECT_ROOT / "data/processed/adjusted_prices.csv")
    save_metadata(result.metadata, PROJECT_ROOT / "data/demo_data_metadata.json")
    print(f"Downloader: {result.metadata['downloader']} {result.metadata['downloader_version']}")
    print(f"Adjusted-price matrix: {result.prices.shape[0]} dates x {result.prices.shape[1]} assets")
    print(f"Date range: {result.prices.index.min().date()} to {result.prices.index.max().date()}")
    print(f"Missing values after alignment: {int(result.prices.isna().sum().sum())}")
    print("Latest adjusted prices:")
    print(result.prices.iloc[-1].to_string(float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
