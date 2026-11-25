"""Assemble the verified Yahoo Finance API exports into one clean snapshot.

This is the exact fallback used for the committed demo after direct yfinance
access was rate-limited. It uses only real provider responses; no observations
are simulated, filled, or replaced.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from portfolio_optimization.data import (  # noqa: E402
    clean_price_data,
    save_price_snapshot,
)


TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "JPM", "JNJ", "XOM", "PG", "NVDA"]
RAW_DIR = PROJECT_ROOT / "data/raw/plugin"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    series = []
    source_files = {}
    currencies = {}
    for ticker in TICKERS:
        path = RAW_DIR / f"{ticker}.csv"
        frame = pd.read_csv(path)
        required = {"Date", "Close", "currency"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{ticker}: missing required columns {required - set(frame.columns)}")
        dates = pd.to_datetime(frame["Date"], utc=True, errors="raise").dt.tz_localize(None).dt.normalize()
        prices = pd.to_numeric(frame["Close"], errors="raise").to_numpy(dtype=float)
        series.append(pd.Series(prices, index=dates, name=ticker))
        source_files[ticker] = {"records": int(len(frame)), "sha256": sha256(path)}
        unique_currencies = sorted(frame["currency"].dropna().unique().tolist())
        currencies[ticker] = unique_currencies

    combined = pd.concat(series, axis=1).sort_index()
    result = clean_price_data(combined, TICKERS, min_observations=200)
    result.metadata.update(
        {
            "provider": "Yahoo Finance",
            "downloader": "Kimi agent-gw Yahoo Finance datasource",
            "source_api": "get_historical_stock_prices",
            "requested_start": "2023-01-01",
            "requested_end_exclusive": "2024-12-31",
            "interval": "1d",
            "price_field": "Close from the API's adjusted-price response",
            "adjustment_note": (
                "The export contains adjusted OHLC values and separate Dividends/Stock Splits "
                "columns, but no unadjusted Close/Adj Close pair for independent reconstruction."
            ),
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_files": source_files,
            "currencies": currencies,
            "synthetic_data": False,
        }
    )
    output = PROJECT_ROOT / "data/processed/adjusted_prices.csv"
    save_price_snapshot(result, output)
    result.metadata["processed_snapshot_sha256"] = sha256(output)
    metadata_path = PROJECT_ROOT / "data/demo_data_metadata.json"
    metadata_path.write_text(json.dumps(result.metadata, indent=2, sort_keys=True) + "\n")

    print(f"Real adjusted-price matrix: {result.prices.shape[0]} dates x {result.prices.shape[1]} assets")
    print(f"Date range: {result.prices.index.min().date()} to {result.prices.index.max().date()}")
    print(f"Missing values after alignment: {int(result.prices.isna().sum().sum())}")
    print(f"Processed snapshot SHA256: {result.metadata['processed_snapshot_sha256']}")
    print("Latest adjusted prices:")
    print(result.prices.iloc[-1].to_string(float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
