"""Market-data download, validation, alignment, and reproducible snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf


_TICKER_PATTERN = re.compile(r"^[A-Z0-9^][A-Z0-9.^=_-]*$")


class MarketDataError(RuntimeError):
    """Raised when market data cannot be downloaded or validated safely."""


@dataclass(frozen=True)
class PriceData:
    """A cleaned, complete-case adjusted-price matrix and its lineage."""

    prices: pd.DataFrame
    metadata: dict


def validate_tickers(tickers: Iterable[str]) -> list[str]:
    """Normalize ticker symbols and reject empty, duplicate, or invalid inputs."""

    normalized = [str(ticker).strip().upper() for ticker in tickers]
    if len(normalized) < 2:
        raise ValueError("At least two ticker symbols are required.")
    if any(not ticker or not _TICKER_PATTERN.fullmatch(ticker) for ticker in normalized):
        raise ValueError(
            "Tickers may contain letters, digits, '.', '-', '^', '=', and '_', "
            "for example AAPL, SAP.DE, BRK-B, or 0700.HK."
        )
    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate ticker symbols are not allowed.")
    return normalized


def _extract_adjusted_close(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Extract auto-adjusted close prices across yfinance column layouts."""

    if raw.empty:
        raise MarketDataError("The provider returned no observations.")
    if isinstance(raw.columns, pd.MultiIndex):
        close_levels = [
            level
            for level in range(raw.columns.nlevels)
            if "Close" in set(raw.columns.get_level_values(level))
        ]
        if not close_levels:
            raise MarketDataError("The provider response contains no Close field.")
        prices = raw.xs("Close", level=close_levels[0], axis=1, drop_level=True)
    else:
        if "Close" not in raw.columns:
            raise MarketDataError("The provider response contains no Close field.")
        if len(tickers) != 1:
            raise MarketDataError("The multi-ticker response has an unexpected format.")
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    prices.columns = [str(column).upper() for column in prices.columns]
    missing = [ticker for ticker in tickers if ticker not in prices.columns]
    if missing:
        raise MarketDataError(f"No price columns returned for: {', '.join(missing)}")
    return prices.loc[:, tickers]


def clean_price_data(
    prices: pd.DataFrame,
    tickers: Iterable[str],
    min_observations: int = 500,
    max_missing_fraction: float = 0.10,
) -> PriceData:
    """Validate positive prices and align assets using complete common dates.

    Histories are trimmed to the overlap between every asset's first and last
    valid observation. Dates with an interior missing asset price are removed,
    never filled with invented values. Excessive interior missingness is an
    explicit error rather than a silent change to the investment universe.
    """

    normalized = validate_tickers(tickers)
    if min_observations < 30:
        raise ValueError("min_observations must be at least 30.")
    if not 0.0 <= max_missing_fraction < 1.0:
        raise ValueError("max_missing_fraction must be in [0, 1).")

    clean = prices.copy()
    clean.columns = [str(column).upper() for column in clean.columns]
    missing_columns = [ticker for ticker in normalized if ticker not in clean.columns]
    if missing_columns:
        raise MarketDataError(f"Missing ticker columns: {', '.join(missing_columns)}")
    clean = clean.loc[:, normalized]
    if clean.columns.has_duplicates:
        raise MarketDataError("Duplicate price columns are not allowed.")

    try:
        dates = pd.to_datetime(clean.index, errors="raise")
    except (TypeError, ValueError) as exc:
        raise MarketDataError("The price index contains invalid dates.") from exc
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)
    clean.index = pd.DatetimeIndex(dates).normalize()
    clean = clean.sort_index()
    if clean.index.has_duplicates:
        raise MarketDataError("Duplicate trading dates are not allowed.")

    clean = clean.apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan)
    nonpositive = (clean <= 0.0) & clean.notna()
    if nonpositive.any().any():
        raise MarketDataError("All supplied prices must be strictly positive.")

    empty_tickers = [ticker for ticker in normalized if clean[ticker].notna().sum() == 0]
    if empty_tickers:
        raise MarketDataError(
            f"No valid observations returned for: {', '.join(empty_tickers)}. "
            "Check ticker symbols and exchange suffixes."
        )

    first_valid = {ticker: clean[ticker].first_valid_index() for ticker in normalized}
    last_valid = {ticker: clean[ticker].last_valid_index() for ticker in normalized}
    common_start = max(first_valid.values())
    common_end = min(last_valid.values())
    if common_start is None or common_end is None or common_start >= common_end:
        raise MarketDataError("The ticker histories have no usable common date range.")

    overlap = clean.loc[common_start:common_end]
    complete = overlap.dropna(how="any")
    dropped_dates = int(len(overlap) - len(complete))
    missing_fraction = dropped_dates / len(overlap) if len(overlap) else 1.0
    if len(complete) < min_observations:
        raise MarketDataError(
            f"Only {len(complete)} complete common observations remain; "
            f"at least {min_observations} are required. The assets may have "
            "unequal histories or incompatible trading calendars."
        )
    if missing_fraction > max_missing_fraction:
        raise MarketDataError(
            f"{missing_fraction:.1%} of dates inside the common history have "
            f"missing asset prices, above the {max_missing_fraction:.1%} limit."
        )

    metadata = {
        "price_field": "Yahoo Finance auto-adjusted Close (split/dividend adjusted by yfinance)",
        "tickers": normalized,
        "requested_rows": int(len(clean)),
        "overlap_rows": int(len(overlap)),
        "complete_rows": int(len(complete)),
        "dropped_interior_dates": dropped_dates,
        "interior_missing_fraction": float(missing_fraction),
        "common_start": complete.index.min().date().isoformat(),
        "common_end": complete.index.max().date().isoformat(),
        "per_ticker_original_history": {
            ticker: {
                "first_valid_date": first_valid[ticker].date().isoformat(),
                "last_valid_date": last_valid[ticker].date().isoformat(),
                "valid_observations": int(clean[ticker].notna().sum()),
            }
            for ticker in normalized
        },
    }
    complete.index.name = "Date"
    return PriceData(prices=complete.astype(float), metadata=metadata)


def fetch_market_data(
    tickers: Iterable[str],
    start_date: str,
    end_date: str | None = None,
    min_observations: int = 500,
) -> PriceData:
    """Download real adjusted daily prices through yfinance.

    ``end_date`` follows yfinance's exclusive-end convention. No synthetic or
    alternative data are substituted if downloading fails.
    """

    normalized = validate_tickers(tickers)
    try:
        raw = yf.download(
            tickers=normalized,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            actions=False,
            progress=False,
            group_by="column",
            threads=False,
            timeout=30,
        )
    except Exception as exc:
        raise MarketDataError(
            f"Yahoo Finance download failed: {exc}. No synthetic data were substituted."
        ) from exc
    prices = _extract_adjusted_close(raw, normalized)
    result = clean_price_data(prices, normalized, min_observations=min_observations)
    result.metadata.update(
        {
            "provider": "Yahoo Finance",
            "downloader": "yfinance",
            "downloader_version": yf.__version__,
            "auto_adjust": True,
            "requested_start": start_date,
            "requested_end_exclusive": end_date,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    return result


def load_price_snapshot(
    path: str | Path,
    tickers: Iterable[str],
    min_observations: int = 500,
) -> PriceData:
    """Load and revalidate a previously saved adjusted-price snapshot."""

    source = Path(path)
    if not source.exists():
        raise MarketDataError(f"Price snapshot not found: {source}")
    prices = pd.read_csv(source, index_col="Date")
    result = clean_price_data(prices, tickers, min_observations=min_observations)
    result.metadata.update(
        {
            "provider": "Frozen adjusted-price snapshot",
            "snapshot_path": str(source),
        }
    )
    return result


def save_price_snapshot(result: PriceData, path: str | Path) -> None:
    """Save a complete adjusted-price matrix as a portable CSV snapshot."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.prices.to_csv(destination, index_label="Date", float_format="%.10f")


def save_metadata(metadata: dict, path: str | Path) -> None:
    """Write stable, human-readable data lineage metadata."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
