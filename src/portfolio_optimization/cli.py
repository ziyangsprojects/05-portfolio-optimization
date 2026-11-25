"""Command-line entry point: tickers in, optimal weights and reports out."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from portfolio_optimization.config import RunConfig, load_json_config
from portfolio_optimization.data import MarketDataError
from portfolio_optimization.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portfolio-optimize",
        description=(
            "Download adjusted prices and compute long-only minimum-variance, "
            "efficient-frontier, and optional maximum-Sharpe weights."
        ),
    )
    parser.add_argument("--config", type=Path, help="JSON configuration; CLI values override it.")
    parser.add_argument("--tickers", nargs="+", help="Ticker symbols, for example AAPL MSFT SAP.DE.")
    parser.add_argument("--budget", type=float, help="Optional cash budget for allocations and whole shares.")
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        help="Optional annual decimal, for example 0.02. Omit to disable maximum Sharpe and Sharpe metrics.",
    )
    parser.add_argument(
        "--disable-sharpe",
        action="store_true",
        help="Override a configured risk-free rate and omit maximum-Sharpe outputs.",
    )
    parser.add_argument("--start-date", help="Download start date, YYYY-MM-DD.")
    parser.add_argument("--end-date", help="Optional exclusive download end date, YYYY-MM-DD.")
    parser.add_argument("--training-end", help="Optional final training date for the OOS split.")
    parser.add_argument("--training-fraction", type=float, help="Used only when training-end is omitted.")
    parser.add_argument("--max-weight", type=float, help="Maximum asset weight; 1.0 means no extra cap.")
    parser.add_argument("--frontier-points", type=int)
    parser.add_argument("--min-observations", type=int)
    parser.add_argument("--estimation-window", type=int, help="Trailing daily returns per OOS rebalance.")
    parser.add_argument("--rebalance-interval", type=int, help="Trading days between OOS rebalances.")
    parser.add_argument("--annualization", type=int)
    parser.add_argument("--price-file", help="Optional frozen adjusted-price CSV; no table is required otherwise.")
    parser.add_argument("--data-metadata-file", help="Optional source metadata belonging to price-file.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Ignore a configured price snapshot and download fresh real data.",
    )
    parser.add_argument("--output", dest="output_dir", help="Report directory.")
    return parser


def make_config(arguments: argparse.Namespace, parser: argparse.ArgumentParser) -> RunConfig:
    values = load_json_config(arguments.config) if arguments.config else {}
    cli_fields = [
        "tickers",
        "budget",
        "risk_free_rate",
        "start_date",
        "end_date",
        "training_end",
        "training_fraction",
        "max_weight",
        "frontier_points",
        "min_observations",
        "estimation_window",
        "rebalance_interval",
        "annualization",
        "price_file",
        "data_metadata_file",
        "output_dir",
    ]
    for field in cli_fields:
        value = getattr(arguments, field)
        if value is not None:
            values[field] = value
    if arguments.disable_sharpe:
        values["risk_free_rate"] = None
    if arguments.download:
        values["price_file"] = None
        values["data_metadata_file"] = None
    if not values.get("tickers"):
        parser.error("provide --tickers ... or a --config file containing tickers")
    return RunConfig(**values).validate()


def _print_results(config: RunConfig) -> None:
    output = Path(config.output_dir)
    weights = pd.read_csv(output / "optimal_weights.csv").set_index("ticker")
    weight_columns = [column for column in weights.columns if column.endswith("_weight") or column == "equal_weight"]
    print("\nOPTIMAL FULL-SAMPLE WEIGHTS")
    print(
        weights[weight_columns].to_string(
            formatters={column: lambda value: f"{value:.2%}" for column in weight_columns}
        )
    )
    metrics = pd.read_csv(output / "out_of_sample_metrics.csv").set_index("strategy")
    display_columns = [
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "max_drawdown",
        "annualized_one_way_turnover",
    ]
    if config.risk_free_rate is None:
        display_columns.remove("sharpe_ratio")
    formatters = {
        column: (lambda value: f"{value:.2%}")
        for column in display_columns
        if column != "sharpe_ratio"
    }
    if "sharpe_ratio" in display_columns:
        formatters["sharpe_ratio"] = lambda value: f"{value:.3f}"
    print("\nWALK-FORWARD OUT-OF-SAMPLE METRICS")
    print(metrics[display_columns].to_string(formatters=formatters))
    if config.budget is not None:
        print(f"\nBudget allocations: {output / 'budget_allocations.csv'}")
    print(f"\nPrimary weight table: {output / 'optimal_weights.csv'}")
    print(f"All reports: {output.resolve()}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        config = make_config(arguments, parser)
        run_pipeline(config)
        _print_results(config)
    except (ValueError, MarketDataError, RuntimeError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
