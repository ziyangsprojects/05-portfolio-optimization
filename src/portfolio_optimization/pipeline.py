"""End-to-end portfolio analysis orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_optimization.allocation import BudgetAllocation, allocate_budget
from portfolio_optimization.config import RunConfig
from portfolio_optimization.data import fetch_market_data, load_price_snapshot
from portfolio_optimization.estimation import (
    calculate_simple_returns,
    chronological_split,
    estimate_moments,
)
from portfolio_optimization.evaluation import run_walk_forward
from portfolio_optimization.optimization import (
    PortfolioResult,
    efficient_frontier,
    maximum_sharpe,
    portfolio_from_weights,
)
from portfolio_optimization.reporting import write_reports


def run_pipeline(config: RunConfig) -> dict:
    """Run real-data estimation, optimization, allocation, and evaluation."""

    config.validate()
    if config.price_file:
        price_data = load_price_snapshot(
            config.price_file,
            config.tickers,
            min_observations=config.min_observations,
        )
        data_lineage = dict(price_data.metadata)
        if config.data_metadata_file:
            original_lineage = json.loads(Path(config.data_metadata_file).read_text())
            data_lineage = {
                **original_lineage,
                "snapshot_loading": price_data.metadata,
            }
    else:
        price_data = fetch_market_data(
            config.tickers,
            config.start_date,
            config.end_date,
            min_observations=config.min_observations,
        )
        data_lineage = dict(price_data.metadata)

    prices = price_data.prices
    returns = calculate_simple_returns(prices)
    _, test_returns, split_metadata = chronological_split(
        returns,
        training_end=config.training_end,
        training_fraction=config.training_fraction,
    )

    # Final user-facing weights use all available observations. The backtest
    # below independently re-estimates weights using only past data at each
    # rebalance, so these full-sample weights are never presented as OOS results.
    estimates = estimate_moments(
        returns,
        annualization=config.annualization,
        min_observations=60,
    )
    frontier, frontier_weights, minimum, maximum = efficient_frontier(
        estimates.expected_returns,
        estimates.covariance,
        max_weight=config.max_weight,
        points=config.frontier_points,
        risk_free_rate=config.risk_free_rate,
    )
    portfolios: dict[str, PortfolioResult] = {"Minimum variance": minimum}
    if config.risk_free_rate is not None:
        portfolios["Maximum Sharpe"] = maximum_sharpe(
            estimates.expected_returns,
            estimates.covariance,
            risk_free_rate=config.risk_free_rate,
            max_weight=config.max_weight,
        )
    portfolios["Maximum return"] = maximum
    equal_weights = pd.Series(
        np.repeat(1.0 / len(config.tickers), len(config.tickers)),
        index=config.tickers,
        name="weight",
    )
    portfolios["Equal weight"] = portfolio_from_weights(
        "Equal weight",
        equal_weights,
        estimates.expected_returns,
        estimates.covariance,
        risk_free_rate=config.risk_free_rate,
    )

    allocations: dict[str, BudgetAllocation] = {}
    if config.budget is not None:
        latest_prices = prices.iloc[-1]
        for label in ["Minimum variance", "Maximum Sharpe"]:
            if label in portfolios:
                allocations[label] = allocate_budget(
                    portfolios[label].weights,
                    config.budget,
                    latest_prices,
                )

    backtest = run_walk_forward(
        returns,
        test_returns,
        max_weight=config.max_weight,
        risk_free_rate=config.risk_free_rate,
        annualization=config.annualization,
        estimation_window=config.estimation_window,
        rebalance_interval=config.rebalance_interval,
    )
    return write_reports(
        output_dir=config.output_dir,
        config=config.to_dict(),
        prices=prices,
        data_lineage=data_lineage,
        split_metadata=split_metadata,
        estimates=estimates,
        frontier=frontier,
        frontier_weights=frontier_weights,
        portfolios=portfolios,
        allocations=allocations,
        backtest=backtest,
    )
