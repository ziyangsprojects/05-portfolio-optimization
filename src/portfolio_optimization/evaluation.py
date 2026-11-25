"""Walk-forward portfolio evaluation without look-ahead or random splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_optimization.estimation import estimate_moments
from portfolio_optimization.optimization import maximum_sharpe, minimum_variance


@dataclass(frozen=True)
class BacktestResult:
    daily_returns: pd.DataFrame
    wealth: pd.DataFrame
    turnover: pd.DataFrame
    rebalance_weights: pd.DataFrame
    metrics: pd.DataFrame


def performance_metrics(
    returns: pd.Series,
    turnover: pd.Series,
    annualization: int = 252,
    risk_free_rate: float | None = None,
    rebalance_count: int = 0,
) -> dict:
    """Compute geometric return, volatility, drawdown, Sharpe, and turnover."""

    clean = returns.dropna().astype(float)
    if len(clean) < 2 or not np.isfinite(clean).all():
        raise ValueError("At least two finite portfolio returns are required.")
    if (clean <= -1.0).any():
        raise ValueError("A long-only fully invested portfolio cannot return -100% or less daily.")
    wealth = (1.0 + clean).cumprod()
    total_return = float(wealth.iloc[-1] - 1.0)
    annualized_return = float((1.0 + total_return) ** (annualization / len(clean)) - 1.0)
    annualized_volatility = float(clean.std(ddof=1) * np.sqrt(annualization))
    sharpe = None
    if risk_free_rate is not None:
        if annualized_volatility <= 0.0:
            sharpe = np.nan
        else:
            sharpe = float((clean.mean() * annualization - risk_free_rate) / annualized_volatility)
    running_max = np.maximum.accumulate(np.concatenate([[1.0], wealth.to_numpy()]))[1:]
    drawdown = wealth.to_numpy() / running_max - 1.0
    aligned_turnover = turnover.reindex(clean.index).fillna(0.0)
    return {
        "observations": int(len(clean)),
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(drawdown.min()),
        "annualized_one_way_turnover": float(
            aligned_turnover.sum() * annualization / len(clean)
        ),
        "rebalances": int(rebalance_count),
    }


def run_walk_forward(
    all_returns: pd.DataFrame,
    test_returns: pd.DataFrame,
    max_weight: float | None = None,
    risk_free_rate: float | None = None,
    annualization: int = 252,
    estimation_window: int = 252,
    rebalance_interval: int = 21,
    min_estimation_observations: int = 60,
) -> BacktestResult:
    """Rebalance using only returns strictly before each test trading date.

    The equal-weight benchmark follows the same rebalance calendar. Portfolio
    weights drift with asset returns between rebalances. One-way turnover
    includes an initial transfer from cash and subsequent buys/sells after
    drift. Transaction costs, taxes, and market impact are not deducted.
    """

    if estimation_window < min_estimation_observations:
        raise ValueError("estimation_window must be at least min_estimation_observations.")
    if rebalance_interval <= 0:
        raise ValueError("rebalance_interval must be positive.")
    if test_returns.empty or not test_returns.index.is_monotonic_increasing:
        raise ValueError("Test returns must be non-empty and chronologically sorted.")
    if not test_returns.index.isin(all_returns.index).all():
        raise ValueError("Every test date must exist in the complete return history.")

    tickers = list(all_returns.columns)
    strategies = ["Minimum variance", "Equal weight"]
    if risk_free_rate is not None:
        strategies.insert(1, "Maximum Sharpe")
    rebalance_dates = list(test_returns.index[::rebalance_interval])
    schedules: dict[str, list[pd.Series]] = {strategy: [] for strategy in strategies}
    diagnostics: list[dict] = []

    for date in rebalance_dates:
        history = all_returns.loc[all_returns.index < date].tail(estimation_window)
        if len(history) < min_estimation_observations:
            raise ValueError(
                f"Only {len(history)} observations available before {date.date()}; "
                f"need {min_estimation_observations}."
            )
        estimates = estimate_moments(
            history,
            annualization=annualization,
            min_observations=min_estimation_observations,
        )
        minimum = minimum_variance(
            estimates.expected_returns,
            estimates.covariance,
            max_weight=max_weight,
            risk_free_rate=risk_free_rate,
        )
        schedules["Minimum variance"].append(minimum.weights.rename(date))
        diagnostics.append(
            {
                "Date": date,
                "strategy": "Minimum variance",
                "estimation_start": history.index.min(),
                "estimation_end": history.index.max(),
                "estimation_observations": len(history),
                "expected_return": minimum.expected_return,
                "expected_volatility": minimum.volatility,
                "diagonal_ridge_added": estimates.diagnostics["diagonal_ridge_added"],
            }
        )
        if risk_free_rate is not None:
            sharpe = maximum_sharpe(
                estimates.expected_returns,
                estimates.covariance,
                risk_free_rate=risk_free_rate,
                max_weight=max_weight,
            )
            schedules["Maximum Sharpe"].append(sharpe.weights.rename(date))
            diagnostics.append(
                {
                    "Date": date,
                    "strategy": "Maximum Sharpe",
                    "estimation_start": history.index.min(),
                    "estimation_end": history.index.max(),
                    "estimation_observations": len(history),
                    "expected_return": sharpe.expected_return,
                    "expected_volatility": sharpe.volatility,
                    "diagonal_ridge_added": estimates.diagnostics["diagonal_ridge_added"],
                }
            )
        schedules["Equal weight"].append(
            pd.Series(np.repeat(1.0 / len(tickers), len(tickers)), index=tickers, name=date)
        )

    daily_returns = pd.DataFrame(index=test_returns.index, columns=strategies, dtype=float)
    turnover_frames = pd.DataFrame(0.0, index=test_returns.index, columns=strategies)
    rebalance_records: list[pd.DataFrame] = []

    for strategy in strategies:
        schedule = pd.DataFrame(schedules[strategy]).reindex(columns=tickers)
        schedule.index = pd.DatetimeIndex(schedule.index)
        schedule.index.name = "Date"
        strategy_records = schedule.copy()
        strategy_records.insert(0, "strategy", strategy)
        rebalance_records.append(strategy_records.reset_index())

        current_weights = pd.Series(0.0, index=tickers)
        current_cash = 1.0
        for date, asset_returns in test_returns.iterrows():
            daily_turnover = 0.0
            if date in schedule.index:
                new_weights = schedule.loc[date].astype(float)
                new_cash = 0.0
                daily_turnover = 0.5 * float(
                    (new_weights - current_weights).abs().sum()
                    + abs(new_cash - current_cash)
                )
                current_weights = new_weights
                current_cash = new_cash
            portfolio_return = float(current_weights @ asset_returns.astype(float))
            if portfolio_return <= -1.0:
                raise RuntimeError(f"{strategy} lost 100% or more on {date.date()}.")
            daily_returns.loc[date, strategy] = portfolio_return
            turnover_frames.loc[date, strategy] = daily_turnover
            denominator = 1.0 + portfolio_return
            current_weights = current_weights * (1.0 + asset_returns.astype(float)) / denominator
            current_cash /= denominator

    rebalance_weights = pd.concat(rebalance_records, ignore_index=True)
    rebalance_weights = rebalance_weights.merge(
        pd.DataFrame(diagnostics)[["Date", "strategy", "estimation_start", "estimation_end", "estimation_observations"]],
        on=["Date", "strategy"],
        how="left",
    )
    wealth = (1.0 + daily_returns).cumprod()
    metrics = pd.DataFrame(
        {
            strategy: performance_metrics(
                daily_returns[strategy],
                turnover_frames[strategy],
                annualization=annualization,
                risk_free_rate=risk_free_rate,
                rebalance_count=len(rebalance_dates),
            )
            for strategy in strategies
        }
    ).T
    metrics.index.name = "strategy"
    return BacktestResult(
        daily_returns=daily_returns,
        wealth=wealth,
        turnover=turnover_frames,
        rebalance_weights=rebalance_weights,
        metrics=metrics,
    )
