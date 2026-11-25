"""Deterministic tables, JSON summaries, and publication-style figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from portfolio_optimization.allocation import BudgetAllocation
from portfolio_optimization.estimation import MomentEstimates
from portfolio_optimization.evaluation import BacktestResult
from portfolio_optimization.optimization import PortfolioResult


_STRATEGY_KEYS = {
    "Minimum variance": "min_variance",
    "Maximum Sharpe": "max_sharpe",
    "Maximum return": "max_return",
    "Equal weight": "equal_weight",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def _write_json(value: Any, path: Path) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def _save_csv(frame: pd.DataFrame, path: Path, index: bool = True) -> None:
    frame.to_csv(path, index=index, float_format="%.10f", date_format="%Y-%m-%d")


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": "portfolio-optimization"},
    )
    plt.close(figure)


def _weight_figure(weights: pd.DataFrame, path: Path) -> None:
    tickers = list(weights.index)
    y = np.arange(len(tickers))
    strategies = [column for column in ["min_variance_weight", "max_sharpe_weight"] if column in weights]
    colors = {"min_variance_weight": "#176B87", "max_sharpe_weight": "#E07A3F"}
    labels = {"min_variance_weight": "Minimum variance", "max_sharpe_weight": "Maximum Sharpe"}
    figure, axis = plt.subplots(figsize=(10, 6.5))
    height = 0.36 if len(strategies) == 2 else 0.58
    for index, strategy in enumerate(strategies):
        offset = (index - (len(strategies) - 1) / 2.0) * height
        bars = axis.barh(
            y + offset,
            weights[strategy] * 100.0,
            height=height,
            color=colors[strategy],
            label=labels[strategy],
        )
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in weights[strategy]], padding=3, fontsize=8)
    if "equal_weight" in weights:
        equal = float(weights["equal_weight"].iloc[0] * 100.0)
        axis.axvline(equal, color="#666666", linestyle="--", linewidth=1.2, label="Equal weight")
    axis.set_yticks(y, tickers)
    axis.invert_yaxis()
    axis.set_xlabel("Portfolio weight (%)")
    axis.set_title("Optimal full-sample weights")
    axis.grid(axis="x", alpha=0.20)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right")
    axis.set_xlim(left=0.0)
    figure.tight_layout()
    _save_figure(figure, path)


def _frontier_figure(
    frontier: pd.DataFrame,
    portfolios: dict[str, PortfolioResult],
    path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.plot(
        frontier["volatility"] * 100.0,
        frontier["expected_return"] * 100.0,
        color="#176B87",
        linewidth=2.0,
        label="Efficient frontier",
    )
    styles = {
        "Minimum variance": ("#176B87", "o"),
        "Maximum Sharpe": ("#E07A3F", "*"),
        "Maximum return": ("#7C4D9E", "s"),
        "Equal weight": ("#555555", "D"),
    }
    for label, portfolio in portfolios.items():
        color, marker = styles[label]
        axis.scatter(
            portfolio.volatility * 100.0,
            portfolio.expected_return * 100.0,
            s=95 if label == "Maximum Sharpe" else 55,
            color=color,
            marker=marker,
            label=label,
            zorder=4,
        )
    axis.set_xlabel("Annualized volatility (%)")
    axis.set_ylabel("Historical annualized expected return (%)")
    axis.set_title("Long-only efficient frontier — full-sample estimates")
    axis.grid(alpha=0.22)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    _save_figure(figure, path)


def _correlation_figure(correlation: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 8.5))
    image = axis.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    tickers = list(correlation.columns)
    axis.set_xticks(np.arange(len(tickers)), tickers, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(tickers)), tickers)
    for row in range(len(tickers)):
        for column in range(len(tickers)):
            value = float(correlation.iloc[row, column])
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if abs(value) > 0.55 else "#222222",
            )
    axis.set_title("Return correlation matrix — full sample")
    figure.colorbar(image, ax=axis, shrink=0.80, label="Correlation")
    figure.tight_layout()
    _save_figure(figure, path)


def _performance_figure(backtest: BacktestResult, path: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    colors = {"Minimum variance": "#176B87", "Maximum Sharpe": "#E07A3F", "Equal weight": "#555555"}
    for strategy in backtest.wealth.columns:
        wealth = backtest.wealth[strategy]
        axes[0].plot(wealth.index, wealth.to_numpy(), label=strategy, linewidth=1.8, color=colors[strategy])
        running_max = np.maximum.accumulate(np.concatenate([[1.0], wealth.to_numpy()]))[1:]
        drawdown = wealth.to_numpy() / running_max - 1.0
        axes[1].plot(wealth.index, drawdown * 100.0, label=strategy, linewidth=1.3, color=colors[strategy])
    axes[0].axhline(1.0, color="#999999", linewidth=0.8)
    axes[0].set_ylabel("Growth of $1")
    axes[0].set_title("Walk-forward out-of-sample performance")
    axes[0].legend(frameon=False)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")
    for axis in axes:
        axis.grid(alpha=0.20)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    _save_figure(figure, path)


def write_reports(
    output_dir: str | Path,
    config: dict,
    prices: pd.DataFrame,
    data_lineage: dict,
    split_metadata: dict,
    estimates: MomentEstimates,
    frontier: pd.DataFrame,
    frontier_weights: pd.DataFrame,
    portfolios: dict[str, PortfolioResult],
    allocations: dict[str, BudgetAllocation],
    backtest: BacktestResult,
) -> dict:
    """Write every user-facing output and return the JSON-safe summary."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tickers = list(estimates.expected_returns.index)
    weights = pd.DataFrame(index=pd.Index(tickers, name="ticker"))
    for label, portfolio in portfolios.items():
        if label in {"Minimum variance", "Maximum Sharpe", "Equal weight"}:
            column = "equal_weight" if label == "Equal weight" else f"{_STRATEGY_KEYS[label]}_weight"
            weights[column] = portfolio.weights
    for label, allocation in allocations.items():
        weights[f"{_STRATEGY_KEYS[label]}_target_allocation"] = allocation.table["target_allocation"]
    _save_csv(weights, output / "optimal_weights.csv")

    portfolio_metrics = pd.DataFrame(
        {label: portfolio.metrics() for label, portfolio in portfolios.items()}
    ).T
    portfolio_metrics.index.name = "strategy"
    _save_csv(portfolio_metrics.drop(columns=["label"]), output / "portfolio_summary.csv")
    _save_csv(frontier, output / "efficient_frontier.csv", index=False)
    _save_csv(frontier_weights, output / "efficient_frontier_weights.csv")
    _save_csv(estimates.covariance, output / "covariance_matrix.csv")
    _save_csv(estimates.correlation, output / "correlation_matrix.csv")
    asset_estimates = pd.DataFrame(
        {
            "historical_annualized_return": estimates.expected_returns,
            "annualized_volatility": np.sqrt(np.diag(estimates.covariance)),
        },
        index=pd.Index(tickers, name="ticker"),
    )
    _save_csv(asset_estimates, output / "asset_estimates.csv")

    if allocations:
        allocation_table = pd.concat(
            [
                allocation.table.assign(strategy=label).reset_index()
                for label, allocation in allocations.items()
            ],
            ignore_index=True,
        )
        columns = ["strategy"] + [column for column in allocation_table.columns if column != "strategy"]
        _save_csv(allocation_table[columns], output / "budget_allocations.csv", index=False)

    _save_csv(backtest.daily_returns, output / "out_of_sample_daily_returns.csv")
    _save_csv(backtest.wealth, output / "out_of_sample_wealth.csv")
    _save_csv(backtest.turnover, output / "out_of_sample_turnover.csv")
    _save_csv(backtest.rebalance_weights, output / "out_of_sample_rebalance_weights.csv", index=False)
    _save_csv(backtest.metrics, output / "out_of_sample_metrics.csv")
    _save_csv(prices, output / "price_snapshot.csv")
    _write_json(config, output / "config_snapshot.json")
    _write_json(data_lineage, output / "data_lineage.json")

    full_sample = {}
    for label, portfolio in portfolios.items():
        full_sample[_STRATEGY_KEYS[label]] = {
            **portfolio.metrics(),
            "weights": {ticker: float(value) for ticker, value in portfolio.weights.items()},
        }
    budget_summary = {
        _STRATEGY_KEYS[label]: {
            "budget": allocation.budget,
            "whole_share_investment": allocation.whole_share_investment,
            "residual_cash": allocation.residual_cash,
        }
        for label, allocation in allocations.items()
    }
    summary = {
        "project": "Real-data long-only portfolio optimization",
        "data": {
            "provider": data_lineage.get("provider"),
            "price_observations": int(len(prices)),
            "return_observations": int(len(prices) - 1),
            "assets": tickers,
            "first_price_date": prices.index.min().date().isoformat(),
            "last_price_date": prices.index.max().date().isoformat(),
        },
        "sample_split": split_metadata,
        "estimation_diagnostics": estimates.diagnostics,
        "risk_free_rate": config["risk_free_rate"],
        "maximum_weight": config["max_weight"],
        "full_sample_portfolios": full_sample,
        "budget_allocations": budget_summary,
        "out_of_sample_metrics": {
            _STRATEGY_KEYS[str(strategy)]: {
                key: value for key, value in row.items()
            }
            for strategy, row in backtest.metrics.to_dict(orient="index").items()
        },
        "method_notes": [
            "Full-sample optimal weights are separate from walk-forward out-of-sample portfolios.",
            "Expected returns are historical sample means and are especially uncertain.",
            "The optional risk-free rate enables maximum-Sharpe optimization and Sharpe metrics.",
            "Whole-share quantities use floor rounding, not integer optimization.",
            "Backtests exclude transaction costs, taxes, and market impact.",
            "Historical results are educational and are not investment advice.",
        ],
    }
    _write_json(summary, output / "summary.json")

    _weight_figure(weights, output / "optimal_weights.png")
    _frontier_figure(frontier, portfolios, output / "efficient_frontier.png")
    _correlation_figure(estimates.correlation, output / "correlation_heatmap.png")
    _performance_figure(backtest, output / "out_of_sample_performance.png")
    return _json_safe(summary)
