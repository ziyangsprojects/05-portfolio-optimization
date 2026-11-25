"""Translate percentage weights into budget and approximate share allocations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BudgetAllocation:
    table: pd.DataFrame
    budget: float
    whole_share_investment: float
    residual_cash: float


def allocate_budget(
    weights: pd.Series,
    budget: float,
    latest_prices: pd.Series,
) -> BudgetAllocation:
    """Allocate a budget and round each position down to whole shares.

    The percentage weights come from the continuous convex optimization. Whole
    shares are a separate floor-rounding step, not an integer re-optimization.
    """

    if not np.isfinite(budget) or budget <= 0.0:
        raise ValueError("Budget must be a positive finite number.")
    clean_weights = weights.astype(float).copy()
    if clean_weights.isna().any() or (clean_weights < 0.0).any():
        raise ValueError("Weights must be complete and nonnegative.")
    if not np.isclose(clean_weights.sum(), 1.0, atol=1e-7):
        raise ValueError("Weights must sum to one before budget allocation.")
    prices = latest_prices.reindex(clean_weights.index).astype(float)
    if prices.isna().any() or (prices <= 0.0).any() or not np.isfinite(prices).all():
        raise ValueError("Every asset needs a positive finite latest price.")

    target_allocation = clean_weights * float(budget)
    fractional_shares = target_allocation / prices
    whole_shares = np.floor(fractional_shares + 1e-12).astype(int)
    whole_share_value = whole_shares * prices
    residual_cash = float(budget - whole_share_value.sum())
    if residual_cash < -1e-6:
        raise RuntimeError("Whole-share allocation exceeded the budget.")
    residual_cash = max(0.0, residual_cash)

    table = pd.DataFrame(
        {
            "ticker": clean_weights.index,
            "weight": clean_weights.to_numpy(),
            "target_allocation": target_allocation.to_numpy(),
            "latest_adjusted_price": prices.to_numpy(),
            "fractional_shares": fractional_shares.to_numpy(),
            "whole_shares": whole_shares.to_numpy(),
            "whole_share_value": whole_share_value.to_numpy(),
            "unallocated_vs_target": (target_allocation - whole_share_value).to_numpy(),
        }
    ).set_index("ticker", drop=True)
    return BudgetAllocation(
        table=table,
        budget=float(budget),
        whole_share_investment=float(whole_share_value.sum()),
        residual_cash=residual_cash,
    )
