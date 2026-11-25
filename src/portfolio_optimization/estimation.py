"""Return calculation, chronological samples, and covariance diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MomentEstimates:
    """Annualized sample moments estimated only from the supplied returns."""

    expected_returns: pd.Series
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    diagnostics: dict


def calculate_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert adjusted prices to simple daily returns without filling gaps."""

    if prices.empty or prices.shape[0] < 3:
        raise ValueError("At least three price rows are required.")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("Prices must have a sorted, unique DateTimeIndex.")
    if prices.isna().any().any() or not np.isfinite(prices.to_numpy(dtype=float)).all():
        raise ValueError("Prices must be complete and finite before return calculation.")
    if (prices <= 0.0).any().any():
        raise ValueError("Prices must be strictly positive.")
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Return calculation produced non-finite observations.")
    return returns.astype(float)


def chronological_split(
    returns: pd.DataFrame,
    training_end: str | None = None,
    training_fraction: float = 0.70,
    min_train: int = 126,
    min_test: int = 63,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split once in time, with no shuffling or test-set look-ahead."""

    if not 0.5 <= training_fraction <= 0.9:
        raise ValueError("training_fraction must be between 0.5 and 0.9.")
    if min_train < 30 or min_test < 20:
        raise ValueError("Minimum train/test sizes are 30 and 20 observations.")

    if training_end is None:
        split_position = int(np.floor(len(returns) * training_fraction))
        if split_position <= 0 or split_position >= len(returns):
            raise ValueError("The return history is too short to split chronologically.")
        train = returns.iloc[:split_position]
        test = returns.iloc[split_position:]
        rule = f"first {training_fraction:.0%} of observations"
    else:
        cutoff = pd.Timestamp(training_end)
        train = returns.loc[returns.index <= cutoff]
        test = returns.loc[returns.index > cutoff]
        rule = f"training returns on or before {cutoff.date().isoformat()}"

    if len(train) < min_train or len(test) < min_test:
        raise ValueError(
            f"Chronological split leaves {len(train)} training and {len(test)} test "
            f"observations; required minima are {min_train} and {min_test}."
        )
    if train.index.max() >= test.index.min():
        raise ValueError("Training and test samples overlap chronologically.")

    metadata = {
        "rule": rule,
        "training_observations": int(len(train)),
        "test_observations": int(len(test)),
        "training_start": train.index.min().date().isoformat(),
        "training_end": train.index.max().date().isoformat(),
        "test_start": test.index.min().date().isoformat(),
        "test_end": test.index.max().date().isoformat(),
    }
    return train.copy(), test.copy(), metadata


def estimate_moments(
    returns: pd.DataFrame,
    annualization: int = 252,
    min_observations: int = 60,
    min_eigenvalue_ratio: float = 1e-8,
) -> MomentEstimates:
    """Estimate annualized means/covariance and regularize only if necessary.

    The sample covariance of daily returns is annualized by 252. If it is
    singular or too ill-conditioned for stable quadratic optimization, a small
    documented diagonal ridge is added. The adjustment is reported explicitly.
    """

    if annualization <= 0:
        raise ValueError("annualization must be positive.")
    if len(returns) < min_observations:
        raise ValueError(
            f"At least {min_observations} return observations are required; got {len(returns)}."
        )
    if returns.isna().any().any() or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Returns must be complete and finite.")
    if not 0.0 < min_eigenvalue_ratio <= 1e-3:
        raise ValueError("min_eigenvalue_ratio must be in (0, 0.001].")

    expected_returns = returns.mean(axis=0) * annualization
    sample_covariance = returns.cov().to_numpy(dtype=float) * annualization
    sample_covariance = (sample_covariance + sample_covariance.T) / 2.0
    if np.diag(sample_covariance).min() <= 0.0:
        raise ValueError("Every asset must have strictly positive return variance.")

    eigenvalues = np.linalg.eigvalsh(sample_covariance)
    largest = float(eigenvalues[-1])
    smallest = float(eigenvalues[0])
    if largest <= 0.0 or not np.isfinite(eigenvalues).all():
        raise ValueError("The covariance matrix has invalid eigenvalues.")
    raw_condition = float(largest / smallest) if smallest > 0.0 else float("inf")
    ridge = max(0.0, min_eigenvalue_ratio * largest - smallest)
    covariance = sample_covariance + np.eye(len(returns.columns)) * ridge
    regularized_eigenvalues = np.linalg.eigvalsh(covariance)
    regularized_condition = float(regularized_eigenvalues[-1] / regularized_eigenvalues[0])

    covariance_frame = pd.DataFrame(
        covariance, index=returns.columns, columns=returns.columns
    )
    volatilities = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(volatilities, volatilities)
    correlation_frame = pd.DataFrame(
        correlation, index=returns.columns, columns=returns.columns
    ).clip(-1.0, 1.0)

    diagnostics = {
        "estimation_observations": int(len(returns)),
        "annualization": int(annualization),
        "smallest_sample_eigenvalue": smallest,
        "largest_sample_eigenvalue": largest,
        "sample_condition_number": raw_condition,
        "diagonal_ridge_added": float(ridge),
        "regularization_rule": (
            f"ridge = max(0, {min_eigenvalue_ratio} * largest_eigenvalue - smallest_eigenvalue)"
        ),
        "regularized_condition_number": regularized_condition,
    }
    return MomentEstimates(
        expected_returns=expected_returns.astype(float),
        covariance=covariance_frame,
        correlation=correlation_frame,
        diagnostics=diagnostics,
    )
