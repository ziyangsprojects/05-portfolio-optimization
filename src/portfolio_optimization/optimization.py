"""Long-only convex quadratic portfolio optimization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize


@dataclass(frozen=True)
class PortfolioResult:
    """A feasible portfolio and its annualized in-sample characteristics."""

    label: str
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float | None
    solver_message: str
    target_return: float | None = None

    def metrics(self) -> dict:
        return {
            "label": self.label,
            "expected_return": self.expected_return,
            "volatility": self.volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "target_return": self.target_return,
            "solver_message": self.solver_message,
        }


def _prepare_inputs(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    max_weight: float | None,
) -> tuple[np.ndarray, np.ndarray, float, list[str]]:
    if expected_returns.empty or expected_returns.hasnans:
        raise ValueError("Expected returns must be non-empty and finite.")
    names = [str(name) for name in expected_returns.index]
    if covariance.shape != (len(names), len(names)):
        raise ValueError("Covariance dimensions must match the expected-return vector.")
    if list(covariance.index) != list(expected_returns.index) or list(covariance.columns) != list(expected_returns.index):
        raise ValueError("Covariance labels must exactly match expected-return labels.")
    mu = expected_returns.to_numpy(dtype=float)
    cov = covariance.to_numpy(dtype=float)
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Optimization inputs must be finite.")
    if not np.allclose(cov, cov.T, atol=1e-10):
        raise ValueError("Covariance matrix must be symmetric.")
    if np.linalg.eigvalsh((cov + cov.T) / 2.0).min() <= 0.0:
        raise ValueError("Covariance matrix must be positive definite after regularization.")
    cap = 1.0 if max_weight is None else float(max_weight)
    if not 0.0 < cap <= 1.0:
        raise ValueError("max_weight must be in (0, 1].")
    if len(names) * cap < 1.0 - 1e-12:
        raise ValueError(
            f"A {cap:.1%} maximum weight makes a fully invested portfolio "
            f"impossible with {len(names)} assets; need at least {int(np.ceil(1.0 / cap))}."
        )
    return mu, cov, cap, names


def _feasible_start(mu: np.ndarray, cap: float, target_return: float | None = None) -> np.ndarray:
    equalities = [np.ones(len(mu))]
    right_hand_side = [1.0]
    if target_return is not None:
        equalities.append(mu)
        right_hand_side.append(float(target_return))
    result = linprog(
        c=np.zeros(len(mu)),
        A_eq=np.vstack(equalities),
        b_eq=np.asarray(right_hand_side),
        bounds=[(0.0, cap)] * len(mu),
        method="highs",
    )
    if not result.success:
        raise ValueError(f"No feasible portfolio exists for the requested constraints: {result.message}")
    return result.x


def _finalize_weights(weights: np.ndarray, names: list[str], cap: float) -> pd.Series:
    values = np.asarray(weights, dtype=float)
    if values.min() < -1e-7 or values.max() > cap + 1e-7:
        raise RuntimeError("Solver returned weights outside the allowed bounds.")
    if abs(values.sum() - 1.0) > 1e-6:
        raise RuntimeError("Solver returned weights that do not sum to one.")
    values = np.clip(values, 0.0, cap)
    values[np.abs(values) < 1e-12] = 0.0
    values /= values.sum()
    if values.max() > cap + 1e-8:
        raise RuntimeError("Weight cleanup violated the maximum-weight constraint.")
    return pd.Series(values, index=names, name="weight")


def _portfolio_result(
    label: str,
    weights: pd.Series,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float | None,
    solver_message: str,
    target_return: float | None = None,
) -> PortfolioResult:
    w = weights.to_numpy(dtype=float)
    expected = float(mu @ w)
    variance = float(w @ cov @ w)
    if variance <= 0.0:
        raise RuntimeError("Optimized portfolio has nonpositive variance.")
    volatility = float(np.sqrt(variance))
    sharpe = None if risk_free_rate is None else (expected - risk_free_rate) / volatility
    return PortfolioResult(
        label=label,
        weights=weights,
        expected_return=expected,
        volatility=volatility,
        sharpe_ratio=None if sharpe is None else float(sharpe),
        solver_message=solver_message,
        target_return=target_return,
    )


def portfolio_from_weights(
    label: str,
    weights: pd.Series,
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float | None = None,
) -> PortfolioResult:
    """Evaluate fixed weights on the same annualized moments."""

    mu, cov, cap, names = _prepare_inputs(expected_returns, covariance, 1.0)
    aligned = weights.reindex(names)
    if aligned.isna().any() or not np.isclose(aligned.sum(), 1.0, atol=1e-8):
        raise ValueError("Fixed weights must cover every asset and sum to one.")
    if (aligned < 0.0).any():
        raise ValueError("This project supports long-only weights only.")
    aligned = aligned.astype(float)
    aligned.name = "weight"
    return _portfolio_result(label, aligned, mu, cov, risk_free_rate, "Fixed weights; no solver used.")


def minimum_variance(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    max_weight: float | None = None,
    target_return: float | None = None,
    risk_free_rate: float | None = None,
    label: str = "Minimum variance",
) -> PortfolioResult:
    """Solve min w'Σw subject to full investment and optional return target."""

    mu, cov, cap, names = _prepare_inputs(expected_returns, covariance, max_weight)
    start = _feasible_start(mu, cap, target_return)
    constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1.0,
            "jac": lambda w: np.ones_like(w),
        }
    ]
    if target_return is not None:
        constraints.append(
            {
                "type": "eq",
                "fun": lambda w: float(mu @ w - target_return),
                "jac": lambda w: mu,
            }
        )
    result = minimize(
        fun=lambda w: float(w @ cov @ w),
        x0=start,
        jac=lambda w: 2.0 * cov @ w,
        method="SLSQP",
        bounds=[(0.0, cap)] * len(mu),
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"Minimum-variance optimization failed: {result.message}")
    weights = _finalize_weights(result.x, names, cap)
    return _portfolio_result(
        label, weights, mu, cov, risk_free_rate, str(result.message), target_return
    )


def maximum_return(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    max_weight: float | None = None,
    risk_free_rate: float | None = None,
) -> PortfolioResult:
    """Find the upper expected-return endpoint using linear programming."""

    mu, cov, cap, names = _prepare_inputs(expected_returns, covariance, max_weight)
    result = linprog(
        c=-mu,
        A_eq=np.ones((1, len(mu))),
        b_eq=np.asarray([1.0]),
        bounds=[(0.0, cap)] * len(mu),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Maximum-return optimization failed: {result.message}")
    weights = _finalize_weights(result.x, names, cap)
    return _portfolio_result("Maximum return", weights, mu, cov, risk_free_rate, str(result.message))


def maximum_sharpe(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float,
    max_weight: float | None = None,
) -> PortfolioResult:
    """Maximize Sharpe ratio through a convex quadratic transformation.

    With positive excess return d = (μ-rf)'w, define κ = 1/d and y = κw.
    Minimizing y'Σy subject to (μ-rf)'y=1, sum(y)=κ, y≥0, and
    y_i≤cap·κ produces w=y/κ. This avoids directly optimizing the nonconvex
    ratio while retaining all long-only and concentration constraints.
    """

    if risk_free_rate is None or not np.isfinite(risk_free_rate):
        raise ValueError("A finite annual risk-free rate is required for maximum Sharpe.")
    mu, cov, cap, names = _prepare_inputs(expected_returns, covariance, max_weight)
    n = len(mu)
    excess = mu - float(risk_free_rate)

    initial_weights = _feasible_start(excess, cap)
    # Use the feasible portfolio with the largest excess return as the start.
    start_result = linprog(
        c=-excess,
        A_eq=np.ones((1, n)),
        b_eq=np.asarray([1.0]),
        bounds=[(0.0, cap)] * n,
        method="highs",
    )
    if start_result.success:
        initial_weights = start_result.x
    initial_excess = float(excess @ initial_weights)
    if initial_excess <= 1e-12:
        raise ValueError(
            "No feasible portfolio has positive expected excess return. "
            "Maximum-Sharpe optimization is unavailable for this risk-free rate."
        )
    initial_kappa = 1.0 / initial_excess
    initial_y = initial_kappa * initial_weights
    start = np.concatenate([initial_y, [initial_kappa]])

    a_eq = np.zeros((2, n + 1))
    a_eq[0, :n] = excess
    a_eq[1, :n] = 1.0
    a_eq[1, n] = -1.0
    b_eq = np.asarray([1.0, 0.0])
    cap_matrix = np.zeros((n, n + 1))
    cap_matrix[:, :n] = -np.eye(n)
    cap_matrix[:, n] = cap

    def objective(z: np.ndarray) -> float:
        y = z[:n]
        return float(y @ cov @ y)

    def gradient(z: np.ndarray) -> np.ndarray:
        return np.concatenate([2.0 * cov @ z[:n], [0.0]])

    result = minimize(
        fun=objective,
        x0=start,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, None)] * n + [(1e-12, None)],
        constraints=[
            {"type": "eq", "fun": lambda z: a_eq @ z - b_eq, "jac": lambda z: a_eq},
            {"type": "ineq", "fun": lambda z: cap_matrix @ z, "jac": lambda z: cap_matrix},
        ],
        options={"ftol": 1e-12, "maxiter": 2000, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"Maximum-Sharpe optimization failed: {result.message}")
    kappa = float(result.x[n])
    if kappa <= 0.0:
        raise RuntimeError("Maximum-Sharpe transformation returned an invalid scale.")
    weights = _finalize_weights(result.x[:n] / kappa, names, cap)
    return _portfolio_result(
        "Maximum Sharpe", weights, mu, cov, float(risk_free_rate), str(result.message)
    )


def efficient_frontier(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    max_weight: float | None = None,
    points: int = 40,
    risk_free_rate: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, PortfolioResult, PortfolioResult]:
    """Trace the upper efficient frontier from minimum variance to max return."""

    if points < 5 or points > 200:
        raise ValueError("Efficient-frontier points must be between 5 and 200.")
    min_variance = minimum_variance(
        expected_returns, covariance, max_weight, risk_free_rate=risk_free_rate
    )
    max_return = maximum_return(expected_returns, covariance, max_weight, risk_free_rate)
    if max_return.expected_return < min_variance.expected_return - 1e-8:
        raise RuntimeError("Efficient-frontier endpoints are inconsistent.")
    targets = np.linspace(min_variance.expected_return, max_return.expected_return, points)
    portfolios = []
    for index, target in enumerate(targets):
        if index == 0:
            portfolio = min_variance
        else:
            portfolio = minimum_variance(
                expected_returns,
                covariance,
                max_weight=max_weight,
                target_return=float(target),
                risk_free_rate=risk_free_rate,
                label=f"Frontier {index + 1}",
            )
        portfolios.append(portfolio)
    metrics = pd.DataFrame([portfolio.metrics() for portfolio in portfolios])
    weights = pd.DataFrame(
        [portfolio.weights.to_numpy(dtype=float) for portfolio in portfolios],
        index=pd.Index(targets, name="target_return"),
        columns=expected_returns.index,
    )
    weights.index.name = "target_return"
    return metrics, weights, min_variance, max_return
