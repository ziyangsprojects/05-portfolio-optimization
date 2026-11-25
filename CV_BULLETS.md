# CV Bullets — Portfolio Optimization

## Recommended version

- Developed a reproducible Python portfolio-optimization tool using NumPy, pandas, and SciPy to validate adjusted market prices, estimate return/covariance matrices, and compute long-only minimum-variance, efficient-frontier, and optional maximum-Sharpe allocations for 10–20 assets.
- Implemented concentration constraints, budget-to-share conversion, and monthly walk-forward backtesting against an equal-weight benchmark; in a real-data 2024 holdout, the minimum-variance strategy achieved 8.63% annualized volatility versus 14.05% for equal weight, with a -4.81% maximum drawdown versus -9.60%.
- Built deterministic CSV/JSON reports and four analytical figures, froze Yahoo Finance source data with lineage hashes, and validated the project with 23 automated tests, including closed-form optimization checks, no-look-ahead tests, and repeated-run reproducibility.

## Shorter two-bullet version

- Built a Python/SciPy engine for constrained minimum-variance, efficient-frontier, and optional maximum-Sharpe portfolios, with real-price ingestion, covariance diagnostics, dollar/share allocations, and walk-forward evaluation for 10–20 ticker symbols.
- Achieved 8.63% annualized volatility and -4.81% maximum drawdown for minimum variance in a 2024 real-data demo versus 14.05% and -9.60% for equal weight; ensured reproducibility with frozen data and 23 tests.

## Concise project description

**Portfolio Optimization Engine | Python, NumPy, pandas, SciPy, Matplotlib**  
Real-data long-only quadratic optimization with configurable weight caps, optional risk-free rate, efficient-frontier weights, budget conversion, walk-forward backtesting, turnover/drawdown analytics, and automated reproducibility tests.

## Accuracy notes — do not overclaim

- State that performance figures are from the **2024 demonstration holdout**, before transaction costs.
- Do not claim the strategy will outperform in the future; equal weight had a slightly higher out-of-sample Sharpe than maximum Sharpe in this demo.
- Do not claim the live Yahoo downloader worked locally: two `yfinance` attempts were rate-limited. The real demo data came through a separate working Yahoo Finance API route and was frozen.
- The project supports whole-share rounding, not integer portfolio optimization.
