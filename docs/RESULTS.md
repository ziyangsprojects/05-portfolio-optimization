# Verified Demonstration Results

All figures below come from `reports/demo/summary.json` and the corresponding CSV outputs. They describe one frozen real-data sample, not expected future performance.

## Data and numerical diagnostics

| Item | Verified value |
|---|---:|
| Assets | 10 |
| Adjusted-price dates | 501 |
| Daily returns | 500 |
| Price range | 2023-01-03 to 2024-12-30 |
| Training returns | 249 |
| Test returns | 251 |
| Walk-forward rebalances | 12 |
| Missing aligned prices | 0 |
| Covariance diagonal ridge | 0 |
| Covariance condition number | 26.075965 |

The real source is Yahoo Finance through the working historical-price API. Direct `yfinance` access was rate-limited in this environment; this operational limitation is retained in the README rather than hidden with simulated data.

## Full-sample optimal allocations

The minimum-variance portfolio assigns 30.00% to PG, 26.36% to JNJ, and 14.71% to XOM. Its largest allocation is exactly at the user-defined cap. META receives zero in that portfolio because the objective is variance minimization, not maximum expected return.

The maximum-Sharpe portfolio, using the illustrative 2% risk-free rate, assigns 25.08% to JPM, 22.47% to PG, 20.89% to NVDA, 18.34% to META, and 13.22% to AAPL. The remaining weights are zero.

![Optimal full-sample weights](../reports/demo/optimal_weights.png)

| Portfolio | Historical annual return | Annual volatility | Sharpe, rf = 2% |
|---|---:|---:|---:|
| Minimum variance | 15.0192% | 9.7124% | 1.3405 |
| Maximum Sharpe | 57.6580% | 18.2213% | 3.0546 |
| Equal weight | 41.9597% | 15.2398% | 2.6221 |

The maximum-return endpoint is not a recommended allocation. It places 30% each in AMZN, META, and NVDA and 10% in GOOGL, reflecting historical mean returns of 83.7576% at 30.3862% volatility. This illustrates why optimizing noisy expected returns without a risk objective can be extreme.

## Efficient frontier

![Long-only efficient frontier](../reports/demo/efficient_frontier.png)

Every point is computed by a separate constrained quadratic optimization. The complete weights are in `efficient_frontier_weights.csv`. The historical return axis is deliberately labeled as an estimate; the large values should not be interpreted as forecasts.

## Correlation structure

![Return correlation heatmap](../reports/demo/correlation_heatmap.png)

The highest displayed pairwise correlation is 0.62 between MSFT and AMZN. Several technology-stock correlations are around 0.4–0.6, while JNJ, XOM, and PG show much lower or negative sample correlations with several technology names. That structure explains the minimum-variance tilt toward defensive sectors.

Sample correlations are unstable over time and do not guarantee protection during a future crisis.

## Walk-forward results

![Walk-forward out-of-sample performance](../reports/demo/out_of_sample_performance.png)

| Strategy | Total return | Annual return | Annual volatility | Sharpe, rf = 2% | Max drawdown | Annual one-way turnover |
|---|---:|---:|---:|---:|---:|---:|
| Minimum variance | 15.1787% | 15.2435% | 8.6310% | 1.4556 | -4.8091% | 157.0554% |
| Maximum Sharpe | 50.9458% | 51.1936% | 17.3985% | 2.3486 | -8.8686% | 307.3041% |
| Equal weight | 41.0873% | 41.2809% | 14.0456% | 2.3897 | -9.5978% | 127.9335% |

### Interpretation

1. **Minimum variance achieved its risk objective.** Its volatility and maximum drawdown are the lowest of the three. This does not make it the highest-return portfolio.
2. **Maximum Sharpe had the highest return but not the highest realized Sharpe.** Equal weight's Sharpe is 2.3897 versus 2.3486 for maximum Sharpe. In-sample optimization does not guarantee out-of-sample dominance.
3. **Turnover changes the economic interpretation.** Maximum Sharpe traded the most. Since costs are excluded, its net implementable performance would be lower after costs.
4. **The sample is unusually favorable to US growth stocks.** A single 2024 holdout should not be generalized to other market regimes.

## Budget conversion

For a $100,000 illustrative budget:

| Portfolio | Whole-share investment | Residual cash |
|---|---:|---:|
| Minimum variance | $99,000.95 | $999.05 |
| Maximum Sharpe | $99,604.37 | $395.63 |

The budget changes dollars and share quantities, not percentage weights. Residual cash arises from rounding every position down to a whole share. `budget_allocations.csv` gives position-level details.

## What can and cannot be concluded

Supported conclusions:

- the mathematical pipeline produces feasible weights satisfying sum-to-one, long-only, and maximum-weight constraints;
- the frozen real-data run is reproducible;
- minimum variance reduced risk relative to equal weight in this specific holdout;
- walk-forward model performance can differ materially from in-sample estimates.

Unsupported conclusions:

- that the displayed weights are currently recommended trades;
- that maximum Sharpe will outperform equal weight in future samples;
- that historical 2023–2024 mean returns are forecasts;
- that performance is net of implementation costs;
- that one holdout proves a durable investment advantage.
