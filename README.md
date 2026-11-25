# Real-Data Portfolio Optimization

A Python command-line tool that turns **ticker symbols and an optional budget** into long-only portfolio weights. It validates adjusted market prices, estimates returns and covariances, computes minimum-variance and efficient-frontier portfolios, optionally adds maximum-Sharpe optimization, converts weights into cash/share allocations, and evaluates the process walk-forward out of sample.

The primary output is [`reports/demo/optimal_weights.csv`](reports/demo/optimal_weights.csv). No input spreadsheet is required.

## What the tool does

1. accepts two or more unique ticker symbols and optional budget, date, and concentration settings;
2. downloads adjusted daily prices with `yfinance`, or loads a frozen real-price snapshot for reproduction;
3. rejects invalid tickers, nonpositive prices, inadequate histories, duplicate dates, and excessive missing data;
4. calculates simple daily returns, annualized historical mean returns, covariance, and correlation;
5. diagnoses and, only when necessary, regularizes singular or ill-conditioned covariance matrices;
6. solves long-only, fully invested convex quadratic optimizations with an optional maximum-weight constraint;
7. produces minimum-variance weights and an efficient frontier; maximum-Sharpe weights are added only when a risk-free rate is supplied;
8. converts full-sample weights into target cash allocations and approximate whole shares with residual cash;
9. independently re-estimates portfolios at each out-of-sample rebalance using only past returns;
10. writes tables, a JSON summary, four figures, tests, methodology, and interview notes.

This is an educational research project, not investment advice or a claim that historical optimization predicts future returns.

## Verified real demonstration data

The committed snapshot contains **501 common daily price dates × 10 US equities** and **500 daily return observations**:

- tickers: AAPL, MSFT, GOOGL, AMZN, META, JPM, JNJ, XOM, PG, NVDA;
- price range: **2023-01-03 through 2024-12-30**;
- training sample: **249 returns** through 2023-12-29;
- final out-of-sample period: **251 returns**, 2024-01-02 through 2024-12-30;
- currencies reported by the provider: USD;
- missing values after complete-date alignment: **0**.

The source is Yahoo Finance's historical-price API through the Kimi datasource. The returned adjusted OHLC data and source-file hashes are documented in `data/demo_data_metadata.json`. The export does not include both raw Close and Adj Close, so the adjustment cannot be independently reconstructed from that file alone.

### Live downloader status

The standalone `fetch_market_data(tickers, start_date, end_date)` function uses `yfinance` with `auto_adjust=True`. Two live attempts on 2026-11-25 were rejected by Yahoo with `YFRateLimitError: Too Many Requests`. The code fails explicitly and **never substitutes synthetic observations**. The working Yahoo API route described above supplied the committed real-data demo.

Thus, the download interface is implemented, but direct live access is not claimed to be working in this specific network environment. A user run without `--price-file` requires an accessible Yahoo route. The frozen snapshot makes the entire analysis reproducible without network access.

## Quick start

Python 3.12 is recommended. Exact tested package versions are in `requirements.lock`.

```bash
cd "quant projects/05-portfolio-optimization"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
PYTHONPATH=src python -m portfolio_optimization.cli --config configs/demo.json
PYTHONPATH=src python -m unittest discover -s tests -v
```

The demo reads the committed real-price snapshot and needs no API key or download. To reproduce the optional-risk-free configuration:

```bash
PYTHONPATH=src python -m portfolio_optimization.cli --config configs/no_risk_free.json
```

## Use your own tickers — no table needed

```bash
PYTHONPATH=src python -m portfolio_optimization.cli \
  --tickers AAPL MSFT GOOGL AMZN META JPM JNJ XOM PG NVDA \
  --budget 100000 \
  --start-date 2020-01-01 \
  --max-weight 0.30 \
  --output reports/my_portfolio
```

Add an annual risk-free rate as a decimal only if maximum-Sharpe outputs are wanted:

```bash
PYTHONPATH=src python -m portfolio_optimization.cli \
  --tickers AAPL MSFT GOOGL AMZN META JPM JNJ XOM PG NVDA \
  --budget 100000 \
  --risk-free-rate 0.02 \
  --output reports/my_portfolio_with_sharpe
```

The `0.02` is an illustrative assumption, not a current market quote. If `--risk-free-rate` is omitted, the tool still reports minimum-variance and frontier weights but omits maximum-Sharpe weights and Sharpe metrics. `--disable-sharpe` can override a rate stored in a JSON configuration.

Useful options:

- `--end-date 2024-12-31`: exclusive download end date; omit for latest available;
- `--training-end 2023-12-31`: chronological training/test cutoff; otherwise 70%/30% by observation count;
- `--max-weight 0.30`: maximum asset weight; `1.0` removes the additional concentration cap;
- `--estimation-window 252`: trailing daily returns per walk-forward rebalance;
- `--rebalance-interval 21`: trading days between rebalances;
- `--download`: ignore a configured snapshot and attempt a fresh download;
- `--price-file PATH`: rerun from a saved price snapshot; this is optional, not a required user input;
- `--output PATH`: report directory.

For non-US listings, use the provider's suffix, such as `SAP.DE` or `0700.HK`. Different exchanges can have incompatible holidays and currencies; the tool aligns common complete dates but does not perform FX conversion. Ten to twenty assets with a common currency and sufficiently long histories are a sensible demonstration universe.

## Demonstration optimal weights

These are **full-sample historical estimates**, separate from the walk-forward portfolios. The maximum-weight constraint is 30%; the maximum-Sharpe column assumes a 2% annual risk-free rate.

| Ticker | Minimum variance | Maximum Sharpe | Equal weight |
|---|---:|---:|---:|
| AAPL | 8.35% | 13.22% | 10.00% |
| MSFT | 7.16% | 0.00% | 10.00% |
| GOOGL | 2.79% | 0.00% | 10.00% |
| AMZN | 1.71% | 0.00% | 10.00% |
| META | 0.00% | 18.34% | 10.00% |
| JPM | 5.93% | 25.08% | 10.00% |
| JNJ | 26.36% | 0.00% | 10.00% |
| XOM | 14.71% | 0.00% | 10.00% |
| PG | 30.00% | 22.47% | 10.00% |
| NVDA | 3.00% | 20.89% | 10.00% |

For the $100,000 demo budget, target dollar allocations are included in `optimal_weights.csv`. `budget_allocations.csv` additionally shows latest adjusted prices, fractional shares, floor-rounded whole shares, invested value, and residual cash. Residual cash is **$999.05** for minimum variance and **$395.63** for maximum Sharpe. Whole-share rounding is not integer optimization.

## Demonstration performance

### Full-sample historical portfolio characteristics

| Portfolio | Historical annual return | Annual volatility | Sharpe, rf = 2% |
|---|---:|---:|---:|
| Minimum variance | 15.02% | 9.71% | 1.340 |
| Maximum Sharpe | 57.66% | 18.22% | 3.055 |
| Equal weight | 41.96% | 15.24% | 2.622 |

The large historical mean returns reflect this particular 2023–2024 large-cap sample. They are **not expected future returns or price targets**.

### Walk-forward out of sample: 2024

| Strategy | Annual return | Annual volatility | Sharpe, rf = 2% | Max drawdown | Annual one-way turnover |
|---|---:|---:|---:|---:|---:|
| Minimum variance | 15.24% | 8.63% | 1.456 | -4.81% | 157.06% |
| Maximum Sharpe | 51.19% | 17.40% | 2.349 | -8.87% | 307.30% |
| Equal weight | 41.28% | 14.05% | 2.390 | -9.60% | 127.93% |

Key observations:

- minimum variance delivered the lowest volatility and smallest drawdown, as its objective intends, but also the lowest return;
- maximum Sharpe earned the highest return in this holdout but with more risk and the highest turnover;
- equal weight had a **slightly higher out-of-sample Sharpe ratio** than maximum Sharpe, despite lower total return;
- this is exactly why in-sample optimality must not be confused with out-of-sample superiority;
- turnover is reported before transaction costs, taxes, spreads, and market impact. Maximum Sharpe's 307.30% annual one-way turnover is economically important.

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and [docs/RESULTS.md](docs/RESULTS.md) for formulas and detailed interpretation.

## Main outputs

Each run writes its selected output directory. The committed demo is under `reports/demo/`.

| File | Content |
|---|---|
| `optimal_weights.csv` | Primary min-variance/equal-weight table, optional max-Sharpe weights, and target cash allocations |
| `optimal_weights.png` | Weight comparison chart |
| `portfolio_summary.csv` | Full-sample return, volatility, Sharpe, and solver status |
| `efficient_frontier.csv` | Return/volatility points along the constrained frontier |
| `efficient_frontier_weights.csv` | Asset weights at every frontier target |
| `efficient_frontier.png` | Frontier and key portfolios |
| `asset_estimates.csv` | Historical annualized asset means and volatilities |
| `covariance_matrix.csv`, `correlation_matrix.csv` | Full-sample second moments |
| `correlation_heatmap.png` | Annotated return-correlation heatmap |
| `budget_allocations.csv` | Dollars, fractional shares, whole shares, and unallocated cash by position |
| `out_of_sample_metrics.csv` | Return, volatility, optional Sharpe, drawdown, turnover, and rebalance count |
| `out_of_sample_rebalance_weights.csv` | Every historical rebalance and its estimation-window dates |
| `out_of_sample_daily_returns.csv` | Daily strategy returns |
| `out_of_sample_wealth.csv` | Growth of $1 |
| `out_of_sample_turnover.csv` | Daily one-way turnover entries |
| `out_of_sample_performance.png` | Walk-forward wealth and drawdowns |
| `summary.json` | Machine-readable key inputs and results |
| `config_snapshot.json` | Exact run configuration |
| `data_lineage.json` | Source and alignment metadata |
| `price_snapshot.csv` | Exact adjusted prices used by the run |

## Tests and reproducibility

The **23 automated tests** cover:

- ticker and price validation, missing histories, and chronological splitting;
- return calculations and singular-covariance regularization;
- a two-asset closed-form minimum-variance solution;
- maximum-weight feasibility, maximum return, and frontier targets;
- maximum-Sharpe convex transformation against direct numerical optimization;
- budget rounding, initial-capital drawdowns, turnover, and no-look-ahead dates;
- optional-risk-free behavior, complete real-data runs, and byte-identical tables/selected figures on repetition.

The project uses its own local Git repository. No GitHub remote or upload is required. The isolated `.venv`, raw downloads, caches, and OS files are ignored; the processed real-data snapshot, reports, code, tests, and documentation are committed.

## Repository structure

```text
05-portfolio-optimization/
├── configs/
│   ├── demo.json
│   └── no_risk_free.json
├── data/
│   ├── processed/adjusted_prices.csv
│   └── demo_data_metadata.json
├── docs/
│   ├── METHODOLOGY.md
│   └── RESULTS.md
├── reports/
│   ├── demo/
│   └── no_risk_free/
├── scripts/
│   ├── assemble_demo_snapshot.py
│   └── download_demo_data.py
├── src/portfolio_optimization/
│   ├── data.py
│   ├── estimation.py
│   ├── optimization.py
│   ├── allocation.py
│   ├── evaluation.py
│   ├── reporting.py
│   ├── pipeline.py
│   ├── config.py
│   └── cli.py
├── tests/
├── CV_BULLETS.md
├── LEARNING_NOTES.md
└── INTERVIEW_PREP.md
```

## Limitations and next extensions

- Only two calendar years and one out-of-sample year are demonstrated; results are highly sample-specific.
- Historical sample means are noisy, especially for maximum-Sharpe optimization. Return shrinkage or robust forecasts would be a separate extension.
- Sample covariance is used with a small diagonal ridge only when required. Ledoit–Wolf or factor covariance models are not claimed.
- No transaction costs, bid–ask spreads, taxes, borrow, market impact, or liquidity constraints are modeled.
- The optimizer is long-only and fully invested, with no leverage or cash asset in the percentage optimization.
- Mixed-currency portfolios require FX treatment; the demo is USD-only.
- Provider data can be revised, blocked, or rate-limited. The snapshot preserves the exact demonstrated inputs.
- Whole-share quantities are floor-rounded; exact discrete optimization would require an integer model.
- A one-year holdout and three strategies do not establish a statistically robust investment advantage.
