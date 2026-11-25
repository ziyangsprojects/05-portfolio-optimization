# Methodology

## 1. Objective and scope

The project solves a long-only, fully invested asset-allocation problem. The user supplies ticker symbols and can optionally supply a cash budget and annual risk-free rate. The main optimization outputs are percentage weights; the budget is applied afterward.

The analysis deliberately separates:

- **full-sample optimal weights**, which use every available return and are the primary user-facing allocation;
- **walk-forward out-of-sample weights**, which are recomputed historically using only information available before each rebalance.

Full-sample weights are never presented as out-of-sample trading weights.

## 2. Market data and adjusted prices

The live downloader calls `yfinance.download` with `auto_adjust=True`. The committed demo instead uses a frozen real-price snapshot obtained from Yahoo Finance's historical-price API after direct access was rate-limited. No synthetic data are used.

For requested tickers \(i=1,\ldots,N\), the input is a daily adjusted-price matrix \(P_{t,i}\). Validation includes:

- ticker syntax, uniqueness, and returned-column checks;
- valid, sorted, unique dates;
- numeric, finite, strictly positive prices;
- explicit errors for tickers with no valid observations;
- a common overlap from the latest first-valid date to the earliest last-valid date;
- complete-case dates inside that overlap, with no invented forward fills;
- minimum history and maximum interior-missingness checks.

The demo retains all 501 common dates and has zero missing aligned observations. All demo assets report USD; no FX model is applied.

## 3. Returns and chronological samples

Simple daily returns are

\[
r_{t,i}=\frac{P_{t,i}}{P_{t-1,i}}-1.
\]

Simple returns are appropriate for actual portfolio P&L because a portfolio's one-period return is the weighted sum of its asset returns.

For the demo, returns through 2023-12-31 form the training period; later returns form the untouched 2024 holdout. The actual last training trading date is 2023-12-29. Without an explicit cutoff, the first 70% of observations are used for training. No random shuffling is permitted.

## 4. Moment estimation

Given an estimation sample of \(T\) daily returns:

\[
\hat\mu = 252\bar r,\qquad
\hat\Sigma = 252\,\operatorname{Cov}(r).
\]

Here \(\hat\mu\) is the annualized arithmetic historical mean and \(\hat\Sigma\) the annualized sample covariance. The project uses 252 trading days per year.

Historical means are statistically noisy. In particular, a high \(\hat\mu_i\) is not a reliable future-return forecast. Minimum variance does not use \(\hat\mu\) to choose weights, although \(\hat\mu\) is used to describe the resulting portfolio and construct the frontier. Maximum Sharpe depends on both \(\hat\mu\) and \(\hat\Sigma\).

### Covariance conditioning

A sample covariance can be singular when assets are linearly dependent or observations are insufficient. The code computes eigenvalues \(\lambda_{\min}\) and \(\lambda_{\max}\). If necessary, it adds a diagonal ridge:

\[
\delta=\max\left(0,10^{-8}\lambda_{\max}-\lambda_{\min}\right),
\qquad
\Sigma=\hat\Sigma+\delta I.
\]

The adjustment is reported in `summary.json`. If no adjustment is necessary, \(\delta=0\). The full demo covariance needs no ridge and has condition number approximately 26.076. This is numerical regularization, not Ledoit–Wolf shrinkage.

Correlation is derived as

\[
\rho_{ij}=\frac{\Sigma_{ij}}{\sqrt{\Sigma_{ii}\Sigma_{jj}}}.
\]

## 5. Minimum-variance optimization

The basic convex quadratic program is

\[
\min_w w^\top\Sigma w
\]

subject to

\[
\sum_i w_i=1,\qquad 0\leq w_i\leq c,
\]

where \(c\) is the configurable maximum weight, 0.30 in the demo. Setting \(c=1\) leaves only the long-only and full-investment constraints.

The objective is convex when \(\Sigma\) is positive semidefinite; numerical regularization ensures positive definiteness for the solver. A feasible problem requires \(Nc\geq1\). The project checks this before optimization and uses a linear-programming feasible start followed by SLSQP with the analytic objective gradient \(2\Sigma w\).

Minimum variance needs only the covariance matrix to determine weights. Expected returns do not enter its objective.

## 6. Efficient frontier

For a target annual return \(R\), the project solves

\[
\min_w w^\top\Sigma w
\quad\text{subject to}\quad
\mu^\top w=R,
\]

plus the same investment and bound constraints.

The lower endpoint is the minimum-variance portfolio. The upper expected-return endpoint is found by the linear program

\[
\max_w \mu^\top w
\]

under identical constraints. Forty equally spaced targets are used in the committed demo. Each frontier row stores both metrics and the complete weight vector.

This is the **upper efficient branch** from minimum variance to maximum return, not a sampling of random portfolios.

## 7. Optional risk-free rate and maximum Sharpe

The annual Sharpe ratio is

\[
S(w)=\frac{\mu^\top w-r_f}{\sqrt{w^\top\Sigma w}}.
\]

The risk-free rate \(r_f\) is optional:

- omitted: no maximum-Sharpe optimization and no Sharpe performance metrics;
- supplied: maximum-Sharpe weights and Sharpe metrics are produced.

The demo's 2% is an explicit illustration, not a live risk-free-market download.

### Convex transformation

Directly maximizing a ratio is not the same convex quadratic program as minimum variance. For a fully invested long-only portfolio with positive excess return, define

\[
d=(\mu-r_f\mathbf1)^\top w,\qquad
\kappa=\frac1d,\qquad y=\kappa w.
\]

Then solve the convex quadratic problem

\[
\min_{y,\kappa} y^\top\Sigma y
\]

subject to

\[
(\mu-r_f\mathbf1)^\top y=1,\qquad
\sum_i y_i=\kappa,\qquad
y\geq0,\qquad y_i\leq c\kappa,\qquad \kappa>0.
\]

The original weights are recovered as \(w=y/\kappa\). If no feasible portfolio has positive expected excess return, the tool reports that maximum Sharpe is unavailable rather than hiding the problem. A unit test compares this transformation with direct ratio optimization.

## 8. Walk-forward out-of-sample evaluation

The holdout is not used to choose full-sample weights. Instead, the evaluation independently simulates a historical process:

1. select rebalance dates every 21 trading days;
2. at each date \(t\), take up to the trailing 252 returns strictly before \(t\);
3. estimate means and covariance only from that trailing window;
4. optimize minimum-variance and, if enabled, maximum-Sharpe weights;
5. apply those weights to the return on date \(t\) and hold until the next rebalance;
6. let weights drift with realized asset returns between rebalances;
7. repeat without future information.

The equal-weight benchmark follows the same rebalance calendar. The demo has 12 rebalances and 251 out-of-sample daily returns.

`out_of_sample_rebalance_weights.csv` records each rebalance date, asset weights, and exact estimation start/end dates, making the no-look-ahead claim inspectable.

## 9. Performance definitions

For daily strategy returns \(R_t\), total return and geometric annual return are

\[
R_{\text{total}}=\prod_t(1+R_t)-1,
\qquad
R_{\text{annual}}=(1+R_{\text{total}})^{252/T}-1.
\]

Annualized volatility is

\[
\sigma_{\text{annual}}=s(R_t)\sqrt{252}.
\]

When a risk-free rate is supplied, the performance Sharpe ratio uses arithmetic annualized excess return:

\[
S=\frac{252\bar R-r_f}{\sigma_{\text{annual}}}.
\]

Wealth is \(V_t=\prod_{s\leq t}(1+R_s)\). Drawdown includes initial capital of 1 in the running maximum, so a loss on the first day is correctly counted.

One-way turnover at a rebalance is

\[
\frac12\left(\sum_i|w_i^{new}-w_i^{pre}|+|c^{new}-c^{pre}|\right),
\]

where pre-rebalance weights include drift and \(c\) is cash. The initial move from 100% cash to invested assets therefore has turnover 1. Annualized turnover is total one-way turnover multiplied by \(252/T\).

Transaction costs, taxes, spread, and market impact are not deducted.

## 10. Budget and whole shares

The continuous optimal weight \(w_i\) produces target allocation

\[
A_i=Bw_i,
\]

where \(B\) is the optional budget. In the basic fully invested model, changing \(B\) does not change \(w_i\).

Using the latest adjusted price \(P_i\):

\[
q_i^{fractional}=\frac{A_i}{P_i},\qquad
q_i^{whole}=\left\lfloor q_i^{fractional}\right\rfloor.
\]

Residual cash is

\[
C=B-\sum_i q_i^{whole}P_i.
\]

This is a separate floor-rounding operation. Exact share-count optimization would be a mixed-integer problem, not the same convex QP.

## 11. Computational scale and reproducibility

For 20 assets, the covariance matrix has only 400 entries. Forty small quadratic optimizations plus monthly walk-forward refits are routine on an ordinary laptop; downloading and validating data can take longer than solving.

The project pins its environment, commits the processed real-price snapshot and source hashes, stores the full configuration, and avoids dynamic timestamps in run reports. Automated tests compare repeated-run tables and selected figures byte for byte.
