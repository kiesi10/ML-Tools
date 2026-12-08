# lpdnet: a from-scratch neural net for S&P 500 forecasting, explained with LPD

![CI](https://github.com/kiesi10/ML-Tools/actions/workflows/ci.yml/badge.svg)

This is a Python re-implementation and extension of my bachelor thesis. The thesis forecast
daily S&P 500 log returns with a random forest, XGBoost, an SVM and a **neural net written
from scratch**. The net was then explained with **Linear Parameter Data (LPD)**, the
time series of partial derivatives of its forecast with respect to its inputs
([Wildi & Hadji Misheva, 2022](https://arxiv.org/abs/2212.02906)), and the LPD was used
for a risk-management overlay.

The original R code is kept in [`legacy/R/`](legacy/R). Porting it surfaced more than a dozen bugs and
a modelling flaw that LPD itself exposes. Both are documented below and in
[`docs/r_to_python.md`](docs/r_to_python.md).

## Key findings

All numbers are for the test period, 2020-01-02 to 2025-04-29 (1,337 days). Models and
hyperparameters were selected on 2016–2019 and trained on 2000–2015. Costs are 10 bp per
unit of position change.

**1. LPD shows that the thesis net is a linear regression in disguise.** Its LPD is
constant over time and almost the same for every return lag (−0.7 to −0.9 bp per 1-sd move).
Yesterday's change in log volume carries −12.8 bp per sd and 54% of the forecast variation.
The test that settles it: freeze each net's LPD at its *training-period* mean and trade
that fixed linear model instead. Out of sample it takes the same position as the net on
100% of test days, with R² = 1.00 and Sharpe ratios within 0.002 of the net's. The raw
inputs are tiny (returns ≈ 0.01) and the initial weights are small and all positive, so
the hidden pre-activations barely move and every sigmoid behaves like a linear function
around its operating point. Standardised inputs, Xavier
initialisation and Adam (the `improved` config) give a genuinely nonlinear net (R² of the
same linearisation ≈ 0).

![LPD of both nets over the test period](docs/figures/lpd_thesis_vs_improved.png)
![Each net against its frozen linearisation](docs/figures/net_vs_frozen_linearisation.png)

**2. Nothing beats buy-and-hold after costs.** Sharpe ratios on the test period:

| Strategy | no costs | 10 bp costs |
|---|---:|---:|
| Buy-and-hold | 0.467 | 0.467 |
| Random forest, top-4 ensemble, long-out | 0.550 | −0.172 |
| XGBoost, top-4 ensemble, long-out | 0.537 | 0.302 |
| SVM, top-4 ensemble, long-out | 0.745 | −0.035 |
| NN thesis replication, 20 nets, long-out | 0.743 | −0.065 |
| NN thesis replication, 20 nets, long-short | 0.729 | −0.587 |
| NN improved, 20 nets, long-out | 0.323 | −0.263 |
| NN improved, frozen linearisation, long-out | 0.437 | 0.211 |

All 20 thesis nets beat buy-and-hold before costs, but their direction accuracy is only
52.7% (AUC 0.53), and the edge sits in a few days. For the long-short ensemble, the five
best days relative to buy-and-hold (in March 2020 and April 2025, among others) add 0.56
log points, twice its total excess return of 0.28. The improved net is nonlinear but not better (accuracy 49.1%).
Its own frozen linearisation trades better than the net itself on test, and on validation
in 3 of 4 rule/cost settings. So most of the nonlinearity is fitted noise. The full
tables are in `reports/comparison.md` and `reports/<config>/tables/`.

![Thesis nets on the test period](docs/figures/nn_random_nets_thesis.png)

**3. Regularisation cannot create a signal.** An L2 study on the validation period, with
5 nets per λ, shows that every penalised ensemble has a higher MSE than the zero forecast.
The exception is a penalty strong enough to shrink the net to a constant, which is its
unpenalised output bias, i.e. the training-period drift. Its sign rule is "always long",
which is buy-and-hold. Selecting λ by validation MSE would therefore just reproduce
buy-and-hold, so the study is only reported (`tables/nn_l2_study.csv`) and the traded nets
use λ = 0, as in the thesis. (Running the study also exposed a training-loop bug that the
R code shares: fix 13 in [`docs/r_to_python.md`](docs/r_to_python.md).)

| λ | val MSE / zero-forecast MSE | forecast sd (bp) | corr. with return |
|---:|---:|---:|---:|
| 0 | 1.152 | 33.3 | 0.015 |
| 1 | 1.047 | 20.0 | 0.023 |
| 10 | 1.003 | 7.0 | 0.025 |
| 30 | 0.999 | 0.0002 | 0.035 |

**4. No robust LPD risk signal.** The thesis rule leaves the market for a day when
|LPD| (or the dispersion of LPD across 16 random nets) leaves its rolling 20-day 20–80%
band.
- **Thesis net:** "exit when dispersion is low" beats buy-and-hold for all 14 features
  (median +0.19 Sharpe). All of its LPD series move in lockstep over time, though, so
  these are 14 copies of one signal.
- **Improved net:** "exit when low" beats buy-and-hold for 7 (|LPD|) and 8 (dispersion) of
  14 features, with median effects of −0.02 and +0.04 Sharpe. "Exit when high" loses for
  most features. That is what noise looks like.

**5. The LPD implementation is exact and recovers known derivatives.** On real data the
decomposition $f(x_t)=\mathrm{LPD}_{t,0}+\sum_j\mathrm{LPD}_{t,j}x_{t,j}$ holds to
$10^{-17}$. On synthetic data:
- With a linear DGP, the mean LPD of a 50-30 net recovers the true weights
  (1, −0.5, 0.25, 0) to within 0.01.
- With $y=\sin(2x_1)+0.5x_2^2+0.3x_1x_3$, LPD tracks the analytic gradient (correlation
  ≥ 0.986). QPD recovers the curvature pattern (correlation 0.95) but shrinks the $x_2^2$
  curvature to 0.78 of its true value.

![LPD vs the true gradient on synthetic data](docs/figures/synthetic_nonlinear_lpd.png)

**Takeaway.** LPD's most useful role here is a model debugger. It turned "a neural net
with a Sharpe ratio of 0.73" into "a fixed linear rule that is mostly a contrarian volume
signal, with an edge concentrated in a few crash days that does not survive costs".

## What is LPD?

For a net $\hat y=f(x)$ and the feature vector $x_t$ on day $t$:

$$
\mathrm{LPD}_{t,j}=\frac{\partial f}{\partial x_j}(x_t),\qquad
\mathrm{LPD}_{t,0}=f(x_t)-\sum_j \mathrm{LPD}_{t,j}\,x_{t,j}
\;\;\Longrightarrow\;\;
f(x_t)=\mathrm{LPD}_{t,0}+\sum_j \mathrm{LPD}_{t,j}\,x_{t,j}.
$$

The net is replicated *exactly* by a linear model with time-varying coefficients. Unlike
SHAP, these coefficients form a time series in the natural ordering of the data. They can
be plotted, monitored, and used as signals.

Implementation ([`src/lpdnet/explain/lpd.py`](src/lpdnet/explain/lpd.py)), numpy only and
vectorised over time:

| Quantity | Method | Verified against |
|---|---|---|
| LPD (Jacobian) | reverse mode: $\delta_L=f'_{out}(Z_L)$, $\delta_l=(\delta_{l+1}W_{l+1}^\top)\odot f'(Z_l)$, $J=\delta_1W_1^\top$ | forward mode and finite differences, for every activation/depth combination |
| Intercept $\mathrm{LPD}_0$ | $f(x_t)-J_t\cdot x_t$ | exact reconstruction (error $<10^{-12}$) |
| QPD, Quadratic Parameter Data (Hessian, full or diagonal) | forward-mode second order, $A''_{jk}=f''(Z)Z'_jZ'_k+f'(Z)Z''_{jk}$ | finite differences |
| LPD of an RBF-SVR | closed form in standardised space $\times\, s_y/s_j$ | finite differences |
| Raw vs scaled units | $\partial\hat y/\partial x_j=(s_y/s_j)\,\partial\tilde f/\partial\tilde x_j$ | finite differences |

## Project layout

```
configs/                 thesis_replication.yaml | improved.yaml
src/lpdnet/
  nn/                    MLP (forward, backprop, flat params), GD/Adam/L-BFGS, training loop
  explain/               LPD, QPD, SVR-LPD, finite-difference checks, SHAP helpers
  data/                  Yahoo download + cache, features, AR-GARCH volatility, splits, synthetic DGPs
  strategy/              signals, backtest with costs, metrics, model selection, LPD risk overlay
  models/baselines.py    RF / ExtraTrees, XGBoost, RBF-SVR grids
  evaluation.py          one evaluation pipeline for every model family
  plotting.py            all figures (colour-blind-checked palette, no dual axes)
scripts/                 01_download ... 07_summarize, run_all.py
notebooks/               lpd_walkthrough.ipynb: the LPD story with figures
tests/                   gradients, LPD/QPD, look-ahead, backtest arithmetic, synthetic recovery
legacy/R/                the original thesis code
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[explain,dev]"

pytest                     # fast tests (no network)
pytest -m slow             # LPD recovers known derivatives on synthetic data

python scripts/run_all.py  # both configs, ~15 min each on a laptop; outputs in reports/<config>/
python scripts/run_all.py --config configs/improved.yaml --skip 03   # NN + LPD only, ~7 min
jupyter notebook notebooks/lpd_walkthrough.ipynb
```

The first run downloads `^GSPC` (2000-01-03 to 2025-04-29) from Yahoo Finance and caches a
CSV snapshot in `data/raw/`. Every later run uses the identical snapshot.

## Two configurations

Both use the same data, the same 31 features (10 return lags, 5- and 10-day rolling means,
the lagged change in log volume, the change in AR(1)-GARCH(2,2) volatility, and month and
weekday dummies), the same 50-30 sigmoid architecture, the same splits (train ≤ 2015,
validation 2016–2019, test 2020–2025-04) and the same evaluation.

| | `thesis_replication` | `improved` |
|---|---|---|
| Inputs / target | raw (dummies ÷ 1000) / raw | z-scored on the training period |
| Initialisation | `U(0,1)·0.9/fan_in` (output layer `0.9/n_y`) | Xavier/Glorot |
| Optimiser | full-batch GD, lr 0.03, 100 epochs | Adam, batch 64, 100 epochs |
| Regularisation | none | none (an L2 study on the validation period is reported) |

Only the conditioning of the training problem differs, so the comparison is controlled.
Why the improved config does not use the L2 penalty is explained under the results.

## What I fixed when porting

These bugs are fixed in both configs; [`docs/r_to_python.md`](docs/r_to_python.md) has the
full list and a function-by-function map.

* **Training:** the "best" parameters were stored one gradient step *after* the best cost
  (off by one). Functions also silently read global variables.
* **Backtests:**
  - The NN cost scenario reconstructed positions from the *aggregate* return, which is
    wrong when the 20 nets disagree. Costs are now charged on the mean position.
  - The proportional rule was normalised with the full test period, which is look-ahead.
  - The random forest used the calendar `Date` as a predictor.
* **SVM LPD:** the kernel was evaluated between unscaled inputs and scaled support vectors,
  without the chain rule.
* **GARCH feature:** the out-of-sample filter dropped the ARMA mean terms. The Python port
  also avoids a subtle look-ahead in `arch`'s backcast, which a unit test caught.
* **Smaller issues:** the drawdown compounded log returns as simple returns, `weekdays()`
  depended on the locale, and hard-coded "best model" indices disagreed between plots.

## Reproducibility notes

Bit-identical thesis numbers are out of reach:
- R and numpy use different random number generators.
- Yahoo revises its data.
- ranger and sklearn differ (ranger's `maxstat` split rule has no sklearn counterpart).
- fGarch's ARMA(1,1) mean becomes AR(1) in `arch`.

"Replication" therefore means the same method and the same hyperparameters. Since
xgboost 2.0 the base score is learned from the labels; with the thesis learning rates that
would make the model always long, so `base_score` is pinned to R's 0.5.

## References

* M. Wildi, B. Hadji Misheva (2022). *A Time Series Approach to Explainability for Neural
  Nets with Applications to Risk-Management and Fraud Detection.* arXiv:2212.02906.
* S. Lundberg, S.-I. Lee (2017). *A Unified Approach to Interpreting Model Predictions.*
  NeurIPS.
