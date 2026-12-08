# From the thesis R code to `lpdnet`

The original scripts are kept in [`legacy/R/`](../legacy/R). This page maps every R function to
its Python counterpart and lists what was changed on the way, and why.

## Function map

| R (file :: function) | Python |
|---|---|
| `neuralnet_functions.R` :: `getLayerSize`, `initializeParameters` | `lpdnet.nn.mlp.MLP.__init__` (`init="thesis_uniform"` or `"xavier"`) |
| `forwardPropagation`, `computeCost` | `MLP.forward`, `MLP.loss` |
| `backwardPropagation` | `MLP.backward` |
| `updateParameters`, `updateParameters_L2reg` | `lpdnet.nn.optimizers.GradientDescent` / `Adam` + L2 term in `lpdnet.nn.training` |
| `trainModel`, `trainModel_L2reg` | `lpdnet.nn.training.fit` |
| `compute_number_parameters`, `translate_Parameters` | `MLP.n_params`, `MLP.get_flat_params` / `set_flat_params` (same ordering) |
| `optimize_nlminb_net` (numeric gradients) | `fit(..., TrainConfig(optimizer="lbfgs"))` (analytic gradients) |
| `compute_net_func` + `anzsim` loops | `lpdnet.pipeline.train_nets`, `scripts/04_nn_ensemble.py` |
| `LPD` | `lpdnet.explain.lpd.lpd` (reverse mode, vectorised) |
| `LPD_forward` | `lpdnet.explain.lpd.lpd_forward` (forward mode) |
| `LPD_cost` | `lpdnet.explain.lpd.lpd_cost` |
| `Hessian_kj`, `Hessian_diag` | `lpdnet.explain.lpd.hessian`, `hessian_diag` (forward-mode second order) |
| — | `lpd_intercept` (exact decomposition), `lpd_to_raw_units` |
| `quantile_computation_...R` :: `apply.rolling_marcsmodified` | `lpdnet.strategy.lpd_risk.rolling_quantile` |
| `weight_trade_func`, `generate_quantile_LPD_adjusted_performance_func` | `lpdnet.strategy.lpd_risk.exit_positions`, `lpd_overlay` |
| `data_generating_functions.R` :: `generate_data_func` | `lpdnet.data.synthetic.generate_linear` |
| `generate_data_non_linear_ar1_func` | `lpdnet.data.synthetic.generate_time_varying_ar1` |
| `main SP500.R` :: data download | `lpdnet.data.download` (`yfinance`, cached CSV) |
| `create_lags`, rolling means, calendar dummies | `lpdnet.data.features.build_features` |
| `garchFit` + `compute_sigma_t_out_of_sample_func_garch22` | `lpdnet.data.garch.garch_sigma` |
| RF / XGBoost / SVM grids | `lpdnet.models.baselines` |
| `rank_total`, top-4 and weighted ensembles | `lpdnet.strategy.selection`, `lpdnet.evaluation` |
| Sharpe ratio, maximum drawdown, confusion matrix, AUC | `lpdnet.strategy.metrics` |
| "LPD SVM" block | `lpdnet.explain.svr_lpd.svr_rbf_lpd` |
| `fastshap` / `shapviz` | `lpdnet.explain.shap_utils` (`shap`) |

`general_home_made_ff_neuralnet.R` is an earlier version of `neuralnet_functions.R`. Among
other things, its forward pass fed `Z` instead of `A` into the next layer, and
`if (length(n_h>1))` is always true. It was not ported.

`extreme_learning.R` (layer-wise least squares on an "inverted" net) is unfinished:
`optim_net` returns nothing, and `1/W` is an element-wise reciprocal rather than an
inverse. It was not ported either.

## Bugs fixed (in both configs)

| # | Where | Problem | Fix |
|---|---|---|---|
| 1 | `trainModel`, `trainModel_L2reg` | The "best" parameters stored are the ones *after* the gradient step, but the recorded cost belongs to the parameters *before* it. | The parameters that produced the monitored loss are stored. A regression test checks this. |
| 2 | `trainModel_L2reg`, `compute_net_func`, `estimate_ols` | They read the globals `layer_size` / `list_layer_size`. | Everything is passed explicitly. |
| 3 | NN cost scenario | Positions are reconstructed from the sign of the *aggregate* return, which is wrong when the 20 nets disagree (the ensemble position is fractional). | Ensemble position = mean of the nets' positions, with cost `fee * abs(Δposition)`. This is identical to R's mean of cumulative performances. |
| 4 | Proportional rule | It is normalised with `mean(abs(output))` over the **test** period, which is look-ahead. | It is normalised with the validation-period statistic. |
| 5 | Random forest | `Date` was a predictor, so the forest could split on the calendar date. | `Date` is removed from the features. |
| 6 | SVM LPD | The kernel was evaluated between **unscaled** inputs and **scaled** support vectors, and the chain-rule factor `s_y / s_j` was missing. | Analytic gradient, checked against finite differences. |
| 7 | GARCH out-of-sample | The residuals were `x - mu`, which ignores the ARMA mean terms. | The GARCH recursion uses the residuals of the fitted mean model. |
| 8 | Exploratory LPD block | The test-period LPD was paired with **training** returns and dates. | The test period is used throughout. |
| 9 | LPD variance plot | The buy-and-hold overlay used the validation series (`bh_out`). It was also a rescaled second axis. | Test buy-and-hold in its own panel. |
| 10 | `maxDrawdown` | Log returns were compounded as if they were simple returns. | Drawdown of `exp(cumsum(log r))`. |
| 11 | `weekdays()` | Depends on the locale (German vs English names). | `DatetimeIndex.day_of_week`. |
| 12 | Model choice | Hard-coded indices (`models[[6]]`, `[[2]]`, `[[5]]`, `[[7]]`) disagreed between plots, importance and SHAP. | Programmatic selection by `rank_total`. |
| 13 | `trainModel_L2reg` | The best solution was selected by the *unpenalised* MSE, while the optimiser minimises MSE + penalty. Because the regularised fit trades training MSE for smaller weights, this keeps an early, barely regularised epoch. The thesis used λ = 0, so its results are unaffected. | Without a validation set, the monitored loss is the penalised objective. A regression test checks this. |

Found while porting (Python side):

* **GARCH backcast look-ahead.** `arch`'s `fix()` on the full series computes its variance
  backcast from full-sample OLS residuals, so test-period prices leak (slightly) into
  training-period volatilities. `tests/test_data.py::test_no_look_ahead` caught this. The
  recursion is now explicit, with a training-only backcast, and it matches `arch`'s
  in-sample volatilities to 1e-9.
* **XGBoost `base_score`.** Since xgboost 2.0 the base score is estimated from the labels
  (≈0.535 up-days). With the thesis learning rates (η ≤ 0.0005) every probability then
  stays above 0.5, so the model is always long. R's xgboost started from 0.5, so the
  configs pin `base_score: 0.5`.

## Replication caveats

* Bit-identical numbers are impossible for several reasons:
  - R and numpy use different random number generators.
  - Yahoo revises its data.
  - ranger and sklearn trees differ, and ranger's `maxstat` rule has no sklearn equivalent
    (that grid has 18 combinations instead of 27).
  - fGarch's ARMA(1,1) mean becomes AR(1) in `arch`.
* One-hot calendar dummies are used for every model. The R forest saw `month` and `weekday`
  as factors.
