"""LPD analysis of the net: explanation, attribution, risk overlay and LPD dispersion.

Port of the "LPD Neural Net", "FINAL RM LPD" and "LPD variance" sections of ``main SP500.R``:

1. Train one net (``nn.lpd_seed``) and compute LPD on the test period, in raw units and per
   one training-standard-deviation move of each feature; verify the exact decomposition
   ``forecast_t = LPD0_t + sum_j LPD_tj x_tj``.
2. Attribution: share of forecast variation explained by each feature (sd of LPD_j * x_j),
   mean LPD vs OLS coefficients, and the mean |own second derivative| (QPD).
3. Risk overlay: leave the market when |LPD_k| leaves its rolling quantile band.
4. LPD dispersion across ``nn.variance`` random nets, and the same overlay on it.
5. Frozen linearisation of the traded ensemble (from script 04): each net is replaced by the
   linear model with its *training-period* mean LPD and intercept. If this reproduces the
   net out of sample, the net is a linear model in disguise; if it trades better, the
   net's nonlinear part is fitting noise.
"""

import numpy as np
import pandas as pd

from lpdnet import plotting
from lpdnet.data.features import CALENDAR_COLS, MONTH_COLS, WEEKDAY_COLS
from lpdnet.data.splits import fit_scalers
from lpdnet.explain import shap_utils
from lpdnet.explain.lpd import hessian_diag
from lpdnet.pipeline import (
    frozen_linearisation,
    linear_forecasts,
    load_dataset,
    load_pickle,
    parse_config,
    train_nets,
    write_json,
)
from lpdnet.strategy.backtest import ensemble_position, strategy_returns
from lpdnet.strategy.lpd_risk import lpd_overlay
from lpdnet.strategy.metrics import sharpe_ratio
from lpdnet.strategy.signals import long_out, long_short

BP = 1e4  # report per-sd effects in basis points of daily return


def overlay_table(signals: pd.DataFrame, y: pd.Series, cfg) -> tuple[pd.DataFrame, dict]:
    q, w, fee = cfg.strategy.lpd_risk.quantile, cfg.strategy.lpd_risk.window, cfg.strategy.fee
    rows, daily_by = [], {}
    for col in signals.columns:
        daily, summ = lpd_overlay(signals[col], y, q, w)
        _, summ_c = lpd_overlay(signals[col], y, q, w, fee=fee)
        daily_by[col] = daily
        for rule in ("exit_when_high", "exit_when_low"):
            rows.append(
                {
                    "feature": col,
                    "rule": rule,
                    "sharpe": summ.loc[rule, "sharpe"],
                    "sharpe_costs": summ_c.loc[rule, "sharpe"],
                    "cum_log_return": summ.loc[rule, "cum_log_return"],
                    "max_drawdown": summ.loc[rule, "max_drawdown"],
                    "invested": summ.loc[rule, "invested"],
                }
            )
    table = pd.DataFrame(rows)
    bh = summ.loc["buy_and_hold"]
    table["sharpe_minus_bh"] = table["sharpe"] - bh["sharpe"]
    table["mdd_minus_bh"] = table["max_drawdown"] - bh["max_drawdown"]
    return table, daily_by


def linearisation_table(nets, ds, fee: float) -> pd.DataFrame:
    """Compare each net with its frozen linearisation (training-period mean LPD)."""
    frozen = frozen_linearisation(nets, ds.train.X)
    rows = []
    for split in ("val", "test"):
        X, y = ds[split].X, ds[split].y.to_numpy()
        P = np.array([n.predict(X) for n in nets])
        L = linear_forecasts(frozen, X)
        pairs = list(zip(P, L, strict=True))
        fit_stats = {
            "same_sign_share": float(np.mean(np.sign(P) == np.sign(L))),
            "corr": float(np.mean([np.corrcoef(p, q)[0, 1] for p, q in pairs])),
            "r2": float(np.mean([1 - np.var(p - q) / np.var(p) for p, q in pairs])),
        }
        for rule, signal in (("signum long-short", long_short), ("signum long-out", long_out)):
            for costs in (False, True):
                f = fee if costs else 0.0
                rows.append(
                    {
                        "split": split,
                        "rule": rule,
                        "costs": costs,
                        **fit_stats,
                        "sharpe_net": sharpe_ratio(
                            strategy_returns(ensemble_position([signal(p) for p in P]), y, f)
                        ),
                        "sharpe_frozen_linear": sharpe_ratio(
                            strategy_returns(ensemble_position([signal(q) for q in L]), y, f)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def with_calendar_means(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace the 17 calendar columns by their row means (as in the thesis plots)."""
    out = frame.drop(columns=CALENDAR_COLS)
    out["month (mean)"] = frame[MONTH_COLS].mean(axis=1)
    out["weekday (mean)"] = frame[WEEKDAY_COLS].mean(axis=1)
    return out


def main() -> None:
    cfg = parse_config(__doc__)
    ds, _ = load_dataset(cfg)
    names = ds.feature_names
    core = [c for c in names if c not in CALENDAR_COLS]
    X_test, y_test = ds.test.X, ds.test.y
    sd_train = ds.train.X.std(ddof=0).to_numpy()
    figs, tabs, arts = cfg.out("figures"), cfg.out("tables"), cfg.out("artifacts")

    # 1) single net ----------------------------------------------------------------------
    print(f"[{cfg.name}] training LPD net (seed {cfg.nn.lpd_seed}) ...")
    net = train_nets(cfg, ds, [cfg.nn.lpd_seed])[0]
    J = net.lpd_raw(X_test)
    J0 = net.lpd_intercept_raw(X_test, J)
    identity_err = float(
        np.max(np.abs(J0 + np.sum(J * X_test.to_numpy(), 1) - net.predict(X_test)))
    )
    lpd_raw = pd.DataFrame(J, index=X_test.index, columns=names)
    lpd_std = lpd_raw * sd_train * BP  # effect of a one-sd move of each feature, in bp
    lpd_raw.assign(intercept=J0).to_csv(arts / "lpd_test_raw.csv")
    lpd_std.to_csv(arts / "lpd_test_bp_per_sd.csv")
    print(f"  exact decomposition check: max |LPD0 + LPD.x - forecast| = {identity_err:.2e}")

    plotting.save(
        plotting.small_multiples(
            with_calendar_means(lpd_std),
            f"LPD over the test period: forecast change for a 1-sd feature move ({cfg.name})",
            ylabel="bp",
            ncols=4,
        ),
        figs / "lpd_test_small_multiples.png",
    )

    # 2) attribution ---------------------------------------------------------------------
    contrib = J * X_test.to_numpy()
    share = pd.Series(contrib.std(axis=0), index=names)
    xs, ys = fit_scalers(cfg.scaling, ds.train.X, ds.train.y)
    H = hessian_diag(net.model, xs.transform(X_test))  # model units
    # back to raw units (d2y/dx_j^2 = H * s_y / s_j^2), then per 1-sd move squared, in bp
    qpd = H * ys.scale[0] / xs.scale**2 * sd_train**2 * BP
    attribution = pd.DataFrame(
        {
            "share_of_forecast_variation": share / share.sum(),
            "mean_lpd_raw": lpd_raw.mean(),
            "mean_lpd_bp_per_sd": lpd_std.mean(),
            "sd_lpd_bp_per_sd": lpd_std.std(),
            "mean_abs_qpd_bp_per_sd2": np.abs(qpd).mean(axis=0),
        }
    ).sort_values("share_of_forecast_variation", ascending=False)
    attribution.to_csv(tabs / "lpd_attribution.csv")
    print(attribution.head(8).round(4).to_string())

    # Mean LPD vs OLS, both on the training period and per 1-sd move (comparable scales).
    Xtr = ds.train.X[core]
    Z = (Xtr - Xtr.mean()) / Xtr.std(ddof=0)
    beta = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z], ds.train.y.to_numpy(), rcond=None)[0][1:]
    lpd_train_sd = (
        pd.DataFrame(net.lpd_raw(ds.train.X), columns=names)[core] * Xtr.std(ddof=0).to_numpy() * BP
    )
    comp = pd.DataFrame(
        {"mean LPD (net)": lpd_train_sd.mean().to_numpy(), "OLS coefficient": beta * BP}, index=core
    )
    comp.to_csv(tabs / "lpd_vs_ols_train.csv")
    plotting.save(
        plotting.paired_bars(
            comp,
            f"Mean LPD vs linear regression, training period ({cfg.name})",
            "forecast change for a 1-sd move (bp)",
        ),
        figs / "lpd_vs_ols.png",
    )

    # SHAP for the same net, compared with the LPD-based local attribution
    # LPD_tj * (x_tj - mean_j): for a locally linear model both coincide.
    if shap_utils.shap_available():
        X_shap = X_test.iloc[:: max(1, len(X_test) // cfg.explain.shap_max_rows)]
        background = ds.train.X.sample(cfg.explain.shap_background, random_state=cfg.seed)
        expl = shap_utils.permutation_shap(net.predict, X_shap, background, seed=cfg.seed)
        shap_utils.beeswarm(expl, f"S&P 500: SHAP values, NN ({cfg.name})", figs / "shap_nn.png")
        lpd_local = np.abs(lpd_raw.loc[X_shap.index] * (X_shap - background.mean())).mean()
        vs = pd.DataFrame(
            {
                "mean_abs_shap_bp": shap_utils.mean_abs_shap(expl, names) * BP,
                "mean_abs_lpd_attribution_bp": lpd_local * BP,
            }
        ).sort_values("mean_abs_shap_bp", ascending=False)
        vs.to_csv(tabs / "lpd_vs_shap_nn.csv")
        rho = vs.rank().corr(method="spearman").iloc[0, 1]
        print(f"  rank correlation of SHAP and LPD attributions: {rho:.2f}")

    # 3) risk overlay on |LPD| ------------------------------------------------------------
    table, daily_by = overlay_table(lpd_raw[core].abs(), y_test, cfg)
    table.to_csv(tabs / "lpd_overlay_abs_lpd.csv", index=False)
    plotting.save(
        plotting.overlay_grid(
            daily_by, f"Risk overlay on |LPD|, cumulative log returns ({cfg.name})"
        ),
        figs / "lpd_overlay_abs_lpd.png",
    )
    print("\nRisk overlay on |LPD| (Sharpe minus buy-and-hold):")
    print(
        table.pivot(index="feature", columns="rule", values="sharpe_minus_bh").round(3).to_string()
    )

    # 4) LPD dispersion across random nets --------------------------------------------------
    seeds = cfg.nn.variance.seeds
    print(f"\n[{cfg.name}] training {len(seeds)} nets for LPD dispersion ...")
    nets = train_nets(cfg, ds, seeds, verbose=False)
    L = np.array([n.lpd_raw(X_test) for n in nets])  # (nets, T, p)
    np.savez_compressed(
        arts / "lpd_test_variance_nets.npz",
        lpd=L,
        seeds=np.array(seeds),
        dates=X_test.index.astype("int64"),
        features=np.array(names),
    )
    lpd_sd = pd.DataFrame(L.std(axis=0, ddof=1), index=X_test.index, columns=names) * sd_train * BP
    plotting.save(
        plotting.small_multiples(
            lpd_sd[core],
            f"LPD dispersion across {len(seeds)} random nets (sd, bp per 1-sd move; {cfg.name})",
            ncols=4,
            reference=y_test.cumsum(),
            reference_label="Buy-and-hold cumulative log return (test)",
            sharey=False,
        ),
        figs / "lpd_dispersion.png",
    )
    disp = pd.DataFrame(
        {
            "mean_lpd_bp_per_sd": (L.mean(axis=0) * sd_train * BP).mean(axis=0),
            "mean_sd_across_nets": lpd_sd.mean().to_numpy(),
        },
        index=names,
    )
    disp["signal_to_noise"] = disp["mean_lpd_bp_per_sd"].abs() / disp["mean_sd_across_nets"]
    disp.to_csv(tabs / "lpd_dispersion_summary.csv")

    table_sd, daily_sd = overlay_table(lpd_sd[core], y_test, cfg)
    table_sd.to_csv(tabs / "lpd_overlay_dispersion.csv", index=False)
    plotting.save(
        plotting.overlay_grid(
            daily_sd, f"Risk overlay on LPD dispersion, cumulative log returns ({cfg.name})"
        ),
        figs / "lpd_overlay_dispersion.png",
    )

    # 5) frozen linearisation of the traded ensemble ------------------------------------------
    lin = linearisation_table(load_pickle(arts / "nn_ensemble.pkl"), ds, cfg.strategy.fee)
    lin.to_csv(tabs / "lpd_linearisation.csv", index=False)
    lin_test = lin[(lin.split == "test") & ~lin.costs]
    print("\nFrozen linearisation (training-period mean LPD) vs the net, test period, no costs:")
    print(lin_test.round(3).to_string(index=False))

    write_json(
        arts / "lpd_summary.json",
        {
            "l2_lambda": cfg.nn.train.l2_lambda,
            "linearisation_test_same_sign_share": float(lin_test["same_sign_share"].iloc[0]),
            "linearisation_test_r2": float(lin_test["r2"].iloc[0]),
            "decomposition_max_abs_error": identity_err,
            "overlay_abs_lpd_median_sharpe_minus_bh": table.groupby("rule")["sharpe_minus_bh"]
            .median()
            .to_dict(),
            "overlay_dispersion_median_sharpe_minus_bh": table_sd.groupby("rule")["sharpe_minus_bh"]
            .median()
            .to_dict(),
            "top_feature_by_forecast_variation": attribution.index[0],
            "top_feature_share": float(attribution["share_of_forecast_variation"].iloc[0]),
        },
    )
    print("\nRisk overlay on LPD dispersion (Sharpe minus buy-and-hold):")
    print(
        table_sd.pivot(index="feature", columns="rule", values="sharpe_minus_bh")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
