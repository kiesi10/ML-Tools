"""Benchmark models: random forest / extra trees, XGBoost and RBF-SVR.

Port of the RF, XGBoost and SVM sections of ``main SP500.R``: grid search, validation-period
ranking (``rank_total``), best model and top-k ensembles on the test period, transaction
costs, SHAP for the best model of each family and the analytic LPD of the best SVR.
"""

import pandas as pd

from lpdnet import plotting
from lpdnet.data.features import CALENDAR_COLS
from lpdnet.evaluation import evaluate_family
from lpdnet.explain import shap_utils
from lpdnet.explain.svr_lpd import svr_rbf_lpd
from lpdnet.models.baselines import fit_rf_grid, fit_svr_grid, fit_xgb_grid
from lpdnet.pipeline import load_dataset, parse_config, write_results

BP = 1e4


def main() -> None:
    cfg = parse_config(__doc__)
    ds, _ = load_dataset(cfg)
    figs, tabs = cfg.out("figures"), cfg.out("tables")
    b = cfg.baselines

    families = {
        "RF": lambda: fit_rf_grid(b.rf, ds.train.X, ds.train.y),
        "XGB": lambda: fit_xgb_grid(b.xgb, ds.train.X, ds.train.y, ds.val.X, ds.val.y),
        "SVM": lambda: fit_svr_grid(b.svr, ds.train.X, ds.train.y),
    }
    has_shap = shap_utils.shap_available()
    X_shap = ds.test.X.iloc[:: max(1, len(ds.test.X) // cfg.explain.shap_max_rows)]
    background = ds.train.X.sample(cfg.explain.shap_background, random_state=cfg.seed)

    for family, fit in families.items():
        print(f"[{cfg.name}] fitting {family} grid ...")
        models = fit()
        res = evaluate_family(family, models, ds, cfg)
        res.validation.to_csv(tabs / f"validation_{family.lower()}.csv")
        write_results(cfg, family.lower(), res.rows)
        print(f"  best {family}: #{res.best.index} {res.best.params}")
        print(pd.DataFrame(res.rows).query("not costs").round(3).to_string(index=False))

        for variant, daily in res.daily.items():
            plotting.save(
                plotting.cumulative_performance(
                    daily,
                    f"S&P 500 test period: buy-and-hold vs {family} {variant}",
                    f"config: {cfg.name}, no costs; selection on 2016-2019",
                ),
                figs / f"{family.lower()}_{variant.replace(' ', '_')}_performance.png",
            )

        if has_shap:
            best = res.best
            if family in ("RF", "XGB"):
                expl = shap_utils.tree_shap(best.model, X_shap)
            else:
                expl = shap_utils.permutation_shap(best.score, X_shap, background, seed=cfg.seed)
            shap_utils.mean_abs_shap(expl, ds.feature_names).to_csv(
                tabs / f"shap_{family.lower()}.csv"
            )
            shap_utils.beeswarm(
                expl,
                f"S&P 500: SHAP values, best {family} ({cfg.name})",
                figs / f"shap_{family.lower()}.png",
            )

        if family == "SVM":
            J = pd.DataFrame(
                svr_rbf_lpd(res.best.model, ds.test.X),
                index=ds.test.dates,
                columns=ds.feature_names,
            )
            per_sd = J * ds.train.X.std(ddof=0).to_numpy() * BP
            per_sd.to_csv(cfg.out("artifacts") / "lpd_svm_test_bp_per_sd.csv")
            core = per_sd.drop(columns=CALENDAR_COLS)
            plotting.save(
                plotting.small_multiples(
                    core,
                    f"LPD of the best SVR, bp per 1-sd move ({cfg.name})",
                    ylabel="bp",
                    ncols=4,
                    color=plotting.PALETTE[1],
                ),
                figs / "lpd_svm_small_multiples.png",
            )


if __name__ == "__main__":
    main()
