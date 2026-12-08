"""Train an ensemble of randomly initialised nets and evaluate four trading rules on the test set.

Port of the "Neural Net" section of ``main SP500.R``:

* sign rule (long-short and long-out) and proportional rule (long-short and long-out),
* ensemble = average position over all nets (identical to averaging their cumulative
  performances, as in the thesis, but it gives the correct turnover for costs),
* the proportional rule is normalised with the validation-period mean |forecast|
  (the thesis used the test period, which is look-ahead),
* costs: ``fee * |position change|`` on the ensemble position.
"""

import numpy as np
import pandas as pd

from lpdnet import plotting
from lpdnet.pipeline import (
    l2_study,
    load_dataset,
    parse_config,
    result_row,
    save_pickle,
    train_nets,
    write_results,
)
from lpdnet.strategy import signals
from lpdnet.strategy.backtest import buy_and_hold, ensemble_position, strategy_returns
from lpdnet.strategy.metrics import classification_metrics, performance


def main() -> None:
    cfg = parse_config(__doc__)
    ds, _ = load_dataset(cfg)
    y_test = ds.test.y
    fee = cfg.strategy.fee

    if cfg.nn.train.l2_study_grid:
        print(f"[{cfg.name}] L2 study on the validation period (reported, not selected) ...")
        l2_study(cfg, ds)
    print(
        f"[{cfg.name}] training {cfg.nn.ensemble.n} nets "
        f"(L2 lambda = {cfg.nn.train.l2_lambda:g}) ..."
    )
    nets = train_nets(cfg, ds, cfg.nn.ensemble.seeds)
    save_pickle(nets, cfg.out("artifacts") / "nn_ensemble.pkl")

    pred_test = np.array([n.predict(ds.test.X) for n in nets])  # (nets, T)
    pred_val = np.array([n.predict(ds.val.X) for n in nets])
    scale = np.mean(np.abs(pred_val), axis=1, keepdims=True)  # validation-period normaliser

    positions = {
        "signum long-short": np.array([signals.long_short(p) for p in pred_test]),
        "signum long-out": np.array([signals.long_out(p) for p in pred_test]),
        "proportional long-short": pred_test / scale,
        "proportional long-out": np.maximum(pred_test, 0) / scale,
    }

    rows, daily = [], {"Buy-and-hold": pd.Series(y_test.to_numpy(), index=y_test.index)}
    rows.append(result_row("Buy-and-hold", "-", "long", False, y_test.to_numpy()))
    rows.append(result_row("Buy-and-hold", "-", "long", True, buy_and_hold(y_test.to_numpy(), fee)))
    per_net = []
    for rule, pos in positions.items():
        ens = ensemble_position(pos)
        for costs in (False, True):
            r = strategy_returns(ens, y_test.to_numpy(), fee if costs else 0.0)
            rows.append(result_row("NN", "ensemble", rule, costs, r))
            if not costs:
                daily[f"NN {rule}"] = pd.Series(r, index=y_test.index)
        for k, p in enumerate(pos):
            perf = performance(strategy_returns(p, y_test.to_numpy()))
            per_net.append({"rule": rule, "seed": nets[k].seed, **perf})
    write_results(cfg, "nn", rows)

    per_net = pd.DataFrame(per_net)
    per_net.to_csv(cfg.out("tables") / "nn_individual_nets.csv", index=False)
    bh_sharpe = performance(y_test.to_numpy())["sharpe"]
    dispersion = per_net.groupby("rule")["sharpe"].describe()[["mean", "std", "min", "max"]]
    dispersion["share_beating_bh"] = (
        per_net.assign(b=per_net.sharpe > bh_sharpe + 1e-9).groupby("rule")["b"].mean()
    )
    dispersion.to_csv(cfg.out("tables") / "nn_sharpe_dispersion.csv")

    cls = classification_metrics(y_test.to_numpy(), pred_test.mean(axis=0))
    pd.Series(cls).to_csv(cfg.out("tables") / "nn_classification_test.csv")

    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    print("\nSharpe dispersion across individual nets (no costs):\n", dispersion.round(3))
    print("\nEnsemble direction metrics (test):", {k: round(v, 3) for k, v in cls.items()})

    # Figures --------------------------------------------------------------------------
    figs = cfg.out("figures")
    sign_paths = pd.DataFrame(
        {
            n.seed: np.cumsum(p * y_test.to_numpy())
            for n, p in zip(nets, positions["signum long-short"], strict=True)
        },
        index=y_test.index,
    )
    plotting.save(
        plotting.ensemble_paths(
            sign_paths,
            daily["NN signum long-short"],
            daily["Buy-and-hold"],
            f"S&P 500 test period: {len(nets)} random nets, signum long-short ({cfg.name})",
        ),
        figs / "nn_random_nets_signum.png",
    )
    for kind in ("signum", "proportional"):
        sub = {k: v for k, v in daily.items() if k == "Buy-and-hold" or kind in k}
        plotting.save(
            plotting.cumulative_performance(
                sub,
                f"S&P 500: buy-and-hold vs NN ensemble, {kind} rules",
                f"config: {cfg.name}, no costs",
            ),
            figs / f"nn_{kind}_performance.png",
        )
    plotting.save(
        plotting.training_curves(
            [n.train.train_loss for n in nets], f"Training MSE per epoch ({cfg.name}, scaled units)"
        ),
        figs / "nn_training_curves.png",
    )


if __name__ == "__main__":
    main()
