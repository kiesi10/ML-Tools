"""One evaluation pipeline for every model family (replaces three copy-pasted R blocks).

1. Validation period: every model of the grid gets trading and direction metrics, then the
   ``rank_total`` score.
2. Test period, for the best model and the top-k ensembles (equal and inverse-rank weights;
   ensembles average the scores, then apply the threshold): long-out and long-short returns,
   with and without transaction costs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from lpdnet.config import Config
from lpdnet.data.splits import Dataset
from lpdnet.models.baselines import FittedModel
from lpdnet.pipeline import result_row
from lpdnet.strategy import signals
from lpdnet.strategy.backtest import strategy_returns
from lpdnet.strategy.metrics import classification_metrics, performance
from lpdnet.strategy.selection import add_ranks, ensemble_weights, top_k

RULES = {"long-out": signals.long_out, "long-short": signals.long_short}


@dataclass
class FamilyResult:
    validation: pd.DataFrame  # one row per grid model, with ranks
    top: pd.DataFrame
    best: FittedModel
    rows: list[dict]  # long-format test results
    daily: dict[str, dict[str, pd.Series]]  # variant -> {label: daily returns}


def validation_table(models: Sequence[FittedModel], ds: Dataset) -> pd.DataFrame:
    y = ds.val.y.to_numpy()
    rows = []
    for m in models:
        s = m.score(ds.val.X)
        perf_lo = performance(strategy_returns(signals.long_out(s, m.threshold), y))
        perf_ls = performance(strategy_returns(signals.long_short(s, m.threshold), y))
        rows.append(
            {
                "model": m.index,
                **{f"param_{k}": v for k, v in m.params.items()},
                "cum_long_out": perf_lo["cum_log_return"],
                "cum_long_short": perf_ls["cum_log_return"],
                "sharpe_long_out": perf_lo["sharpe"],
                "sharpe_long_short": perf_ls["sharpe"],
                "mdd_long_out": perf_lo["max_drawdown"],
                "mdd_long_short": perf_ls["max_drawdown"],
                **classification_metrics(y, s, m.threshold),
            }
        )
    table = pd.DataFrame(rows).set_index("model")
    # A grid model with a constant forecast has an undefined AUC/Sharpe: rank it last.
    return add_ranks(table.fillna({"auc": 0.5}).fillna(-np.inf))


def evaluate_family(
    family: str, models: Sequence[FittedModel], ds: Dataset, cfg: Config
) -> FamilyResult:
    val = validation_table(models, ds)
    top = top_k(val, cfg.baselines.top_k)
    by_index = {m.index: m for m in models}
    best = by_index[int(top.index[0])]
    threshold = best.threshold
    y = ds.test.y
    fee = cfg.strategy.fee

    scores = {
        "best": best.score(ds.test.X),
        "ensemble": _weighted_score(top, by_index, ds, "equal"),
        "weighted ensemble": _weighted_score(top, by_index, ds, "inverse_rank"),
    }
    rows, daily = [], {}
    for variant, s in scores.items():
        daily[variant] = {"Buy-and-hold": y}
        for rule, fn in RULES.items():
            pos = fn(s, threshold)
            for costs in (False, True):
                r = strategy_returns(pos, y.to_numpy(), fee if costs else 0.0)
                rows.append(result_row(family, variant, rule, costs, r))
                if not costs:
                    daily[variant][f"{family} {variant} {rule}"] = pd.Series(r, index=y.index)
    return FamilyResult(val, top, best, rows, daily)


def _weighted_score(top: pd.DataFrame, by_index, ds: Dataset, kind: str) -> np.ndarray:
    w = ensemble_weights(top["rank_total"].to_numpy(), kind)
    preds = np.array([by_index[int(i)].score(ds.test.X) for i in top.index])
    return w @ preds
