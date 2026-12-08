"""Validation-period model selection (``rank_total`` in ``main SP500.R``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RANK_WEIGHTS = {"sharpe_long_out": 0.5, "sharpe_long_short": 0.5, "accuracy": 0.8, "auc": 0.2}


def add_ranks(table: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Rank every metric (1 = best, ties share the smallest rank as R's ``ties.method="min"``)
    and add the weighted ``rank_total`` (lower is better)."""
    weights = weights or RANK_WEIGHTS
    out = table.copy()
    total = np.zeros(len(out))
    for col, w in weights.items():
        r = rankdata(-out[col].to_numpy(dtype=float), method="min")
        out[f"rank_{col}"] = r
        total += w * r
    out["rank_total"] = total
    return out


def top_k(table: pd.DataFrame, k: int) -> pd.DataFrame:
    return table.sort_values("rank_total", kind="stable").head(k)


def ensemble_weights(rank_total: np.ndarray, kind: str = "equal") -> np.ndarray:
    """``equal``: 1/k each. ``inverse_rank``: proportional to ``1 / rank_total`` (normalised)."""
    rank_total = np.asarray(rank_total, dtype=float)
    if kind == "equal":
        w = np.ones_like(rank_total)
    elif kind == "inverse_rank":
        w = 1.0 / rank_total
    else:
        raise ValueError(kind)
    return w / w.sum()
