"""Performance and classification metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

Array = np.ndarray
TRADING_DAYS = 252


def cumulative_log_return(r: Array) -> float:
    return float(np.sum(r))


def sharpe_ratio(r: Array, periods: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio with zero risk-free rate.

    Same as ``SharpeRatio.annualized(geometric = FALSE)``: ``mean / sd * sqrt(252)``.
    """
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")


def max_drawdown(log_r: Array) -> float:
    """Largest peak-to-trough loss of the wealth path ``exp(cumsum(log_r))``, starting at 1.

    ``PerformanceAnalytics::maxDrawdown`` compounds ``1 + r``, i.e. treats the log returns
    as simple returns; for daily data the difference is small but not zero.
    """
    wealth = np.exp(np.r_[0.0, np.cumsum(np.asarray(log_r, dtype=float))])
    peak = np.maximum.accumulate(wealth)
    return float(np.max(1.0 - wealth / peak))


def performance(r: Array) -> dict[str, float]:
    return {
        "cum_log_return": cumulative_log_return(r),
        "sharpe": sharpe_ratio(r),
        "max_drawdown": max_drawdown(r),
    }


def classification_metrics(
    returns: Array, score: Array, threshold: float = 0.0
) -> dict[str, float]:
    """Direction-of-change metrics; "positive" means a non-negative return."""
    actual = np.asarray(returns) >= 0
    pred = np.asarray(score) >= threshold
    tp = np.sum(actual & pred)
    tn = np.sum(~actual & ~pred)
    fp = np.sum(~actual & pred)
    fn = np.sum(actual & ~pred)

    def div(a, b):
        return float(a / b) if b else float("nan")

    precision, sensitivity = div(tp, tp + fp), div(tp, tp + fn)
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if np.isfinite(precision) and (precision + sensitivity) > 0
        else float("nan")
    )
    try:
        auc = float(roc_auc_score(actual, score))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": div(tp + tn, actual.size),
        "sensitivity": sensitivity,
        "specificity": div(tn, tn + fp),
        "precision": precision,
        "f1": f1,
        "auc": auc,
    }
