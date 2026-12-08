"""LPD-based risk management (port of ``quantile_computation_for_risk_management_with LPD_QPD.R``).

Idea: an unusually large or small sensitivity of the net to a feature (``|LPD_k|``) flags
an unusual market regime. Leave the market on such days:

* ``exit_when_high``: flat if ``|LPD_k,t|`` exceeds the rolling upper quantile
  (``weight_trade_up`` in R)
* ``exit_when_low``:  flat if ``|LPD_k,t|`` falls below the rolling lower quantile
  (``weight_trade_low`` in R)

Timing: ``LPD_t`` is computed from features known at the close of ``t-1``. It is compared with
the rolling quantile up to ``t-1`` (lagged by one day, as in R) and the resulting position
is applied to the return of day ``t``. On the first day there is no lagged quantile and the
strategy stays invested (R dropped that row).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lpdnet.strategy.backtest import strategy_returns
from lpdnet.strategy.metrics import performance


def rolling_quantile(x: pd.Series, window: int, q: float) -> pd.Series:
    """Trailing quantile including the current value; the window is truncated at the start.

    Equals ``apply.rolling_marcsmodified`` in R (quantile type 7 = linear interpolation).
    """
    return x.rolling(window, min_periods=1).quantile(q, interpolation="linear")


def exit_positions(x: pd.Series, quantile: float, window: int) -> pd.DataFrame:
    """Positions (1 = invested, 0 = flat) for both exit rules, plus the quantile bands."""
    q_up = rolling_quantile(x, window, quantile)
    q_low = rolling_quantile(x, window, 1.0 - quantile)
    up_lag, low_lag = q_up.shift(1), q_low.shift(1)
    exit_high = np.where(up_lag.isna(), 1.0, (x <= up_lag).astype(float))
    exit_low = np.where(low_lag.isna(), 1.0, (x >= low_lag).astype(float))
    return pd.DataFrame(
        {
            "signal": x,
            "q_up": q_up,
            "q_low": q_low,
            "exit_when_high": exit_high,
            "exit_when_low": exit_low,
        },
        index=x.index,
    )


def lpd_overlay(
    signal: pd.Series, returns: pd.Series, quantile: float, window: int, fee: float = 0.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest both exit rules on ``signal`` (e.g. ``|LPD_k|`` or the LPD dispersion).

    Returns ``(daily, summary)``: daily strategy log returns / positions and a summary table
    (cumulative log return, Sharpe ratio, max drawdown, fraction of days invested).
    """
    if not signal.index.equals(returns.index):
        raise ValueError("signal and returns must share the same index")
    pos = exit_positions(signal, quantile, window)
    daily = pd.DataFrame(index=returns.index)
    daily["buy_and_hold"] = strategy_returns(np.ones(len(returns)), returns, fee)
    for rule in ("exit_when_high", "exit_when_low"):
        daily[rule] = strategy_returns(pos[rule].to_numpy(), returns.to_numpy(), fee)
        daily[f"position_{rule}"] = pos[rule].to_numpy()
    rows = {}
    for rule in ("buy_and_hold", "exit_when_high", "exit_when_low"):
        perf = performance(daily[rule].to_numpy())
        perf["invested"] = 1.0 if rule == "buy_and_hold" else float(pos[rule].mean())
        rows[rule] = perf
    return daily, pd.DataFrame(rows).T
