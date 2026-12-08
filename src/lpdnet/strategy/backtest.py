"""Vectorised backtests on daily log returns with proportional transaction costs."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def strategy_returns(
    position: Array, returns: Array, fee: float = 0.0, initial_position: float = 0.0
) -> Array:
    """Daily strategy log returns ``pos_t * r_t - fee * |pos_t - pos_{t-1}|``.

    Opening the first position from ``initial_position`` (flat by default) also costs a
    fee. Fractional positions (e.g. the average over an ensemble of nets) are handled
    naturally: a move from 0.4 to 0.6 costs ``0.2 * fee``.
    """
    pos = np.asarray(position, dtype=float)
    r = np.asarray(returns, dtype=float)
    turnover = np.abs(np.diff(np.r_[initial_position, pos]))
    return pos * r - fee * turnover


def buy_and_hold(returns: Array, fee: float = 0.0) -> Array:
    """Always long; one fee for entering the market on the first day."""
    return strategy_returns(np.ones(len(returns)), returns, fee)


def ensemble_position(positions: Array) -> Array:
    """Average position over models (rows = models, columns = time).

    The thesis averaged the *cumulative performances* of 20 nets. Because performance is
    linear in the position, that equals trading the average position, which is what has to
    be used to compute turnover and costs correctly.
    """
    return np.mean(np.atleast_2d(positions), axis=0)
