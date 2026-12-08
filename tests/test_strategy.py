import numpy as np
import pandas as pd
import pytest

from lpdnet.strategy import signals
from lpdnet.strategy.backtest import buy_and_hold, ensemble_position, strategy_returns
from lpdnet.strategy.lpd_risk import exit_positions, lpd_overlay, rolling_quantile
from lpdnet.strategy.metrics import classification_metrics, max_drawdown, sharpe_ratio
from lpdnet.strategy.selection import add_ranks, ensemble_weights, top_k


def test_signals():
    pred = np.array([-0.2, 0.0, 0.3])
    assert signals.long_short(pred).tolist() == [-1, 1, 1]
    assert signals.long_out(pred).tolist() == [0, 1, 1]
    assert signals.long_out(np.array([0.4, 0.6]), threshold=0.5).tolist() == [0, 1]
    np.testing.assert_allclose(signals.proportional_long_out(pred, 0.1), [0, 0, 3])


def test_strategy_returns_with_costs_by_hand():
    r = np.array([0.01, -0.02, 0.03, 0.01])
    pos = np.array([1, -1, -1, 0])
    fee = 0.001
    # turnover: |1-0|, |-1-1|, 0, |0+1| -> 1, 2, 0, 1
    expected = [0.01 - fee, 0.02 - 2 * fee, -0.03, 0.0 - fee]
    np.testing.assert_allclose(strategy_returns(pos, r, fee), expected)
    np.testing.assert_allclose(buy_and_hold(r, fee), [0.01 - fee, -0.02, 0.03, 0.01])


def test_ensemble_position_equals_mean_of_cumulative_performances():
    """Averaging the nets' cumulative performances (thesis) == trading the mean position."""
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 50)
    pos = rng.choice([-1.0, 1.0], size=(20, 50))
    mean_of_cumsums = np.mean([np.cumsum(p * r) for p in pos], axis=0)
    np.testing.assert_allclose(
        np.cumsum(strategy_returns(ensemble_position(pos), r)), mean_of_cumsums
    )


def test_metrics_known_values():
    r = np.array([0.01, 0.02, -0.01, 0.0])
    assert sharpe_ratio(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    # wealth: 1, e^.01, e^.03, e^.02, e^.02 -> drawdown 1 - e^-.01
    assert max_drawdown(r) == pytest.approx(1 - np.exp(-0.01))
    assert max_drawdown(np.array([-0.1])) == pytest.approx(1 - np.exp(-0.1))
    m = classification_metrics(np.array([0.1, -0.1, 0.2, -0.3]), np.array([0.5, 0.2, -0.1, -0.4]))
    assert m["accuracy"] == 0.5 and m["sensitivity"] == 0.5 and m["specificity"] == 0.5
    assert m["auc"] == pytest.approx(0.75)


def test_rank_total_with_ties():
    t = pd.DataFrame(
        {
            "sharpe_long_out": [1.0, 1.0, 0.5],
            "sharpe_long_short": [0.2, 0.3, 0.1],
            "accuracy": [0.52, 0.55, 0.55],
            "auc": [0.5, 0.51, 0.49],
        }
    )
    ranked = add_ranks(t)
    assert ranked["rank_sharpe_long_out"].tolist() == [1, 1, 3]
    assert ranked["rank_accuracy"].tolist() == [3, 1, 1]
    expected = [0.5 * 1 + 0.5 * 2 + 0.8 * 3 + 0.2 * 2, 0.5 + 0.5 + 0.8 + 0.2, 1.5 + 1.5 + 0.8 + 0.6]
    np.testing.assert_allclose(ranked["rank_total"], expected)
    assert top_k(ranked, 1).index[0] == 1
    np.testing.assert_allclose(
        ensemble_weights(np.array([1.0, 2.0, 4.0]), "inverse_rank"), np.array([4, 2, 1]) / 7
    )


def test_rolling_quantile_matches_truncated_window():
    x = pd.Series(np.random.default_rng(1).normal(size=30))
    rq = rolling_quantile(x, 5, 0.8)
    for t in (0, 2, 4, 10, 29):
        window = x.iloc[max(0, t - 4) : t + 1]
        assert rq.iloc[t] == pytest.approx(np.quantile(window, 0.8))


def test_exit_signal_uses_only_past_quantiles():
    x = pd.Series([1.0, 1.0, 1.0, 1.0, 10.0, 1.0])
    pos = exit_positions(x, quantile=0.8, window=3)
    # Day 4 spikes above the quantile of days <= 3 -> exit on day 4 (high rule).
    assert pos["exit_when_high"].tolist() == [1, 1, 1, 1, 0, 1]
    # Changing a future value must not change today's position.
    x2 = x.copy()
    x2.iloc[5] = -100
    pd.testing.assert_series_equal(
        exit_positions(x2, 0.8, 3)["exit_when_high"].iloc[:5], pos["exit_when_high"].iloc[:5]
    )


def test_overlay_summary():
    idx = pd.bdate_range("2020-01-01", periods=100)
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0, 0.01, 100), index=idx)
    sig = pd.Series(np.abs(rng.normal(size=100)), index=idx)
    daily, summary = lpd_overlay(sig, r, 0.8, 20)
    assert set(summary.index) == {"buy_and_hold", "exit_when_high", "exit_when_low"}
    assert 0.6 < summary.loc["exit_when_high", "invested"] < 0.95
    np.testing.assert_allclose(daily["buy_and_hold"], r)
