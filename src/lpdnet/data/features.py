"""Feature engineering (port of ``create_lags`` and the feature block of ``main SP500.R``).

Every feature in row ``t`` is known at the close of day ``t-1``, so it can be used to
forecast the log return of day ``t`` (the target):

* ``lag_1 .. lag_n``           log returns of days ``t-1 .. t-n``
* ``roll_mean_w``              mean of ``lag_1 .. lag_w`` for ``w`` = 5, 10, ...
* ``diff_log_volume_lag_1``    change in log volume on day ``t-1``
* ``diff_sigma_t``             change of the one-step-ahead GARCH volatility (uses data <= t-1)
* ``month_*`` / ``weekday_*``  calendar one-hot dummies (deterministic)

The weekday is taken from ``DatetimeIndex.dayofweek`` (R's ``weekdays()`` is locale-dependent).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lpdnet.config import FeatureConfig
from lpdnet.data.garch import garch_sigma

TARGET = "log_return"
MONTH_COLS = [f"month_{m:02d}" for m in range(1, 13)]
WEEKDAY_COLS = ["weekday_mon", "weekday_tue", "weekday_wed", "weekday_thu", "weekday_fri"]
CALENDAR_COLS = MONTH_COLS + WEEKDAY_COLS


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing, zero or infinite price/volume (as in the thesis)."""
    ok = (
        np.isfinite(prices["adjusted"])
        & np.isfinite(prices["volume"])
        & (prices["adjusted"] > 0)
        & (prices["volume"] > 0)
    )
    return prices.loc[ok].sort_index()


def build_features(
    prices: pd.DataFrame, cfg: FeatureConfig, train_end: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(frame, garch_params)``; ``frame`` holds the target and all features."""
    df = clean_prices(prices)
    log_ret = np.log(df["adjusted"]).diff()
    d_log_vol = np.log(df["volume"]).diff()
    sigma, garch_params = garch_sigma(log_ret, train_end, cfg.garch)
    sigma = sigma.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out[TARGET] = log_ret
    out["diff_sigma_t"] = sigma.diff()
    lag_cols = []
    for i in range(1, cfg.n_lags + 1):
        col = f"lag_{i}"
        out[col] = log_ret.shift(i)
        lag_cols.append(col)
    out["diff_log_volume_lag_1"] = d_log_vol.shift(1)
    for w in range(cfg.rolling_step, cfg.n_lags + 1, cfg.rolling_step):
        out[f"roll_mean_{w}"] = out[lag_cols[:w]].mean(axis=1)

    if (df.index.day_of_week > 4).any():
        raise ValueError("Unexpected weekend dates in price data")
    months = df.index.month
    for m, col in enumerate(MONTH_COLS, start=1):
        out[col] = (months == m).astype(float)
    dow = df.index.day_of_week
    for d, col in enumerate(WEEKDAY_COLS):
        out[col] = (dow == d).astype(float)

    out = out.dropna()
    out.index.name = "date"
    return out, garch_params


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c != TARGET]
