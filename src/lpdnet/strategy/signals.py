"""Map forecasts to positions (all positions apply to the return of the forecast day).

``threshold`` is 0 for return forecasts and 0.5 for up-probabilities (XGBoost).
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def long_short(pred: Array, threshold: float = 0.0) -> Array:
    """+1 if the forecast is at or above the threshold, else -1 (``ifelse(pred < 0, -1, 1)``)."""
    return np.where(np.asarray(pred) < threshold, -1.0, 1.0)


def long_out(pred: Array, threshold: float = 0.0) -> Array:
    """+1 if the forecast is at or above the threshold, else 0 (flat)."""
    return np.where(np.asarray(pred) < threshold, 0.0, 1.0)


def proportional(pred: Array, scale: float) -> Array:
    """Position proportional to the forecast, normalised by ``scale``.

    The thesis divided by ``mean(|output|)`` over the *test* period, which uses future
    forecasts. Pass a statistic from data available before the test period instead (here:
    mean absolute forecast on the validation period).
    """
    return np.asarray(pred, dtype=float) / scale


def proportional_long_out(pred: Array, scale: float) -> Array:
    return np.maximum(np.asarray(pred, dtype=float), 0.0) / scale
