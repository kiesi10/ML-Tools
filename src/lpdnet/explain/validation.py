"""Fit a net on synthetic data with known derivatives and compare its LPD with the truth."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from lpdnet.data.splits import AffineScaler
from lpdnet.nn.mlp import MLP
from lpdnet.nn.training import TrainConfig, fit

Array = np.ndarray


def fit_scaled_net(
    X: Array,
    y: Array,
    hidden: Sequence[int] = (50, 30),
    activation: str = "sigmoid",
    train: TrainConfig | None = None,
    seed: int = 0,
):
    """Standardise, fit an MLP and return a ``ScaledNet`` (forecasts/LPD in raw units)."""
    from lpdnet.pipeline import ScaledNet  # local import avoids a circular import

    train = train or TrainConfig(epochs=200, optimizer="adam", learning_rate=1e-3, batch_size=64)
    xs = AffineScaler(X.mean(axis=0), X.std(axis=0))
    ys = AffineScaler(np.array([y.mean()]), np.array([y.std()]))
    model = MLP(X.shape[1], hidden, activation=activation, init="xavier", seed=seed)
    res = fit(model, xs.transform(X), ys.transform(y[:, None])[:, 0], train, seed=seed)
    return ScaledNet(res.model, xs, ys, seed, res)
