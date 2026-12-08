"""Chronological train / validation / test split and train-only scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lpdnet.config import ScalingConfig
from lpdnet.data.features import CALENDAR_COLS, TARGET, feature_columns

Array = np.ndarray
SPLITS = ("train", "val", "test")


@dataclass
class Split:
    X: pd.DataFrame
    y: pd.Series

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.X.index


@dataclass
class Dataset:
    train: Split
    val: Split
    test: Split

    @property
    def feature_names(self) -> list[str]:
        return list(self.train.X.columns)

    def __getitem__(self, name: str) -> Split:
        if name not in SPLITS:
            raise KeyError(name)
        return getattr(self, name)


def split_by_date(frame: pd.DataFrame, train_end: str, val_end: str) -> Dataset:
    """train: ``<= train_end``, validation: ``(train_end, val_end]``, test: ``> val_end``."""
    cols = feature_columns(frame)
    te, ve = pd.Timestamp(train_end), pd.Timestamp(val_end)
    parts = {
        "train": frame.loc[frame.index <= te],
        "val": frame.loc[(frame.index > te) & (frame.index <= ve)],
        "test": frame.loc[frame.index > ve],
    }
    return Dataset(**{k: Split(v[cols], v[TARGET]) for k, v in parts.items()})


@dataclass
class AffineScaler:
    """Column-wise ``(x - center) / scale``."""

    center: Array
    scale: Array

    def transform(self, X) -> Array:
        return (np.asarray(X, dtype=float) - self.center) / self.scale

    def inverse(self, Xs) -> Array:
        return np.asarray(Xs, dtype=float) * self.scale + self.center


def fit_scalers(
    cfg: ScalingConfig, X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[AffineScaler, AffineScaler]:
    """Input and target scalers estimated on the training split only.

    * ``thesis``: identity, except calendar dummies divided by ``dummy_divisor``
      (``NN_train_set[16:32] / 1000`` in R); target unscaled.
    * ``standard``: z-scores for every input and for the target.
    """
    p = X_train.shape[1]
    if cfg.method == "thesis":
        scale = np.ones(p)
        is_dummy = np.isin(X_train.columns, CALENDAR_COLS)
        scale[is_dummy] = cfg.dummy_divisor
        return AffineScaler(np.zeros(p), scale), AffineScaler(np.zeros(1), np.ones(1))
    if cfg.method == "standard":
        mu = X_train.mean().to_numpy(copy=True)
        sd = X_train.std(ddof=0).to_numpy(copy=True)
        sd[sd == 0] = 1.0
        return (
            AffineScaler(mu, sd),
            AffineScaler(np.array([y_train.mean()]), np.array([y_train.std(ddof=0)])),
        )
    raise ValueError(f"Unknown scaling method '{cfg.method}'")
