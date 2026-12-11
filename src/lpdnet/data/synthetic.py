"""Synthetic data with known ground-truth derivatives (port of ``data_generating_functions.R``).

These DGPs validate LPD: on data where the true partial derivatives are known, a trained
net's LPD should recover them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass
class SyntheticData:
    X: Array
    y: Array
    true_lpd: Array | None = None  # d E[y|x] / dx at each sample, if known
    extra: dict | None = None


def generate_linear(
    w: Array, sigma: float, common_factor_weights: Array, n: int, seed: int | None = None
) -> SyntheticData:
    """``generate_data_func``: correlated regressors (common factor) and a linear target.

    ``x_i = c_i * F + e_i``, ``y = sum_i w_i x_i + sigma * eps``. The true LPD is ``w``
    everywhere. Unlike the R version the data are returned unscaled; scaling is the job of
    the caller, so that derivatives can be compared in raw units.
    """
    rng = np.random.default_rng(seed)
    w = np.asarray(w, dtype=float)
    c = np.asarray(common_factor_weights, dtype=float)
    F = rng.normal(size=n)
    X = c[None, :] * F[:, None] + rng.normal(size=(n, w.size))
    y = X @ w + sigma * rng.normal(size=n)
    return SyntheticData(X, y, true_lpd=np.tile(w, (n, 1)))


def generate_time_varying_ar1(
    n: int, lags: int, freq: float, seed: int | None = None
) -> SyntheticData:
    """``generate_data_non_linear_ar1_func``: AR(1) with coefficient ``a_t = cos(t*freq*pi/n)``.

    The coefficient varies with *time*, not with the inputs, so a net that only sees lagged
    values cannot represent it; its LPD is a function of ``x`` alone. Kept as a caveat:
    LPD explains the fitted net, it does not reveal dependence the net cannot express.
    """
    rng = np.random.default_rng(seed)
    total = n + lags + 1
    eps = rng.normal(size=total)
    a = np.cos(np.arange(1, total + 1) * freq * np.pi / n)
    y = np.zeros(total)
    for t in range(1, total):
        y[t] = a[t] * y[t - 1] + eps[t]
    X = np.column_stack([y[i : i + n] for i in range(lags)][::-1])  # column 0 = lag 1
    target = y[lags : lags + n]
    true = np.zeros((n, lags))
    true[:, 0] = a[lags : lags + n]
    return SyntheticData(X, target, true_lpd=true, extra={"ar_coefficient": a[lags : lags + n]})


def generate_nonlinear(n: int, noise: float = 0.1, seed: int | None = None) -> SyntheticData:
    """``y = sin(2 x1) + 0.5 x2^2 + 0.3 x1 x3 + noise`` with an analytic gradient."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.5, 1.5, size=(n, 3))
    x1, x2, x3 = X.T
    y = np.sin(2 * x1) + 0.5 * x2**2 + 0.3 * x1 * x3 + noise * rng.normal(size=n)
    grad = np.column_stack([2 * np.cos(2 * x1) + 0.3 * x3, x2, 0.3 * x1])
    return SyntheticData(X, y, true_lpd=grad)
