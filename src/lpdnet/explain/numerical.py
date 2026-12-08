"""Model-agnostic finite-difference derivatives (validation of analytic LPD, and LPD for any
black-box ``predict``).

For piecewise-constant models (random forests, boosted trees) the derivative is zero almost
everywhere; a larger ``step`` then yields a smoothed sensitivity rather than a true
derivative. That is why SHAP, not LPD, is used for the tree models.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Array = np.ndarray


def numerical_lpd(predict: Callable[[Array], Array], X: Array, step: float = 1e-5) -> Array:
    """Central-difference Jacobian of a scalar ``predict`` w.r.t. each input column."""
    X = np.asarray(X, dtype=float)
    J = np.empty_like(X)
    for j in range(X.shape[1]):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, j] += step
        Xm[:, j] -= step
        J[:, j] = (np.ravel(predict(Xp)) - np.ravel(predict(Xm))) / (2 * step)
    return J


def numerical_hessian_diag(
    predict: Callable[[Array], Array], X: Array, step: float = 1e-4
) -> Array:
    X = np.asarray(X, dtype=float)
    f0 = np.ravel(predict(X))
    H = np.empty_like(X)
    for j in range(X.shape[1]):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, j] += step
        Xm[:, j] -= step
        H[:, j] = (np.ravel(predict(Xp)) - 2 * f0 + np.ravel(predict(Xm))) / step**2
    return H


def numerical_hessian(predict: Callable[[Array], Array], X: Array, step: float = 1e-4) -> Array:
    """Full Hessian per row via central differences of the numerical gradient."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    H = np.empty((n, p, p))
    for k in range(p):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, k] += step
        Xm[:, k] -= step
        H[:, :, k] = (numerical_lpd(predict, Xp, step) - numerical_lpd(predict, Xm, step)) / (
            2 * step
        )
    return H
