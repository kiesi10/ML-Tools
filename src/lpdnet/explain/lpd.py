r"""Linear Parameter Data (LPD) and its second-order extension for :class:`~lpdnet.nn.MLP`.

For a net :math:`\hat y = f(x)` and an input time series :math:`x_t`, the LPD are the
time-indexed partial derivatives

.. math::  \mathrm{LPD}_{t,j} = \frac{\partial f}{\partial x_j}(x_t),

plus an intercept :math:`\mathrm{LPD}_{t,0} = f(x_t) - \sum_j \mathrm{LPD}_{t,j}\, x_{t,j}`,
so that :math:`f(x_t) = \mathrm{LPD}_{t,0} + \sum_j \mathrm{LPD}_{t,j}\, x_{t,j}` holds
exactly at every :math:`t`: the net is replicated by a linear model with time-varying
coefficients (Wildi & Hadji Misheva, 2022).

Port of ``LPD``, ``LPD_forward``, ``LPD_cost``, ``Hessian_kj`` and ``Hessian_diag``
from ``neuralnet_functions.R``. All functions are vectorised over time.
The Hessian uses forward-mode second-order propagation instead of the R code's mixed
forward/backward recursion; both are checked against finite differences in the tests.
"""

from __future__ import annotations

import numpy as np

from lpdnet.nn.mlp import MLP, Cache

Array = np.ndarray


def _check_single_output(model: MLP) -> None:
    if model.n_outputs != 1:
        raise ValueError("LPD is implemented for single-output nets")


def lpd(model: MLP, X: Array, cache: Cache | None = None) -> Array:
    """Jacobian of the output w.r.t. the inputs, one row per time point (reverse mode).

    Returns an array of shape ``(n_samples, n_inputs)``: ``LPD_t`` in the R code.
    """
    _check_single_output(model)
    cache = cache if cache is not None else model.forward(X)
    delta = model.output_activation.df(cache.Z[-1])  # (n, 1)
    for i in range(model.n_layers - 1, 0, -1):
        delta = (delta @ model.weights[i].T) * model.activation_of(i - 1).df(cache.Z[i - 1])
    return delta @ model.weights[0].T


def lpd_forward(model: MLP, X: Array, cache: Cache | None = None) -> Array:
    """Same Jacobian as :func:`lpd`, propagated from input to output (forward mode).

    Keeps ``dA_i/dx`` of shape ``(n, n_inputs, n_units_i)`` per layer, as ``LPD_forward``
    in R. Slower than :func:`lpd`; used as an independent cross-check.
    """
    _check_single_output(model)
    cache = cache if cache is not None else model.forward(X)
    D = model.weights[0][None, :, :] * model.activation_of(0).df(cache.Z[0])[:, None, :]
    for i in range(1, model.n_layers):
        D = (D @ model.weights[i]) * model.activation_of(i).df(cache.Z[i])[:, None, :]
    return D[:, :, 0]


def lpd_intercept(model: MLP, X: Array, J: Array | None = None) -> Array:
    """Time-varying intercept so that ``f(x_t) = LPD0_t + LPD_t . x_t`` holds exactly."""
    X = np.asarray(X, dtype=float)
    J = lpd(model, X) if J is None else J
    return model.predict(X) - np.sum(J * X, axis=1)


def lpd_cost(model: MLP, X: Array, y: Array) -> Array:
    """Gradient of the squared error ``(f(x_t) - y_t)^2`` w.r.t. the inputs, per time point.

    ``LPD_cost`` in R (which additionally averaged over time).
    """
    cache = model.forward(X)
    J = lpd(model, X, cache)
    resid = cache.output[:, 0] - np.asarray(y, dtype=float).ravel()
    return 2.0 * resid[:, None] * J


def hessian_diag(model: MLP, X: Array, cache: Cache | None = None) -> Array:
    r"""Own second derivatives :math:`\partial^2 f / \partial x_k^2`, shape ``(n, n_inputs)``.

    Forward-mode: with :math:`Z'_k = \partial Z/\partial x_k` and
    :math:`Z''_k = \partial^2 Z/\partial x_k^2`,
    :math:`A''_k = f''(Z)\,(Z'_k)^2 + f'(Z)\,Z''_k` and both propagate linearly through
    the next weight matrix.
    """
    _check_single_output(model)
    cache = cache if cache is not None else model.forward(X)
    # Layer 1: Z = X W + b, so dZ/dx_k = W[k, :] and d2Z/dx_k^2 = 0.
    Zp = model.weights[0][None, :, :]
    Zpp = np.zeros_like(Zp)
    for i in range(model.n_layers):
        act = model.activation_of(i)
        d1 = act.df(cache.Z[i])[:, None, :]
        d2 = act.d2f(cache.Z[i])[:, None, :]
        Ap = d1 * Zp
        App = d2 * Zp**2 + d1 * Zpp
        if i + 1 < model.n_layers:
            Zp, Zpp = Ap @ model.weights[i + 1], App @ model.weights[i + 1]
    return App[:, :, 0]


def hessian(model: MLP, X: Array, chunk_size: int = 128) -> Array:
    r"""Full input Hessian per time point, shape ``(n, n_inputs, n_inputs)`` (the "QPD").

    :math:`A''_{jk} = f''(Z)\,Z'_j Z'_k + f'(Z)\,Z''_{jk}`. Memory grows like
    ``chunk_size * n_inputs^2 * width``, so samples are processed in chunks.
    """
    _check_single_output(model)
    X = np.asarray(X, dtype=float)
    out = np.empty((X.shape[0], model.n_inputs, model.n_inputs))
    for start in range(0, X.shape[0], chunk_size):
        out[start : start + chunk_size] = _hessian_block(model, X[start : start + chunk_size])
    return out


def _hessian_block(model: MLP, X: Array) -> Array:
    cache = model.forward(X)
    p = X.shape[1]
    W0 = model.weights[0]
    Zp = W0[None, :, :]  # (1, p, h): dZ/dx_k, identical for all samples
    Zpp = np.zeros((1, p, p, W0.shape[1]))
    for i in range(model.n_layers):
        act = model.activation_of(i)
        d1 = act.df(cache.Z[i])
        d2 = act.d2f(cache.Z[i])
        Ap = d1[:, None, :] * Zp
        App = (
            d2[:, None, None, :] * Zp[:, :, None, :] * Zp[:, None, :, :]
            + d1[:, None, None, :] * Zpp
        )
        if i + 1 < model.n_layers:
            Zp, Zpp = Ap @ model.weights[i + 1], App @ model.weights[i + 1]
    return App[..., 0]


def lpd_to_raw_units(J_scaled: Array, x_scale: Array, y_scale: float) -> Array:
    r"""Convert LPD computed on standardised data back to raw units.

    If :math:`\tilde x_j = (x_j - \mu_j)/\sigma_j` and :math:`\hat y = \mu_y + \sigma_y
    \tilde f(\tilde x)`, then :math:`\partial \hat y/\partial x_j = \sigma_y/\sigma_j\cdot
    \partial \tilde f/\partial \tilde x_j`.
    """
    return J_scaled * (y_scale / np.asarray(x_scale, dtype=float))[None, :]
