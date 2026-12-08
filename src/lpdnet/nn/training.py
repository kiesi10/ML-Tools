"""Training loop for :class:`~lpdnet.nn.mlp.MLP`.

Port of ``trainModel`` / ``trainModel_L2reg`` / ``updateParameters_L2reg`` with two fixes:

* **Best-parameter bookkeeping.** The R loop computed the cost of the current parameters,
  applied a gradient step and then stored the *updated* parameters as the best ones. The
  stored parameters therefore did not produce the recorded minimum cost. Here the
  parameters that produced the monitored loss are stored.
* **No global state.** Layer sizes etc. are taken from the model, not from globals.

Without validation data the monitored loss is the training *objective* (MSE plus the L2
penalty). Monitoring the unpenalised MSE would select an early, barely regularised epoch:
the penalty is what the optimiser trades the fit against, so the training MSE keeps rising
while the objective falls.

Extensions: mini-batches, Adam, L-BFGS (with the analytic gradient) and early stopping on a
validation set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from lpdnet.nn.mlp import MLP
from lpdnet.nn.optimizers import make_optimizer

Array = np.ndarray


@dataclass
class TrainConfig:
    epochs: int = 100
    optimizer: str = "gd"  # "gd" | "adam" | "lbfgs"
    learning_rate: float = 0.03
    batch_size: int | None = None  # None -> full batch (as in the thesis)
    l2_lambda: float | Sequence[float] = 0.0
    early_stopping_patience: int | None = None  # needs validation data
    shuffle: bool = True


@dataclass
class TrainResult:
    model: MLP  # holds the best parameters
    train_loss: Array  # train MSE per epoch (before that epoch's update), without penalty
    val_loss: Array | None
    best_epoch: int
    best_loss: float


def _l2_lambdas(l2_lambda: float | Sequence[float], n_layers: int) -> list[float]:
    """Per-layer L2 weights (R: scalar or layer-specific vector)."""
    if np.isscalar(l2_lambda):
        return [float(l2_lambda)] * n_layers
    lam = [float(v) for v in l2_lambda]  # type: ignore[union-attr]
    if len(lam) != n_layers:
        return [lam[0]] * n_layers
    return lam


def _penalty(model: MLP, lambdas: list[float]) -> float:
    """``sum_i lambda_i / n_weights * ||W_i||^2`` (R: ``lambda / num_par``, biases excluded)."""
    n_w = model.n_weights
    return sum(
        lam / n_w * float(np.sum(W**2))
        for lam, W in zip(lambdas, model.weights, strict=True)
        if lam
    )


def _regularised_grads(model: MLP, X: Array, y: Array, lambdas: list[float]):
    """Gradients of MSE + sum_i lambda_i / n_weights * ||W_i||^2 (biases unpenalised)."""
    cache = model.forward(X)
    dW, db = model.backward(cache, y)
    n_w = model.n_weights
    for i, lam in enumerate(lambdas):
        if lam:
            dW[i] = dW[i] + 2.0 * lam / n_w * model.weights[i]
    return dW, db


def fit(
    model: MLP,
    X: Array,
    y: Array,
    config: TrainConfig,
    X_val: Array | None = None,
    y_val: Array | None = None,
    seed: int | None = None,
) -> TrainResult:
    """Train ``model`` in place and return it with its best parameters restored.

    The monitored loss is the validation MSE if validation data is given, otherwise the
    training objective, MSE + L2 penalty (with ``l2_lambda=0`` this is the training MSE, as
    in the thesis). The returned model holds the parameters that achieved the lowest
    monitored loss.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(len(X), -1)
    has_val = X_val is not None and y_val is not None
    if has_val:
        X_val = np.asarray(X_val, dtype=float)
        y_val = np.asarray(y_val, dtype=float).reshape(len(X_val), -1)
    lambdas = _l2_lambdas(config.l2_lambda, model.n_layers)

    if config.optimizer == "lbfgs":
        return _fit_lbfgs(model, X, y, config, lambdas, X_val, y_val)

    rng = np.random.default_rng(seed)
    opt = make_optimizer(config.optimizer, config.learning_rate)
    n = len(X)
    batch = n if not config.batch_size else min(config.batch_size, n)

    train_hist: list[float] = []
    val_hist: list[float] = []
    best_loss, best_epoch, best_model = np.inf, -1, model.copy()
    since_best = 0

    for epoch in range(config.epochs + 1):
        # 1) Evaluate the *current* parameters (the last pass only evaluates).
        tr = model.loss(X, y)
        train_hist.append(tr)
        monitored = tr + _penalty(model, lambdas)
        if has_val:
            monitored = model.loss(X_val, y_val)
            val_hist.append(monitored)
        if np.isfinite(monitored) and monitored < best_loss:
            best_loss, best_epoch, best_model = monitored, epoch, model.copy()
            since_best = 0
        else:
            since_best += 1
        if epoch == config.epochs:
            break
        if (
            has_val
            and config.early_stopping_patience
            and (since_best > config.early_stopping_patience)
        ):
            break
        # 2) Update.
        order = rng.permutation(n) if (config.shuffle and batch < n) else np.arange(n)
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            dW, db = _regularised_grads(model, X[idx], y[idx], lambdas)
            params = [p for pair in zip(model.weights, model.biases, strict=True) for p in pair]
            grads = [g for pair in zip(dW, db, strict=True) for g in pair]
            opt.step(params, grads)

    return TrainResult(
        model=best_model,
        train_loss=np.array(train_hist),
        val_loss=np.array(val_hist) if has_val else None,
        best_epoch=best_epoch,
        best_loss=float(best_loss),
    )


def _fit_lbfgs(model, X, y, config, lambdas, X_val, y_val) -> TrainResult:
    """Quasi-Newton fit on the flat parameter vector (R used ``nlminb`` with numeric grads)."""
    train_hist: list[float] = []

    def fun(theta: Array) -> tuple[float, Array]:
        model.set_flat_params(theta)
        mse = model.loss(X, y)
        dW, db = _regularised_grads(model, X, y, lambdas)
        return mse + _penalty(model, lambdas), model.flat_grad(dW, db)

    res = minimize(
        fun,
        model.get_flat_params(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": config.epochs},
        callback=lambda th: train_hist.append(model.loss(X, y)),
    )
    model.set_flat_params(res.x)
    val = None
    best = model.loss(X, y) + _penalty(model, lambdas)
    if X_val is not None:
        best = model.loss(X_val, y_val)
        val = np.array([best])
    return TrainResult(
        model=model,
        train_loss=np.array(train_hist),
        val_loss=val,
        best_epoch=len(train_hist),
        best_loss=float(best),
    )
