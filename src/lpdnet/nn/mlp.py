"""A from-scratch multilayer perceptron (numpy only).

Port of ``neuralnet_functions.R`` (``initializeParameters``, ``forwardPropagation``,
``computeCost``, ``backwardPropagation``, ``translate_Parameters``,
``compute_number_parameters``).

Conventions (row-major, unlike the R code which stored samples in columns):

* ``X`` has shape ``(n_samples, n_inputs)``.
* Layer ``i`` maps ``A_{i-1} -> Z_i = A_{i-1} @ W_i + b_i -> A_i = f_i(Z_i)``,
  with ``W_i`` of shape ``(n_in, n_out)`` and ``A_0 = X``.
* The last layer uses ``output_activation`` (``identity`` = linear output).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lpdnet.nn.activations import Activation, get_activation

Array = np.ndarray

INIT_SCHEMES = ("thesis_uniform", "xavier")


@dataclass
class Cache:
    """Intermediate values of a forward pass (needed by backprop and LPD)."""

    X: Array
    Z: list[Array]  # pre-activations, one per layer
    A: list[Array]  # activations, one per layer; A[-1] is the net output

    @property
    def output(self) -> Array:
        return self.A[-1]


class MLP:
    """Feed-forward net with configurable hidden layers and activations.

    Parameters
    ----------
    n_inputs, hidden, n_outputs
        Layer sizes. ``hidden`` corresponds to ``neuron_vec`` in the R code.
    activation
        Hidden-layer activation (``sigmoid``, ``atan`` or ``tanh``).
    output_activation
        ``identity`` reproduces ``linear_output=TRUE`` in R.
    init
        ``thesis_uniform`` replicates ``initializeParameters`` from the thesis
        (``U(0,1) * 0.9 / fan_in`` for hidden layers and ``U(0,1) * 0.9 / n_y`` for the
        output layer, biases zero). ``xavier`` uses Glorot-uniform weights.
    seed
        Seed for the initial weights.
    """

    def __init__(
        self,
        n_inputs: int,
        hidden: Sequence[int],
        n_outputs: int = 1,
        activation: str = "sigmoid",
        output_activation: str = "identity",
        init: str = "xavier",
        seed: int | None = None,
    ) -> None:
        if init not in INIT_SCHEMES:
            raise ValueError(f"init must be one of {INIT_SCHEMES}, got '{init}'")
        self.layer_sizes: list[int] = [int(n_inputs), *map(int, hidden), int(n_outputs)]
        self.hidden_activation: Activation = get_activation(activation)
        self.output_activation: Activation = get_activation(output_activation)
        self.init = init
        rng = np.random.default_rng(seed)
        self.weights: list[Array] = []
        self.biases: list[Array] = []
        n_layers = len(self.layer_sizes) - 1
        for i in range(n_layers):
            fan_in, fan_out = self.layer_sizes[i], self.layer_sizes[i + 1]
            if init == "thesis_uniform":
                # R: runif(...) * 0.9 / n_in for hidden layers, but * 0.9 / n_y for the output
                # layer. The latter is kept on purpose to replicate the thesis.
                scale = 0.9 / (n_outputs if i == n_layers - 1 else fan_in)
                w = rng.uniform(0.0, 1.0, size=(fan_in, fan_out)) * scale
            else:
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                w = rng.uniform(-limit, limit, size=(fan_in, fan_out))
            self.weights.append(w)
            self.biases.append(np.zeros(fan_out))

    # ------------------------------------------------------------------ structure
    @property
    def n_layers(self) -> int:
        return len(self.weights)

    @property
    def n_inputs(self) -> int:
        return self.layer_sizes[0]

    @property
    def n_outputs(self) -> int:
        return self.layer_sizes[-1]

    def activation_of(self, layer: int) -> Activation:
        return self.output_activation if layer == self.n_layers - 1 else self.hidden_activation

    @property
    def n_params(self) -> int:
        """Total number of weights and biases (``compute_number_parameters`` in R)."""
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases, strict=True))

    @property
    def n_weights(self) -> int:
        return sum(w.size for w in self.weights)

    # ------------------------------------------------------------------ forward / loss
    def forward(self, X: Array) -> Cache:
        X = np.asarray(X, dtype=float)
        Z: list[Array] = []
        A: list[Array] = []
        a = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            z = a @ w + b
            a = self.activation_of(i).f(z)
            Z.append(z)
            A.append(a)
        return Cache(X=X, Z=Z, A=A)

    def predict(self, X: Array) -> Array:
        out = self.forward(X).output
        return out[:, 0] if self.n_outputs == 1 else out

    def loss(self, X: Array, y: Array) -> float:
        """Mean squared error (``computeCost`` in R)."""
        out = self.forward(X).output
        return float(np.mean((out - _as_2d(y, out.shape)) ** 2))

    # ------------------------------------------------------------------ backprop
    def backward(self, cache: Cache, y: Array) -> tuple[list[Array], list[Array]]:
        """Gradient of the MSE with respect to all weights and biases.

        Returns ``(dW, db)`` with the same shapes as ``weights`` / ``biases``.
        """
        out = cache.output
        y2 = _as_2d(y, out.shape)
        delta = 2.0 * (out - y2) * self.output_activation.df(cache.Z[-1]) / y2.size
        dW: list[Array] = [np.empty(0)] * self.n_layers
        db: list[Array] = [np.empty(0)] * self.n_layers
        for i in range(self.n_layers - 1, -1, -1):
            a_prev = cache.X if i == 0 else cache.A[i - 1]
            dW[i] = a_prev.T @ delta
            db[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.weights[i].T) * self.activation_of(i - 1).df(cache.Z[i - 1])
        return dW, db

    # ------------------------------------------------------------------ flat parameters
    def get_flat_params(self) -> Array:
        """Parameters as one vector, in the order of R's ``translate_Parameters``.

        For each layer: the weight matrix in R orientation ``(n_out, n_in)`` filled by row,
        followed by the bias vector.
        """
        parts = []
        for w, b in zip(self.weights, self.biases, strict=True):
            parts.append(w.T.ravel())
            parts.append(b.ravel())
        return np.concatenate(parts)

    def set_flat_params(self, theta: Array) -> None:
        theta = np.asarray(theta, dtype=float)
        if theta.size != self.n_params:
            raise ValueError(f"Expected {self.n_params} parameters, got {theta.size}")
        idx = 0
        for i, w in enumerate(self.weights):
            n_in, n_out = w.shape
            self.weights[i] = theta[idx : idx + w.size].reshape(n_out, n_in).T.copy()
            idx += w.size
            self.biases[i] = theta[idx : idx + n_out].copy()
            idx += n_out

    def flat_grad(self, dW: list[Array], db: list[Array]) -> Array:
        parts = []
        for gw, gb in zip(dW, db, strict=True):
            parts.append(gw.T.ravel())
            parts.append(gb.ravel())
        return np.concatenate(parts)

    def copy(self) -> MLP:
        clone = object.__new__(MLP)
        clone.layer_sizes = list(self.layer_sizes)
        clone.hidden_activation = self.hidden_activation
        clone.output_activation = self.output_activation
        clone.init = self.init
        clone.weights = [w.copy() for w in self.weights]
        clone.biases = [b.copy() for b in self.biases]
        return clone

    def __repr__(self) -> str:
        return (
            f"MLP(layers={self.layer_sizes}, activation={self.hidden_activation.name}, "
            f"output={self.output_activation.name}, n_params={self.n_params})"
        )


def _as_2d(y: Array, shape: tuple[int, ...]) -> Array:
    return np.asarray(y, dtype=float).reshape(shape)
