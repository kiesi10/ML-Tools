"""First-order optimizers that update lists of parameter arrays in place."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Array = np.ndarray


class GradientDescent:
    """Plain (full- or mini-batch) gradient descent, as in ``updateParameters`` in R."""

    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def step(self, params: Sequence[Array], grads: Sequence[Array]) -> None:
        for p, g in zip(params, grads, strict=True):
            p -= self.learning_rate * g


class Adam:
    """Adam (Kingma & Ba, 2015) with bias correction."""

    def __init__(
        self,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._m: list[Array] | None = None
        self._v: list[Array] | None = None
        self._t = 0

    def step(self, params: Sequence[Array], grads: Sequence[Array]) -> None:
        if self._m is None or self._v is None:
            self._m = [np.zeros_like(p) for p in params]
            self._v = [np.zeros_like(p) for p in params]
        self._t += 1
        b1, b2 = self.beta1, self.beta2
        lr_t = self.learning_rate * np.sqrt(1 - b2**self._t) / (1 - b1**self._t)
        for p, g, m, v in zip(params, grads, self._m, self._v, strict=True):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= lr_t * m / (np.sqrt(v) + self.eps)


def make_optimizer(name: str, learning_rate: float) -> GradientDescent | Adam:
    if name == "gd":
        return GradientDescent(learning_rate)
    if name == "adam":
        return Adam(learning_rate)
    raise ValueError(f"Unknown optimizer '{name}' (use 'gd', 'adam' or 'lbfgs')")
