"""Activation functions with first and second derivatives.

Each activation exposes ``f``, ``df`` and ``d2f`` as functions of the pre-activation ``z``.
Second derivatives are needed for the Hessian of the net output with respect to its inputs
(the "QPD" extension of LPD).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class Activation:
    name: str
    f: Callable[[Array], Array]
    df: Callable[[Array], Array]
    d2f: Callable[[Array], Array]

    def __reduce__(self):
        # Pickle by name so saved models do not depend on function identities.
        return (get_activation, (self.name,))


def _sigmoid(z: Array) -> Array:
    # Numerically stable logistic function.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _sigmoid_d1(z: Array) -> Array:
    s = _sigmoid(z)
    return s * (1.0 - s)


def _sigmoid_d2(z: Array) -> Array:
    s = _sigmoid(z)
    return s * (1.0 - s) * (1.0 - 2.0 * s)


def _atan_d1(z: Array) -> Array:
    return 1.0 / (1.0 + z**2)


def _atan_d2(z: Array) -> Array:
    return -2.0 * z / (1.0 + z**2) ** 2


def _tanh_d1(z: Array) -> Array:
    return 1.0 - np.tanh(z) ** 2


def _tanh_d2(z: Array) -> Array:
    t = np.tanh(z)
    return -2.0 * t * (1.0 - t**2)


SIGMOID = Activation("sigmoid", _sigmoid, _sigmoid_d1, _sigmoid_d2)
ATAN = Activation("atan", np.arctan, _atan_d1, _atan_d2)
TANH = Activation("tanh", np.tanh, _tanh_d1, _tanh_d2)


def _identity(z: Array) -> Array:
    return z


IDENTITY = Activation("identity", _identity, np.ones_like, np.zeros_like)

ACTIVATIONS: dict[str, Activation] = {a.name: a for a in (SIGMOID, ATAN, TANH, IDENTITY)}


def get_activation(name: str) -> Activation:
    try:
        return ACTIVATIONS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown activation '{name}'. Choose from {sorted(ACTIVATIONS)}."
        ) from exc
