"""Train several randomly initialised nets (the ``anzsim`` loops of the thesis)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from lpdnet.nn.mlp import MLP
from lpdnet.nn.training import TrainConfig, TrainResult, fit

Array = np.ndarray


@dataclass(frozen=True)
class NetSpec:
    hidden: Sequence[int]
    activation: str = "sigmoid"
    output_activation: str = "identity"
    init: str = "xavier"

    def build(self, n_inputs: int, seed: int) -> MLP:
        return MLP(
            n_inputs,
            self.hidden,
            1,
            activation=self.activation,
            output_activation=self.output_activation,
            init=self.init,
            seed=seed,
        )


def train_one(
    spec: NetSpec,
    train_cfg: TrainConfig,
    seed: int,
    X: Array,
    y: Array,
    X_val: Array | None = None,
    y_val: Array | None = None,
) -> TrainResult:
    model = spec.build(X.shape[1], seed)
    return fit(model, X, y, train_cfg, X_val=X_val, y_val=y_val, seed=seed)


def train_ensemble(
    spec: NetSpec,
    train_cfg: TrainConfig,
    seeds: Iterable[int],
    X: Array,
    y: Array,
    X_val: Array | None = None,
    y_val: Array | None = None,
    verbose: bool = True,
) -> list[TrainResult]:
    results = []
    seeds = list(seeds)
    for k, seed in enumerate(seeds, start=1):
        res = train_one(spec, train_cfg, seed, X, y, X_val, y_val)
        if verbose:
            print(
                f"  net {k:>2}/{len(seeds)} (seed {seed}): best epoch {res.best_epoch}, "
                f"monitored loss {res.best_loss:.6g}"
            )
        results.append(res)
    return results
