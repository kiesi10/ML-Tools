"""Hyperparameter grids for the benchmark models (port of the RF / XGBoost / SVM sections).

Every fitted model exposes ``score(X)``: a return forecast (RF, SVR; trade on ``score >= 0``)
or an up-probability (XGBoost; trade on ``score >= 0.5``).

Mapping from R:

* ``ranger(splitrule="variance")`` -> ``RandomForestRegressor``; ``"extratrees"`` ->
  ``ExtraTreesRegressor(bootstrap=True)``; ``"maxstat"`` has no sklearn counterpart and is
  dropped. ``mtry`` -> ``max_features``; ``min.node.size`` -> ``min_samples_leaf`` (approx.).
  ``Date`` is *not* a feature (the R forest could split on the calendar date).
* ``e1071::svm(scale=TRUE)`` standardises inputs *and* the target -> ``StandardScaler`` on X
  plus ``TransformedTargetRegressor`` on y, so ``gamma`` and ``epsilon`` keep their meaning.
* ``xgb.train`` with early stopping on the validation set; predictions use the best iteration.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from lpdnet.config import RFConfig, SVRConfig, XGBConfig

Array = np.ndarray


@dataclass
class FittedModel:
    family: str
    index: int
    params: dict[str, Any]
    model: Any
    score: Callable[[pd.DataFrame], Array] = field(repr=False)
    threshold: float = 0.0

    @property
    def name(self) -> str:
        return f"{self.family} #{self.index}"


def fit_rf_grid(cfg: RFConfig, X: pd.DataFrame, y: pd.Series, verbose=True) -> list[FittedModel]:
    out = []
    grid = itertools.product(cfg.mtry, cfg.min_node_size, cfg.splitrule)
    for k, (mtry, node, rule) in enumerate(grid, start=1):
        est_cls = {"variance": RandomForestRegressor, "extratrees": ExtraTreesRegressor}[rule]
        model = est_cls(
            n_estimators=cfg.n_trees,
            max_features=mtry,
            min_samples_leaf=node,
            bootstrap=True,
            n_jobs=-1,
            random_state=cfg.seed,
        ).fit(X.to_numpy(), y.to_numpy())
        params = {"mtry": mtry, "min_node_size": node, "splitrule": rule}
        out.append(FittedModel("RF", k, params, model, _np_predict(model)))
        if verbose:
            print(f"  RF #{k}: {params}")
    return out


def fit_svr_grid(cfg: SVRConfig, X: pd.DataFrame, y: pd.Series, verbose=True) -> list[FittedModel]:
    out = []
    grid = itertools.product(cfg.cost, cfg.gamma, cfg.epsilon)
    for k, (c, g, eps) in enumerate(grid, start=1):
        model = make_svr(c, g, eps).fit(X.to_numpy(), y.to_numpy())
        params = {"cost": c, "gamma": g, "epsilon": eps}
        out.append(FittedModel("SVM", k, params, model, _np_predict(model)))
        if verbose:
            n_sv = model.regressor_.named_steps["svr"].support_.size
            print(f"  SVM #{k}: {params}  support vectors: {n_sv}")
    return out


def make_svr(cost: float, gamma: float, epsilon: float) -> TransformedTargetRegressor:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=cost, gamma=gamma, epsilon=epsilon)),
        ]
    )
    return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())


def fit_xgb_grid(
    cfg: XGBConfig,
    X: pd.DataFrame,
    y: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    verbose=True,
) -> list[FittedModel]:
    dtrain = xgb.DMatrix(X.to_numpy(), label=(y >= 0).astype(int), feature_names=list(X.columns))
    dval = xgb.DMatrix(
        X_val.to_numpy(), label=(y_val >= 0).astype(int), feature_names=list(X.columns)
    )
    out = []
    keys = [
        "max_depth",
        "eta",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "gamma",
        "reg_lambda",
        "reg_alpha",
    ]
    values = [getattr(cfg, k) for k in keys]
    for k, combo in enumerate(itertools.product(*values), start=1):
        params = dict(zip(keys, combo, strict=True))
        booster = xgb.train(
            {
                **{
                    ("lambda" if p == "reg_lambda" else "alpha" if p == "reg_alpha" else p): v
                    for p, v in params.items()
                },
                "objective": "binary:logistic",
                "eval_metric": ["auc", "logloss"],  # early stopping uses the last one
                "scale_pos_weight": cfg.scale_pos_weight,
                "base_score": cfg.base_score,
                "seed": cfg.seed,
                "nthread": -1,
            },
            dtrain,
            num_boost_round=cfg.n_rounds,
            evals=[(dval, "val")],
            early_stopping_rounds=cfg.early_stopping_rounds,
            verbose_eval=False,
        )
        best_it = booster.best_iteration
        out.append(
            FittedModel(
                "XGB",
                k,
                {**params, "best_iteration": best_it},
                booster,
                _xgb_predict(booster, best_it, list(X.columns)),
                threshold=0.5,
            )
        )
        if verbose:
            print(f"  XGB #{k}: {params} best iteration {best_it}")
    return out


def _np_predict(model) -> Callable[[pd.DataFrame], Array]:
    def score(X: pd.DataFrame) -> Array:
        return np.asarray(model.predict(np.asarray(X, dtype=float)), dtype=float).ravel()

    return score


def _xgb_predict(booster, best_it: int, names: list[str]) -> Callable[[pd.DataFrame], Array]:
    def score(X: pd.DataFrame) -> Array:
        d = xgb.DMatrix(np.asarray(X, dtype=float), feature_names=names)
        return booster.predict(d, iteration_range=(0, best_it + 1))

    return score
