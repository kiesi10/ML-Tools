"""Glue shared by the scripts: dataset loading, scaled nets, result bookkeeping."""

from __future__ import annotations

import argparse
import copy
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lpdnet.config import Config, load_config
from lpdnet.data.download import download_prices
from lpdnet.data.features import build_features
from lpdnet.data.splits import AffineScaler, Dataset, fit_scalers, split_by_date
from lpdnet.explain.lpd import lpd, lpd_to_raw_units
from lpdnet.nn.ensemble import NetSpec, train_one
from lpdnet.nn.mlp import MLP
from lpdnet.nn.training import TrainConfig, TrainResult
from lpdnet.strategy.metrics import performance

Array = np.ndarray


# ---------------------------------------------------------------------------- CLI / data
def parse_config(description: str) -> Config:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", default="configs/improved.yaml", help="YAML config (see configs/)"
    )
    return load_config(parser.parse_args().config)


def load_dataset(cfg: Config) -> tuple[Dataset, pd.DataFrame]:
    """Cached prices -> features -> chronological split."""
    prices = download_prices(cfg.data, cfg.cache_dir)
    frame, _ = build_features(prices, cfg.features, cfg.data.train_end)
    return split_by_date(frame, cfg.data.train_end, cfg.data.val_end), frame


# ---------------------------------------------------------------------------- nets
@dataclass
class ScaledNet:
    """An MLP together with the input/target scalers it was trained with.

    ``predict`` and ``lpd_raw`` work on raw (unscaled) features and return raw-unit
    forecasts / derivatives, so results are comparable across scaling choices.
    """

    model: MLP
    x_scaler: AffineScaler
    y_scaler: AffineScaler
    seed: int
    train: TrainResult | None = None

    def predict(self, X) -> Array:
        z = self.model.predict(self.x_scaler.transform(X))
        return self.y_scaler.inverse(z[:, None])[:, 0]

    def lpd_raw(self, X) -> Array:
        """d forecast / d raw feature, shape (n, p)."""
        J = lpd(self.model, self.x_scaler.transform(X))
        return lpd_to_raw_units(J, self.x_scaler.scale, float(self.y_scaler.scale[0]))

    def lpd_intercept_raw(self, X, J_raw: Array | None = None) -> Array:
        X = np.asarray(X, dtype=float)
        J_raw = self.lpd_raw(X) if J_raw is None else J_raw
        return self.predict(X) - np.sum(J_raw * X, axis=1)


def frozen_linearisation(nets: list[ScaledNet], X: pd.DataFrame) -> list[tuple[float, Array]]:
    """Per net: its average linear model over ``X``, (mean LPD intercept, mean LPD).

    Fitted on the training period, this is a fixed linear model read off the LPD. Comparing
    it with the net out of sample shows how much of the net is (time-invariant) linear.
    """
    out = []
    for net in nets:
        J = net.lpd_raw(X)
        out.append((float(net.lpd_intercept_raw(X, J).mean()), J.mean(axis=0)))
    return out


def linear_forecasts(frozen: list[tuple[float, Array]], X: pd.DataFrame) -> Array:
    """Forecasts of the frozen linear models, shape (nets, T)."""
    Xa = np.asarray(X, dtype=float)
    return np.array([b0 + Xa @ b for b0, b in frozen])


def net_spec(cfg: Config) -> NetSpec:
    return NetSpec(
        hidden=tuple(cfg.nn.hidden),
        activation=cfg.nn.activation,
        output_activation=cfg.nn.output_activation,
        init=cfg.nn.init,
    )


def train_config(cfg: Config) -> TrainConfig:
    t = cfg.nn.train
    return TrainConfig(
        epochs=t.epochs,
        optimizer=t.optimizer,
        learning_rate=t.learning_rate,
        batch_size=t.batch_size,
        l2_lambda=t.l2_lambda,
        early_stopping_patience=t.early_stopping_patience,
    )


def train_nets(cfg: Config, ds: Dataset, seeds: list[int], verbose: bool = True) -> list[ScaledNet]:
    """Train one net per seed on the training period (validation used only if configured)."""
    xs, ys = fit_scalers(cfg.scaling, ds.train.X, ds.train.y)
    X = xs.transform(ds.train.X)
    y = ys.transform(ds.train.y.to_numpy()[:, None])[:, 0]
    Xv = yv = None
    if cfg.nn.train.use_validation:
        Xv = xs.transform(ds.val.X)
        yv = ys.transform(ds.val.y.to_numpy()[:, None])[:, 0]
    spec, tcfg = net_spec(cfg), train_config(cfg)
    nets = []
    for k, seed in enumerate(seeds, start=1):
        res = train_one(spec, tcfg, seed, X, y, Xv, yv)
        if verbose:
            print(
                f"  net {k:>2}/{len(seeds)} seed={seed:<3} best epoch={res.best_epoch:<4} "
                f"monitored loss={res.best_loss:.5g}"
            )
        nets.append(ScaledNet(res.model, xs, ys, seed, res))
    return nets


def l2_study(cfg: Config, ds: Dataset, verbose: bool = True) -> pd.DataFrame | None:
    """Validation-period study of the L2 penalty (reported, not used for selection).

    For every ``lambda`` in ``nn.train.l2_study_grid`` a small ensemble is trained (seeds
    1000+, disjoint from the evaluation seeds) and its averaged forecast is scored on the
    validation period: MSE against the zero forecast, forecast sd, correlation with the
    realised return, direction accuracy / AUC and the Sharpe ratios of the two sign rules.
    The test period is not touched. ``cfg`` is not modified.
    """
    grid = cfg.nn.train.l2_study_grid
    if not grid:
        return None
    from lpdnet.strategy.backtest import ensemble_position, strategy_returns
    from lpdnet.strategy.metrics import classification_metrics, sharpe_ratio
    from lpdnet.strategy.signals import long_out, long_short

    study_cfg = copy.deepcopy(cfg)
    seeds = list(range(1000, 1000 + cfg.nn.train.l2_study_seeds))
    yv = ds.val.y.to_numpy()
    rows = []
    for lam in grid:
        study_cfg.nn.train.l2_lambda = lam
        nets = train_nets(study_cfg, ds, seeds, verbose=False)
        P = np.array([n.predict(ds.val.X) for n in nets])
        ens = P.mean(axis=0)
        cm = classification_metrics(yv, ens)
        rows.append(
            {
                "lambda": lam,
                "val_mse": float(np.mean((ens - yv) ** 2)),
                "val_mse_vs_zero_forecast": float(np.mean((ens - yv) ** 2) / np.mean(yv**2)),
                "forecast_sd_bp": float(ens.std() * 1e4),
                "share_long": float(np.mean(ens > 0)),
                "corr_with_return": float(np.corrcoef(ens, yv)[0, 1]),
                "accuracy": cm["accuracy"],
                "auc": cm["auc"],
                "sharpe_long_short": sharpe_ratio(
                    strategy_returns(ensemble_position([long_short(p) for p in P]), yv)
                ),
                "sharpe_long_out": sharpe_ratio(
                    strategy_returns(ensemble_position([long_out(p) for p in P]), yv)
                ),
            }
        )
        if verbose:
            r = rows[-1]
            print(
                f"  lambda={lam:<6g} val MSE / zero-forecast MSE="
                f"{r['val_mse_vs_zero_forecast']:.4f}"
                f"  forecast sd={r['forecast_sd_bp']:.3g} bp  corr={r['corr_with_return']:+.3f}"
            )
    table = pd.DataFrame(rows).set_index("lambda")
    table.attrs["buy_and_hold_val_sharpe"] = sharpe_ratio(yv)
    table.to_csv(cfg.out("tables") / "nn_l2_study.csv")
    return table


def save_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def load_pickle(path: Path):
    """Load a pickle written by this project's own scripts (never load untrusted pickles)."""
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------- results
def result_row(model: str, variant: str, rule: str, costs: bool, daily: Array) -> dict:
    """One row of the long-format results table consumed by ``07_summarize.py``."""
    return {"model": model, "variant": variant, "rule": rule, "costs": costs, **performance(daily)}


def write_results(cfg: Config, name: str, rows: list[dict]) -> Path:
    path = cfg.out("tables") / f"results_{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
