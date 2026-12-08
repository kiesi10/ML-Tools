"""Typed experiment configuration loaded from YAML (see ``configs/``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    symbol: str = "^GSPC"
    start: str = "2000-01-01"
    end: str = "2025-04-30"  # exclusive (Yahoo semantics) -> last day 2025-04-29
    train_end: str = "2015-12-31"
    val_end: str = "2019-12-31"
    cache_dir: str = "data/raw"


@dataclass
class GarchConfig:
    p: int = 2  # ARCH order (alpha_1..alpha_p)
    q: int = 2  # GARCH order (beta_1..beta_q)
    ar_lags: int = 1  # AR mean; fGarch's ARMA(1,1) has no MA counterpart in `arch`


@dataclass
class FeatureConfig:
    n_lags: int = 10
    rolling_step: int = 5  # rolling means over lags 1..w for every multiple w of this step
    garch: GarchConfig = field(default_factory=GarchConfig)


@dataclass
class ScalingConfig:
    # "thesis": raw inputs, calendar dummies divided by `dummy_divisor`, raw target
    # "standard": z-score inputs and target with training-set statistics
    method: str = "standard"
    dummy_divisor: float = 1000.0


@dataclass
class NNTrainConfig:
    epochs: int = 100
    optimizer: str = "gd"
    learning_rate: float = 0.03
    batch_size: int | None = None
    l2_lambda: float = 0.0
    # Optional validation study (scripts/04): for every lambda in this grid a small
    # ensemble (`l2_study_seeds` nets) is trained and scored on the validation period. The
    # study is reported only; the nets that are traded use `l2_lambda`.
    l2_study_grid: list[float] | None = None
    l2_study_seeds: int = 5
    early_stopping_patience: int | None = None
    use_validation: bool = False  # monitor validation MSE (early stopping / best params)


@dataclass
class SeedRange:
    start: int
    n: int

    @property
    def seeds(self) -> list[int]:
        return list(range(self.start, self.start + self.n))


@dataclass
class NNConfig:
    hidden: list[int] = field(default_factory=lambda: [50, 30])
    activation: str = "sigmoid"
    output_activation: str = "identity"
    init: str = "xavier"
    train: NNTrainConfig = field(default_factory=NNTrainConfig)
    ensemble: SeedRange = field(default_factory=lambda: SeedRange(3, 20))
    lpd_seed: int = 10
    variance: SeedRange = field(default_factory=lambda: SeedRange(10, 16))


@dataclass
class LPDRiskConfig:
    quantile: float = 0.8  # exit-once-a-week heuristic: 1 - 1/5
    window: int = 20


@dataclass
class StrategyConfig:
    fee: float = 0.001
    lpd_risk: LPDRiskConfig = field(default_factory=LPDRiskConfig)


@dataclass
class RFConfig:
    mtry: list[int] = field(default_factory=lambda: [3, 5, 7])
    min_node_size: list[int] = field(default_factory=lambda: [3, 5, 10])
    splitrule: list[str] = field(default_factory=lambda: ["variance", "extratrees"])
    n_trees: int = 1000
    seed: int = 10


@dataclass
class XGBConfig:
    max_depth: list[int] = field(default_factory=lambda: [3])
    eta: list[float] = field(default_factory=lambda: [0.0001, 0.0005])
    subsample: list[float] = field(default_factory=lambda: [1.0])
    colsample_bytree: list[float] = field(default_factory=lambda: [0.5])
    min_child_weight: list[float] = field(default_factory=lambda: [0.1, 0.5, 1, 5, 10, 15])
    gamma: list[float] = field(default_factory=lambda: [4.0])
    reg_lambda: list[float] = field(default_factory=lambda: [0.5])
    reg_alpha: list[float] = field(default_factory=lambda: [0.0])
    scale_pos_weight: float = 0.99
    # R's xgboost started boosting from p = 0.5; xgboost >= 2.0 estimates the base score from
    # the labels (~0.535 up-days), which with tiny learning rates keeps every forecast > 0.5.
    base_score: float = 0.5
    n_rounds: int = 500
    early_stopping_rounds: int = 50
    seed: int = 10


@dataclass
class SVRConfig:
    cost: list[float] = field(default_factory=lambda: [0.01, 0.1, 1.0])
    gamma: list[float] = field(default_factory=lambda: [0.02, 0.1, 0.5])
    epsilon: list[float] = field(default_factory=lambda: [0.7, 0.8, 0.9, 0.95])


@dataclass
class BaselineConfig:
    rf: RFConfig = field(default_factory=RFConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    svr: SVRConfig = field(default_factory=SVRConfig)
    top_k: int = 4


@dataclass
class ExplainConfig:
    shap_max_rows: int = 300
    shap_background: int = 100


@dataclass
class Config:
    name: str = "improved"
    seed: int = 123
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    scaling: ScalingConfig = field(default_factory=ScalingConfig)
    nn: NNConfig = field(default_factory=NNConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)

    # ------------------------------------------------------------------ paths
    @property
    def report_dir(self) -> Path:
        return PROJECT_ROOT / "reports" / self.name

    def out(self, kind: str) -> Path:
        """``reports/<name>/<kind>/`` (created on demand); kind = figures | tables | artifacts."""
        path = self.report_dir / kind
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cache_dir(self) -> Path:
        return PROJECT_ROOT / self.data.cache_dir

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls, data: dict[str, Any] | None):
    """Recursively build nested dataclasses from a dict, rejecting unknown keys."""
    data = data or {}
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        typ = hints[name]
        kwargs[name] = _build(typ, value) if is_dataclass(typ) else value
    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as fh:
        return _build(Config, yaml.safe_load(fh))
