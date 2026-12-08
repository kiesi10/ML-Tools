import numpy as np
import pandas as pd
import pytest

from lpdnet.config import FeatureConfig, GarchConfig, ScalingConfig, load_config
from lpdnet.data.features import CALENDAR_COLS, TARGET, build_features
from lpdnet.data.splits import fit_scalers, split_by_date
from lpdnet.data.synthetic import generate_linear, generate_nonlinear, generate_time_varying_ar1

TRAIN_END = "2004-12-31"


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2000-01-03", "2007-12-31")
    vol = np.full(len(dates), 0.01)
    r = np.empty(len(dates))
    for t in range(len(dates)):  # simple GARCH-like returns so the fit is well-posed
        r[t] = vol[t] * rng.standard_t(6) / np.sqrt(1.5)
        if t + 1 < len(dates):
            vol[t + 1] = np.sqrt(1e-6 + 0.08 * r[t] ** 2 + 0.9 * vol[t] ** 2)
    df = pd.DataFrame(
        {"adjusted": 100 * np.exp(np.cumsum(r)), "volume": rng.lognormal(20, 0.3, len(dates))},
        index=dates,
    )
    df.index.name = "date"
    return df


CFG = FeatureConfig(n_lags=10, rolling_step=5, garch=GarchConfig(p=1, q=1, ar_lags=1))


def test_feature_layout(prices):
    frame, params = build_features(prices, CFG, TRAIN_END)
    assert frame.columns[0] == TARGET
    assert {"lag_1", "lag_10", "roll_mean_5", "roll_mean_10", "diff_sigma_t"} <= set(frame.columns)
    assert frame[CALENDAR_COLS[:12]].sum(axis=1).eq(1).all()
    assert frame[CALENDAR_COLS[12:]].sum(axis=1).eq(1).all()
    assert not frame.isna().any().any()
    np.testing.assert_allclose(
        frame["lag_1"].iloc[1:].to_numpy(), frame[TARGET].iloc[:-1].to_numpy()
    )
    np.testing.assert_allclose(
        frame["roll_mean_5"], frame[[f"lag_{i}" for i in range(1, 6)]].mean(axis=1)
    )


def test_no_look_ahead(prices):
    """Changing the price on day t0 (in the test period) must not change any feature <= t0."""
    base, _ = build_features(prices, CFG, TRAIN_END)
    t0 = pd.Timestamp("2006-06-15")
    shocked = prices.copy()
    shocked.loc[t0:, "adjusted"] *= 1.10  # +10% jump on t0 (persists afterwards)
    shocked.loc[t0, "volume"] *= 3
    new, _ = build_features(shocked, CFG, TRAIN_END)
    feats = [c for c in base.columns if c != TARGET]
    pd.testing.assert_frame_equal(base.loc[:t0, feats], new.loc[:t0, feats])
    assert new.loc[t0, TARGET] != pytest.approx(base.loc[t0, TARGET])
    after = base.index[base.index > t0][0]
    assert new.loc[after, "lag_1"] != pytest.approx(base.loc[after, "lag_1"])
    assert new.loc[after, "diff_sigma_t"] != pytest.approx(base.loc[after, "diff_sigma_t"])


def test_splits_and_scalers(prices):
    frame, _ = build_features(prices, CFG, TRAIN_END)
    ds = split_by_date(frame, TRAIN_END, "2005-12-31")
    assert ds.train.dates.max() <= pd.Timestamp(TRAIN_END) < ds.val.dates.min()
    assert ds.val.dates.max() <= pd.Timestamp("2005-12-31") < ds.test.dates.min()
    xs, ys = fit_scalers(ScalingConfig("standard"), ds.train.X, ds.train.y)
    Z = xs.transform(ds.train.X)
    np.testing.assert_allclose(Z.mean(0), 0, atol=1e-10)
    np.testing.assert_allclose(xs.inverse(Z), ds.train.X.to_numpy(), atol=1e-14)
    xt, yt = fit_scalers(ScalingConfig("thesis", 1000), ds.train.X, ds.train.y)
    is_dummy = ds.train.X.columns.isin(CALENDAR_COLS)
    assert np.all(xt.scale[is_dummy] == 1000) and np.all(xt.scale[~is_dummy] == 1)
    assert yt.scale[0] == 1 and yt.center[0] == 0


def test_configs_load():
    for name in ("thesis_replication", "improved"):
        cfg = load_config(f"configs/{name}.yaml")
        assert cfg.name == name
        assert cfg.nn.hidden == [50, 30]
    with pytest.raises(ValueError):
        from lpdnet.config import Config, _build

        _build(Config, {"not_a_key": 1})


def test_synthetic_generators():
    d = generate_linear([1.0, -0.5], 0.1, [1.0, 1.0], 500, seed=0)
    beta = np.linalg.lstsq(np.c_[np.ones(500), d.X], d.y, rcond=None)[0][1:]
    np.testing.assert_allclose(beta, [1.0, -0.5], atol=0.05)
    ar = generate_time_varying_ar1(200, 2, 2.0, seed=0)
    assert ar.X.shape == (200, 2)
    np.testing.assert_allclose(ar.X[1:, 0], ar.y[:-1])  # column 0 is lag 1
    nl = generate_nonlinear(100, seed=0)
    assert nl.true_lpd.shape == (100, 3)


def test_garch_recursion_matches_arch_in_sample(prices):
    from lpdnet.data.garch import _model, garch_sigma

    r = np.log(prices["adjusted"]).diff().dropna()
    g = GarchConfig(p=2, q=2, ar_lags=1)
    sigma, _ = garch_sigma(r, TRAIN_END, g)
    ref = _model(r.loc[:TRAIN_END], g).fit(disp="off").conditional_volatility / 100
    both = pd.concat([sigma, ref], axis=1, join="inner").dropna()
    # Identical recursion; only the pre-sample backcast differs (MLE vs OLS residuals),
    # whose influence decays geometrically.
    np.testing.assert_allclose(both.iloc[150:, 0], both.iloc[150:, 1], rtol=1e-6)
