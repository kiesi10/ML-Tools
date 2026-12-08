import itertools

import numpy as np
import pytest

from lpdnet.nn import ACTIVATIONS, MLP, TrainConfig, fit

HIDDEN = [(5,), (6, 4), (5, 4, 3)]
COMBOS = list(
    itertools.product(["sigmoid", "atan", "tanh"], ["identity", "sigmoid", "atan"], HIDDEN)
)


def _data(n=40, p=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=n)
    return X, 0.3 * y


@pytest.mark.parametrize("name", sorted(ACTIVATIONS))
def test_activation_derivatives(name):
    act = ACTIVATIONS[name]
    z = np.linspace(-4, 4, 41)
    h = 1e-5
    np.testing.assert_allclose(act.df(z), (act.f(z + h) - act.f(z - h)) / (2 * h), atol=1e-8)
    np.testing.assert_allclose(act.d2f(z), (act.df(z + h) - act.df(z - h)) / (2 * h), atol=1e-7)


@pytest.mark.parametrize("act,out_act,hidden", COMBOS)
def test_backprop_matches_finite_differences(act, out_act, hidden):
    X, y = _data()
    net = MLP(3, hidden, activation=act, output_activation=out_act, init="xavier", seed=1)
    theta = net.get_flat_params()
    dW, db = net.backward(net.forward(X), y)
    g = net.flat_grad(dW, db)
    h = 1e-6
    num = np.empty_like(theta)
    for k in range(theta.size):
        tp, tm = theta.copy(), theta.copy()
        tp[k] += h
        tm[k] -= h
        net.set_flat_params(tp)
        lp = net.loss(X, y)
        net.set_flat_params(tm)
        lm = net.loss(X, y)
        num[k] = (lp - lm) / (2 * h)
    net.set_flat_params(theta)
    np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-9)


def test_flat_params_roundtrip_and_count():
    net = MLP(7, (50, 30), init="thesis_uniform", seed=3)
    # compute_number_parameters in R: sum over layers of n_out * n_in + n_out
    expected = 50 * 7 + 50 + 30 * 50 + 30 + 1 * 30 + 1
    assert net.n_params == expected
    theta = np.arange(expected, dtype=float)
    net.set_flat_params(theta)
    np.testing.assert_array_equal(net.get_flat_params(), theta)
    # R orientation: first block is W1 (n_h1 x n_x) filled by row -> W1[0, :] in R = row 0
    assert net.weights[0][:, 0].tolist() == list(range(7))


def test_thesis_init_scales():
    net = MLP(32, (50, 30), init="thesis_uniform", seed=0)
    assert net.weights[0].min() >= 0 and net.weights[0].max() <= 0.9 / 32
    assert net.weights[1].max() <= 0.9 / 50
    # replicated quirk of the thesis: output layer scaled by 0.9 / n_y
    assert net.weights[2].max() > 0.9 / 30


def test_best_params_are_the_ones_that_produced_best_loss():
    """Regression test for the off-by-one in R's trainModel (stored post-update params)."""
    X, y = _data(n=60)
    net = MLP(3, (8,), init="xavier", seed=2)
    # Large step size so that the loss oscillates and the last iterate is not the best one.
    res = fit(net, X, y, TrainConfig(epochs=40, optimizer="gd", learning_rate=2.5))
    assert res.best_loss == pytest.approx(res.model.loss(X, y), rel=1e-12)
    assert res.best_loss == pytest.approx(res.train_loss.min(), rel=1e-12)


@pytest.mark.parametrize("optimizer,lr,batch", [("gd", 0.2, None), ("adam", 0.01, 16)])
def test_training_reduces_loss(optimizer, lr, batch):
    X, y = _data(n=200)
    net = MLP(3, (10, 5), init="xavier", seed=0)
    start = net.loss(X, y)
    res = fit(
        net,
        X,
        y,
        TrainConfig(epochs=150, optimizer=optimizer, learning_rate=lr, batch_size=batch),
        seed=0,
    )
    assert res.best_loss < 0.6 * start


def test_lbfgs_and_early_stopping():
    X, y = _data(n=200)
    res = fit(MLP(3, (10,), seed=0), X, y, TrainConfig(epochs=100, optimizer="lbfgs"))
    assert res.model.loss(X, y) < 0.05
    Xv, yv = _data(n=100, seed=5)
    res = fit(
        MLP(3, (10,), seed=0),
        X,
        y,
        TrainConfig(epochs=2000, optimizer="adam", learning_rate=0.05, early_stopping_patience=10),
        X_val=Xv,
        y_val=yv,
        seed=0,
    )
    assert len(res.val_loss) < 2001  # stopped early
    assert res.best_loss == pytest.approx(res.model.loss(Xv, yv))


def test_l2_without_validation_monitors_the_penalised_objective():
    """With L2 and no validation set the best epoch must minimise MSE + penalty.

    Monitoring the unpenalised MSE would restore an early, barely regularised epoch.
    """
    X, y = _data(n=100)
    lam = 50.0
    res = fit(
        MLP(3, (10,), seed=0),
        X,
        y,
        TrainConfig(epochs=200, optimizer="gd", learning_rate=0.2, l2_lambda=lam),
    )
    m = res.model
    objective = m.loss(X, y) + lam / m.n_weights * sum(float(np.sum(W**2)) for W in m.weights)
    assert res.best_loss == pytest.approx(objective, rel=1e-12)
    assert res.best_epoch > 100  # the objective keeps falling for most of the run
    assert res.train_loss[res.best_epoch] > res.train_loss.min()  # MSE alone would pick earlier


def test_l2_shrinks_weights():
    X, y = _data(n=100)
    cfg = dict(epochs=200, optimizer="gd", learning_rate=0.2)
    plain = fit(MLP(3, (10,), seed=0), X, y, TrainConfig(**cfg)).model
    reg = fit(MLP(3, (10,), seed=0), X, y, TrainConfig(**cfg, l2_lambda=50.0)).model
    assert np.sum(reg.weights[0] ** 2) < np.sum(plain.weights[0] ** 2)
