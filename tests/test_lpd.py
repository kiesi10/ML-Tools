import itertools

import numpy as np
import pytest

from lpdnet.explain import (
    hessian,
    hessian_diag,
    lpd,
    lpd_cost,
    lpd_forward,
    lpd_intercept,
    lpd_to_raw_units,
)
from lpdnet.explain.numerical import numerical_hessian, numerical_hessian_diag, numerical_lpd
from lpdnet.nn import MLP

COMBOS = list(
    itertools.product(
        ["sigmoid", "atan"], ["identity", "sigmoid", "atan"], [(6,), (5, 4), (5, 4, 3)]
    )
)


def _net(act, out_act, hidden, p=4, seed=0):
    net = MLP(p, hidden, activation=act, output_activation=out_act, init="xavier", seed=seed)
    rng = np.random.default_rng(seed + 10)
    for b in net.biases:  # non-zero biases make the test less degenerate
        b += 0.3 * rng.normal(size=b.shape)
    return net


def _X(n=25, p=4, seed=1):
    return np.random.default_rng(seed).normal(size=(n, p))


@pytest.mark.parametrize("act,out_act,hidden", COMBOS)
def test_lpd_reverse_forward_and_numerical_agree(act, out_act, hidden):
    net, X = _net(act, out_act, hidden), _X()
    J = lpd(net, X)
    assert J.shape == X.shape
    np.testing.assert_allclose(J, lpd_forward(net, X), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(J, numerical_lpd(net.predict, X), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("act,out_act,hidden", COMBOS)
def test_hessian_matches_finite_differences(act, out_act, hidden):
    net, X = _net(act, out_act, hidden), _X(n=8)
    H = hessian(net, X, chunk_size=3)
    np.testing.assert_allclose(H, np.transpose(H, (0, 2, 1)), atol=1e-12)  # symmetric
    np.testing.assert_allclose(H, numerical_hessian(net.predict, X), rtol=1e-4, atol=1e-6)
    Hd = hessian_diag(net, X)
    np.testing.assert_allclose(Hd, np.diagonal(H, axis1=1, axis2=2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Hd, numerical_hessian_diag(net.predict, X), rtol=1e-4, atol=1e-6)


def test_intercept_gives_exact_linear_decomposition():
    net, X = _net("sigmoid", "identity", (5, 4)), _X(n=50)
    J = lpd(net, X)
    recon = lpd_intercept(net, X, J) + np.sum(J * X, axis=1)
    np.testing.assert_allclose(recon, net.predict(X), atol=1e-12)


def test_linear_net_lpd_is_product_of_weights():
    net = MLP(3, (4, 2), activation="sigmoid", output_activation="identity", seed=0)
    # Replace hidden activation by identity: LPD must equal W1 @ W2 @ W3 everywhere.
    from lpdnet.nn.activations import IDENTITY

    net.hidden_activation = IDENTITY
    X = _X(n=10, p=3)
    expected = (net.weights[0] @ net.weights[1] @ net.weights[2])[:, 0]
    np.testing.assert_allclose(lpd(net, X), np.tile(expected, (10, 1)), atol=1e-12)
    np.testing.assert_allclose(hessian_diag(net, X), 0.0, atol=1e-12)


def test_lpd_cost():
    net, X = _net("atan", "identity", (5,)), _X()
    y = np.random.default_rng(3).normal(size=len(X))

    def sq_err(Xm):
        return (net.predict(Xm) - y) ** 2

    np.testing.assert_allclose(lpd_cost(net, X, y), numerical_lpd(sq_err, X), rtol=1e-6, atol=1e-9)


def test_raw_unit_conversion():
    rng = np.random.default_rng(0)
    mu, sd = rng.normal(size=3), rng.uniform(0.5, 2, size=3)
    mu_y, sd_y = 0.1, 3.0
    net = MLP(3, (5,), seed=0)
    X_raw = rng.normal(size=(20, 3)) * sd + mu

    def raw_predict(Xr):
        return mu_y + sd_y * net.predict((Xr - mu) / sd)

    J_raw = lpd_to_raw_units(lpd(net, (X_raw - mu) / sd), sd, sd_y)
    np.testing.assert_allclose(J_raw, numerical_lpd(raw_predict, X_raw), rtol=1e-6)


def test_svr_rbf_lpd_matches_finite_differences():
    from lpdnet.explain.svr_lpd import svr_rbf_lpd
    from lpdnet.models.baselines import make_svr

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4)) * [1.0, 0.01, 5.0, 0.2] + [0.0, 0.0, 3.0, 1.0]  # mixed scales
    y = np.sin(X[:, 0]) + 30 * X[:, 1] + 0.1 * rng.normal(size=300)
    model = make_svr(cost=1.0, gamma=0.1, epsilon=0.1).fit(X, y)
    Xq = X[:20]
    np.testing.assert_allclose(
        svr_rbf_lpd(model, Xq, chunk_size=7),
        numerical_lpd(model.predict, Xq, step=1e-6),
        rtol=1e-4,
        atol=1e-6,
    )


def test_frozen_linearisation_reproduces_a_linear_net_but_not_a_nonlinear_one():
    """The frozen linearisation (mean LPD on a fit sample) is exact iff the net is linear."""
    from lpdnet.data.splits import AffineScaler
    from lpdnet.pipeline import ScaledNet, frozen_linearisation, linear_forecasts

    rng = np.random.default_rng(0)
    X_fit, X_new = rng.normal(size=(80, 4)), rng.normal(size=(30, 4))
    xs = AffineScaler(X_fit.mean(axis=0), X_fit.std(axis=0))
    ys = AffineScaler(np.array([0.1]), np.array([2.0]))
    for act, exact in (("identity", True), ("sigmoid", False)):
        net = ScaledNet(MLP(4, (6,), activation=act, init="xavier", seed=1), xs, ys, seed=1)
        L = linear_forecasts(frozen_linearisation([net], X_fit), X_new)[0]
        close = np.allclose(L, net.predict(X_new), atol=1e-10)
        assert close == exact
