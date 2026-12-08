"""End-to-end: a trained net's LPD recovers known derivatives (run with ``pytest -m slow``)."""

import numpy as np
import pytest

from lpdnet.data.synthetic import generate_linear, generate_nonlinear
from lpdnet.explain.lpd import hessian_diag
from lpdnet.explain.validation import fit_scaled_net

pytestmark = pytest.mark.slow


def test_linear_dgp_mean_lpd_recovers_weights():
    w = np.array([1.0, -0.5, 0.25])
    d = generate_linear(w, sigma=0.5, common_factor_weights=[1.0, 1.0, 0.5], n=2000, seed=0)
    net = fit_scaled_net(d.X, d.y, hidden=(10, 5), seed=0)
    np.testing.assert_allclose(net.lpd_raw(d.X).mean(axis=0), w, atol=0.05)


def test_nonlinear_dgp_lpd_and_qpd_track_truth():
    d = generate_nonlinear(3000, noise=0.1, seed=1)
    net = fit_scaled_net(d.X, d.y, hidden=(20, 10), seed=1)
    J = net.lpd_raw(d.X)
    for j in range(3):
        assert np.corrcoef(d.true_lpd[:, j], J[:, j])[0, 1] > 0.95
    H = hessian_diag(net.model, net.x_scaler.transform(d.X)) * (
        net.y_scaler.scale[0] / net.x_scaler.scale**2
    )
    assert np.corrcoef(-4 * np.sin(2 * d.X[:, 0]), H[:, 0])[0, 1] > 0.85
    # Curvature of x2^2 (true value 1) is recovered in sign and order of magnitude; sigmoid
    # nets systematically shrink second derivatives near the edges of the sample (~0.7-0.8).
    assert 0.5 < H[:, 1].mean() < 1.2
