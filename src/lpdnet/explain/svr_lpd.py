r"""Analytic LPD of an RBF support vector regression.

With standardised inputs :math:`z = (x-\mu)/s`, the SVR forecast is

.. math:: \hat y(x) = \mu_y + s_y\Big(\sum_i \alpha_i\, e^{-\gamma\lVert z - v_i\rVert^2} + b\Big),

so

.. math:: \frac{\partial \hat y}{\partial x_j} = \frac{s_y}{s_j}\sum_i \alpha_i K_i\,
          (-2\gamma)\,(z_j - v_{ij}).

The thesis code evaluated the kernel between *unscaled* inputs and the *scaled* support
vectors and omitted the :math:`s_y/s_j` factor; both are fixed here.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import TransformedTargetRegressor

Array = np.ndarray


def svr_rbf_lpd(model: TransformedTargetRegressor, X, chunk_size: int = 512) -> Array:
    """LPD in raw units for a model built by :func:`lpdnet.models.baselines.make_svr`."""
    pipe = model.regressor_
    scaler, svr = pipe.named_steps["scaler"], pipe.named_steps["svr"]
    y_scale = float(model.transformer_.scale_[0])
    gamma = float(svr._gamma)
    sv = svr.support_vectors_
    alpha = svr.dual_coef_[0]
    Z = scaler.transform(np.asarray(X, dtype=float))
    out = np.empty_like(Z)
    sv_sq = np.sum(sv**2, axis=1)
    for start in range(0, len(Z), chunk_size):
        z = Z[start : start + chunk_size]
        d2 = np.sum(z**2, axis=1)[:, None] - 2 * z @ sv.T + sv_sq[None, :]
        ka = np.exp(-gamma * np.maximum(d2, 0.0)) * alpha[None, :]  # (n, n_sv)
        out[start : start + chunk_size] = -2 * gamma * (z * ka.sum(1)[:, None] - ka @ sv)
    return out * y_scale / scaler.scale_[None, :]
