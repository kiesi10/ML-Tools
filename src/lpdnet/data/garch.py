"""Conditional volatility feature from an AR-GARCH model.

Port of the ``garchFit`` call and ``compute_sigma_t_out_of_sample_func_garch22`` in
``main SP500.R``:

1. Fit AR(``ar_lags``)-GARCH(``p``, ``q``) on the training period with ``arch``.
2. Run the variance recursion over the full sample with the parameters held fixed:

   .. math:: \\sigma_t^2 = \\omega + \\sum_{i=1}^p \\alpha_i \\varepsilon_{t-i}^2
             + \\sum_{j=1}^q \\beta_j \\sigma_{t-j}^2,
             \\qquad \\varepsilon_t = r_t - c - \\sum_k \\phi_k r_{t-k}.

Fixes relative to the R helper: the residuals include the AR mean terms (R used
``x_out - mu`` and silently dropped the ARMA part), and the pre-sample "backcast" is
computed from training residuals only. (``arch``'s own ``fix`` on the full series computes
its backcast from full-sample OLS residuals, which leaks a little test-period information
into training-period volatilities; ``tests/test_data.py::test_no_look_ahead`` catches it.)

``arch`` has no MA terms, so fGarch's ARMA(1,1) mean becomes AR(1).
``sigma_t`` is the one-step-ahead conditional volatility of day ``t``: it uses returns up to
``t-1`` only and is therefore a legitimate predictor of the return on day ``t``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model

from lpdnet.config import GarchConfig

PCT = 100.0  # fit on percent returns for numerical stability
BACKCAST_OBS = 75  # same EWMA backcast as `arch` (lambda = 0.94 over the first 75 residuals)


def _model(returns: pd.Series, cfg: GarchConfig):
    return arch_model(
        returns * PCT,
        mean="AR" if cfg.ar_lags > 0 else "Constant",
        lags=cfg.ar_lags if cfg.ar_lags > 0 else None,
        vol="GARCH",
        p=cfg.p,
        q=cfg.q,
        dist="normal",
        rescale=False,
    )


def _ewma_backcast(resid: np.ndarray) -> float:
    tau = min(BACKCAST_OBS, resid.size)
    w = 0.94 ** np.arange(tau)
    return float(np.sum(w / w.sum() * resid[:tau] ** 2))


def garch_recursion(
    resid: np.ndarray, omega: float, alpha: np.ndarray, beta: np.ndarray, backcast: float
) -> np.ndarray:
    """Conditional variances; pre-sample squared residuals and variances = ``backcast``."""
    n = resid.size
    eps2 = resid**2
    sigma2 = np.empty(n)
    for t in range(n):
        s = omega
        for i, a in enumerate(alpha, start=1):
            s += a * (eps2[t - i] if t - i >= 0 else backcast)
        for j, b in enumerate(beta, start=1):
            s += b * (sigma2[t - j] if t - j >= 0 else backcast)
        sigma2[t] = s
    return sigma2


def garch_sigma(
    returns: pd.Series, train_end: str, cfg: GarchConfig
) -> tuple[pd.Series, pd.Series]:
    """Fit on ``returns[:train_end]``, filter the full series with fixed parameters.

    Returns ``(sigma, params)``; ``sigma`` is in return units (not percent) and NaN for the
    first ``ar_lags`` observations.
    """
    r = returns.dropna() * PCT
    fit = _model(r.loc[:train_end] / PCT, cfg).fit(disp="off")
    params = fit.params

    # Residuals of the mean model with the fitted (training) parameters.
    k = cfg.ar_lags
    mean = np.full(r.size, params.iloc[0])
    for lag in range(1, k + 1):
        mean[k:] += params.iloc[lag] * r.to_numpy()[k - lag : r.size - lag]
    resid = (r.to_numpy() - mean)[k:]

    n_train = int((r.index <= pd.Timestamp(train_end)).sum()) - k
    backcast = _ewma_backcast(resid[:n_train])
    omega = float(params["omega"])
    alpha = np.array([params[f"alpha[{i}]"] for i in range(1, cfg.p + 1)])
    beta = np.array([params[f"beta[{j}]"] for j in range(1, cfg.q + 1)])
    sigma2 = garch_recursion(resid, omega, alpha, beta, backcast)

    sigma = pd.Series(np.nan, index=r.index, name="sigma_t")
    sigma.iloc[k:] = np.sqrt(sigma2) / PCT
    return sigma, params
