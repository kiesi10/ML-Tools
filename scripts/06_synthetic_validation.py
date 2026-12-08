"""Validate LPD (and its second-order extension QPD) on data with known derivatives.

1. Linear DGP with correlated regressors (``generate_data_func`` in R): mean LPD ~ true weights.
2. Nonlinear DGP ``y = sin(2 x1) + 0.5 x2^2 + 0.3 x1 x3``: LPD tracks the analytic gradient
   point by point, QPD tracks the analytic second derivatives.
3. Time-varying AR(1) (``generate_data_non_linear_ar1_func`` in R): the coefficient varies
   with *time*, which a net fed only with lagged values cannot represent. A caveat:
   LPD explains the fitted net, not dependence the net cannot express.
"""

import numpy as np
import pandas as pd

from lpdnet import plotting
from lpdnet.data.synthetic import generate_linear, generate_nonlinear, generate_time_varying_ar1
from lpdnet.explain.lpd import hessian_diag
from lpdnet.explain.validation import fit_scaled_net
from lpdnet.pipeline import parse_config, write_json


def main() -> None:
    cfg = parse_config(__doc__)
    figs, tabs = cfg.out("figures"), cfg.out("tables")
    hidden = cfg.nn.hidden
    summary = {}

    # 1) linear --------------------------------------------------------------------------
    w = np.array([1.0, -0.5, 0.25, 0.0])
    lin = generate_linear(w, sigma=0.5, common_factor_weights=[1.0, 1.0, 0.5, 0.5], n=3000, seed=1)
    net = fit_scaled_net(lin.X, lin.y, hidden, seed=1)
    J = net.lpd_raw(lin.X)
    ols = np.linalg.lstsq(np.c_[np.ones(len(lin.y)), lin.X], lin.y, rcond=None)[0][1:]
    lin_table = pd.DataFrame(
        {"true_w": w, "ols": ols, "mean_lpd": J.mean(0), "sd_lpd_over_time": J.std(0)},
        index=[f"x{j + 1}" for j in range(w.size)],
    )
    lin_table.to_csv(tabs / "synthetic_linear.csv")
    summary["linear_max_abs_error_mean_lpd"] = float(np.max(np.abs(J.mean(0) - w)))
    print("Linear DGP:\n", lin_table.round(3))

    # 2) nonlinear -----------------------------------------------------------------------
    nl = generate_nonlinear(4000, noise=0.1, seed=2)
    net = fit_scaled_net(nl.X, nl.y, hidden, seed=2)
    J = net.lpd_raw(nl.X)
    H = hessian_diag(net.model, net.x_scaler.transform(nl.X))
    H_raw = H * net.y_scaler.scale[0] / net.x_scaler.scale**2
    x1 = nl.X[:, 0]
    true_h = np.column_stack([-4 * np.sin(2 * x1), np.ones(len(x1)), np.zeros(len(x1))])
    names = ["x1", "x2", "x3"]
    corr = [float(np.corrcoef(nl.true_lpd[:, j], J[:, j])[0, 1]) for j in range(3)]
    nl_table = pd.DataFrame(
        {
            "corr_lpd_vs_true_gradient": corr,
            "rmse_lpd": np.sqrt(np.mean((J - nl.true_lpd) ** 2, axis=0)),
            "mean_qpd": H_raw.mean(0),
            "mean_true_second_derivative": true_h.mean(0),
            "corr_qpd_vs_true": [
                float(np.corrcoef(true_h[:, 0], H_raw[:, 0])[0, 1]),
                np.nan,
                np.nan,
            ],
        },
        index=names,
    )
    nl_table.to_csv(tabs / "synthetic_nonlinear.csv")
    summary["nonlinear_min_corr"] = float(min(corr))
    print("\nNonlinear DGP:\n", nl_table.round(3))
    plotting.save(
        plotting.scatter_truth(
            nl.true_lpd, J, names, "LPD of a trained net vs the true gradient (nonlinear DGP)"
        ),
        figs / "synthetic_nonlinear_lpd.png",
    )

    # 3) time-varying AR(1) ----------------------------------------------------------------
    ar = generate_time_varying_ar1(3000, lags=1, freq=2.0, seed=3)
    net = fit_scaled_net(ar.X, ar.y, hidden, seed=3)
    J = net.lpd_raw(ar.X)[:, 0]
    frame = pd.DataFrame({"true AR coefficient a_t": ar.true_lpd[:, 0], "LPD of lag 1": J})
    frame.to_csv(tabs / "synthetic_time_varying_ar1.csv", index_label="t")
    summary["tv_ar1_corr"] = float(np.corrcoef(ar.true_lpd[:, 0], J)[0, 1])
    print(f"\nTime-varying AR(1): corr(LPD, a_t) = {summary['tv_ar1_corr']:.2f} (expected: weak)")
    plotting.save(
        plotting.lines(
            frame,
            "Time-varying AR(1): the net sees only y(t-1), so its LPD cannot follow a(t)",
            ylabel="d y(t) / d y(t-1)",
        ),
        figs / "synthetic_time_varying_ar1.png",
    )
    write_json(cfg.out("artifacts") / "synthetic_summary.json", summary)


if __name__ == "__main__":
    main()
