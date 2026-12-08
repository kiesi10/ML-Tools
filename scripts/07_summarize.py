"""Collect all test-period results into the thesis tables (CSV, LaTeX, Markdown).

* ``final_results``:   buy-and-hold + top-k ensemble of every family (signum rule for the NN)
* ``final_costs``:     the same, with transaction costs
* ``appendix``:        every variant and rule, without costs
* ``comparison.md``:   thesis replication vs improved config, if both have been run, plus
  two cross-config figures in ``reports/figures/``: the LPD of both nets over the test
  period, and each ensemble against its frozen linearisation (training-period mean LPD)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from lpdnet import plotting
from lpdnet.config import PROJECT_ROOT, load_config
from lpdnet.pipeline import (
    frozen_linearisation,
    linear_forecasts,
    load_dataset,
    load_pickle,
    parse_config,
)

COLS = {
    "cum_log_return": "Cum. log-return",
    "sharpe": "Sharpe ratio",
    "max_drawdown": "Max drawdown",
}
FAMILY_ORDER = ["Buy-and-hold", "RF", "XGB", "SVM", "NN"]
CONFIG_ORDER = ["thesis_replication", "improved"]
LPD_FEATURES = ["diff_log_volume_lag_1", "lag_1", "roll_mean_5", "diff_sigma_t"]
BP = 1e4


def load_results(table_dir: Path) -> pd.DataFrame:
    files = sorted(table_dir.glob("results_*.csv"))
    if not files:
        raise SystemExit(f"No results in {table_dir}; run scripts 03 and 04 first.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["model", "variant", "rule", "costs"])
    df["order"] = df["model"].map({m: i for i, m in enumerate(FAMILY_ORDER)})
    df["label"] = df.apply(
        lambda r: (
            "Buy-and-hold" if r.model == "Buy-and-hold" else f"{r.model} {r.variant} {r.rule}"
        ),
        axis=1,
    )
    return df.sort_values(["order", "variant", "rule"], kind="stable")


def pick_final(df: pd.DataFrame, costs: bool) -> pd.DataFrame:
    sel = df[(df.costs == costs) & ((df.model == "Buy-and-hold") | (df.variant == "ensemble"))]
    is_nn = sel.model == "NN"
    sel = sel[~is_nn | sel.rule.str.startswith("signum")]
    return sel.set_index("label")[list(COLS)].rename(columns=COLS)


def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    head = "| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    body = [
        "| "
        + " | ".join(
            [str(i)] + [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        )
        + " |"
        for i, row in zip(df.index, df.to_numpy(), strict=True)
    ]
    return "\n".join([head, sep, *body])


def write(df: pd.DataFrame, out: Path, name: str, caption: str) -> None:
    df = df.round(3)
    df.index.name = "Strategy"
    df.to_csv(out / f"{name}.csv")
    (out / f"{name}.tex").write_text(
        df.to_latex(float_format="%.3f", caption=caption, label=f"tab:{name}"), encoding="utf-8"
    )
    (out / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")


def comparison_figures(reports: Path, configs: list[str]) -> None:
    """LPD paths of both configs, and each ensemble vs its frozen linearisation."""
    figs = reports / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    lpd_paths, scatter = {}, {}
    for name in configs:
        art = reports / name / "artifacts"
        cfg_path = PROJECT_ROOT / "configs" / f"{name}.yaml"
        if not (art / "nn_ensemble.pkl").exists() or not cfg_path.exists():
            return
        lpd_paths[name] = pd.read_csv(art / "lpd_test_bp_per_sd.csv", index_col=0, parse_dates=True)
        ds, _ = load_dataset(load_config(cfg_path))
        nets = load_pickle(art / "nn_ensemble.pkl")
        net = np.array([n.predict(ds.test.X) for n in nets]) * BP
        lin = linear_forecasts(frozen_linearisation(nets, ds.train.X), ds.test.X) * BP
        scatter[name] = (net, lin)
    plotting.save(
        plotting.config_lines(
            lpd_paths,
            LPD_FEATURES,
            "LPD over the test period: forecast change for a 1-sd feature move",
            ylabel="bp",
        ),
        figs / "lpd_thesis_vs_improved.png",
    )
    plotting.save(
        plotting.net_vs_linear(
            scatter, "Each net vs its frozen linearisation (training-period mean LPD), test period"
        ),
        figs / "net_vs_frozen_linearisation.png",
    )


def main() -> None:
    cfg = parse_config(__doc__)
    tabs = cfg.out("tables")
    df = load_results(tabs)
    final = pick_final(df, costs=False)
    final_c = pick_final(df, costs=True)
    appendix = df[~df.costs].set_index("label")[list(COLS)].rename(columns=COLS)
    write(final, tabs, "final_results", f"Test period 2020-2025, no costs ({cfg.name})")
    write(final_c, tabs, "final_results_costs", f"Test period 2020-2025, 10 bp costs ({cfg.name})")
    write(appendix, tabs, "appendix_results", f"All strategies, test period, no costs ({cfg.name})")
    print(f"== {cfg.name}: final results (no costs) ==\n{final.round(3).to_string()}\n")
    print(f"== {cfg.name}: final results (10 bp costs) ==\n{final_c.round(3).to_string()}\n")

    # Cross-config comparison -------------------------------------------------------------
    reports = PROJECT_ROOT / "reports"
    found = [p.name for p in reports.iterdir() if (p / "tables" / "final_results.csv").exists()]
    configs = sorted(found, key=lambda n: (CONFIG_ORDER + [n]).index(n))
    if len(configs) > 1:
        parts = []
        for name in configs:
            for costs, fname in ((False, "final_results"), (True, "final_results_costs")):
                t = pd.read_csv(reports / name / "tables" / f"{fname}.csv", index_col=0)[
                    "Sharpe ratio"
                ]
                parts.append(t.rename(f"{name} ({'costs' if costs else 'no costs'})"))
        comp = pd.concat(parts, axis=1)
        comp.index.name = "Sharpe ratio"
        comp.to_csv(reports / "comparison.csv")
        (reports / "comparison.md").write_text(to_markdown(comp), encoding="utf-8")
        print(f"== Sharpe ratio across configs ==\n{comp.round(3).to_string()}")
        comparison_figures(reports, configs)


if __name__ == "__main__":
    main()
