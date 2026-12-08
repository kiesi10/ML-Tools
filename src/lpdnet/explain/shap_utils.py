"""SHAP helpers (``fastshap`` / ``shapviz`` in R). ``shap`` is an optional dependency."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd


def shap_available() -> bool:
    try:
        import shap  # noqa: F401
    except ImportError:
        print("  [skip] `shap` not installed: pip install -e '.[explain]'")
        return False
    return True


def tree_shap(model, X: pd.DataFrame):
    import shap

    return shap.TreeExplainer(model)(X)


def permutation_shap(
    predict: Callable[[np.ndarray], np.ndarray],
    X: pd.DataFrame,
    background: pd.DataFrame,
    seed: int = 123,
):
    """Model-agnostic Shapley values via antithetic permutation sampling."""
    import shap

    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.PermutationExplainer(predict, masker, seed=seed)
    return explainer(X, max_evals=2 * X.shape[1] + 1 + 2 * 10, silent=True)


def mean_abs_shap(explanation, columns) -> pd.Series:
    return pd.Series(np.abs(explanation.values).mean(axis=0), index=columns).sort_values(
        ascending=False
    )


def beeswarm(explanation, title: str, path: Path, max_display: int = 15) -> None:
    import matplotlib.pyplot as plt
    import shap

    shap.plots.beeswarm(explanation, max_display=max_display, show=False, plot_size=(8, 5.5))
    plt.title(title, loc="left", fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight", dpi=160)
    plt.close("all")
