"""All figures (matplotlib), in one consistent and colour-blind-checked style.

Design rules: categorical colours are assigned in a fixed order (validated palette,
CVD-safe for adjacent series); buy-and-hold is always the dark neutral; no dual axes
(different scales go into stacked panels); more than a handful of series become small
multiples; thin lines, hairline solid grid; every multi-series chart has a legend and
direct end-labels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MUTED = "#c4c4c4"
BH = TEXT  # buy-and-hold reference line

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "lines.linewidth": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
    }
)


def save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _year_ticks(ax, index) -> None:
    """Sparse year ticks for small panels."""
    if isinstance(index, pd.DatetimeIndex):
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _end_label(ax, series: pd.Series, text: str, color: str) -> None:
    ax.annotate(
        text,
        xy=(series.index[-1], series.iloc[-1]),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": color, "lw": 0.8},
    )


def cumulative_performance(
    daily: Mapping[str, pd.Series], title: str, subtitle: str | None = None
) -> plt.Figure:
    """Cumulative log returns; the key ``"Buy-and-hold"`` is drawn in the neutral colour."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    k = 0
    for name, r in daily.items():
        cum = r.cumsum()
        is_bh = name.lower().startswith("buy")
        color = BH if is_bh else PALETTE[k % len(PALETTE)]
        k += 0 if is_bh else 1
        ax.plot(cum.index, cum.to_numpy(), color=color, lw=1.8 if is_bh else 1.4, label=name)
        if len(daily) <= 5:
            _end_label(ax, cum, f"{cum.iloc[-1]:+.2f}", color)
    ax.axhline(0, color=TEXT_2, lw=0.6)
    ax.set_ylabel("cumulative log return")
    ax.set_title(title)
    if subtitle:
        ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=8.5, color=TEXT_2, va="bottom")
    ax.legend(loc="upper left")
    return fig


def ensemble_paths(
    paths: pd.DataFrame, aggregate: pd.Series, buy_hold: pd.Series, title: str
) -> plt.Figure:
    """Each random net in light grey, the ensemble in slot 1, buy-and-hold in neutral."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for col in paths.columns:
        ax.plot(paths.index, paths[col].to_numpy(), color=MUTED, lw=0.7)
    ax.plot([], [], color=MUTED, lw=0.7, label=f"individual nets (n={paths.shape[1]})")
    bh = buy_hold.cumsum()
    agg = aggregate.cumsum()
    ax.plot(bh.index, bh.to_numpy(), color=BH, lw=1.8, label="Buy-and-hold")
    ax.plot(agg.index, agg.to_numpy(), color=PALETTE[0], lw=1.8, label="Ensemble (mean position)")
    _end_label(ax, bh, f"{bh.iloc[-1]:+.2f}", BH)
    _end_label(ax, agg, f"{agg.iloc[-1]:+.2f}", PALETTE[0])
    ax.set_ylabel("cumulative log return")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return fig


def split_overview(returns: pd.Series, log_volume: pd.Series, split: pd.Series) -> plt.Figure:
    """Log returns and log volume (stacked panels, shared time axis) coloured by split."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1.6]}
    )
    for k, name in enumerate(["train", "val", "test"]):
        m = split == name
        label = {"train": "Train", "val": "Validation", "test": "Test"}[name]
        ax1.plot(returns.index[m], returns[m], color=PALETTE[k], lw=0.5, label=label)
        ax2.plot(log_volume.index[m], log_volume[m], color=PALETTE[k], lw=0.5)
    ax1.set_ylabel("log return")
    ax2.set_ylabel("log volume")
    ax1.set_title("S&P 500: daily log returns and trading volume by data split")
    ax1.legend(loc="lower left", ncol=3)
    return fig


def small_multiples(
    frame: pd.DataFrame,
    title: str,
    ncols: int = 4,
    ylabel: str = "",
    reference: pd.Series | None = None,
    reference_label: str = "",
    sharey: bool = True,
    color: str = PALETTE[0],
) -> plt.Figure:
    """One panel per column (same colour), optional reference panel on top (own y-scale)."""
    cols = list(frame.columns)
    nrows = int(np.ceil(len(cols) / ncols))
    extra = 1 if reference is not None else 0
    fig = plt.figure(figsize=(3.0 * ncols, 2.0 * (nrows + extra) + 0.6))
    gs = fig.add_gridspec(nrows + extra, ncols, hspace=0.55, wspace=0.25)
    first = None
    if reference is not None:
        axr = fig.add_subplot(gs[0, :])
        axr.plot(reference.index, reference.to_numpy(), color=BH, lw=1.2)
        axr.set_title(reference_label, fontsize=9.5)
    for k, col in enumerate(cols):
        r, c = divmod(k, ncols)
        ax = fig.add_subplot(gs[r + extra, c], sharey=first if sharey else None)
        first = first or ax
        ax.plot(frame.index, frame[col].to_numpy(), color=color, lw=0.8)
        ax.set_title(col, fontsize=9, fontweight="normal")
        ax.tick_params(labelsize=7.5)
        _year_ticks(ax, frame.index)
        if c == 0 and ylabel:
            ax.set_ylabel(ylabel, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    return fig


def overlay_grid(
    daily_by_feature: Mapping[str, pd.DataFrame], title: str, ncols: int = 4
) -> plt.Figure:
    """Small multiples of the LPD exit rules vs buy-and-hold, one panel per feature."""
    names = list(daily_by_feature)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.0 * ncols, 2.1 * nrows + 0.8),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    series = [
        ("buy_and_hold", BH, "Buy-and-hold"),
        ("exit_when_high", PALETTE[0], "Exit when |LPD| high"),
        ("exit_when_low", PALETTE[1], "Exit when |LPD| low"),
    ]
    for ax, name in zip(axes.flat, names, strict=False):
        d = daily_by_feature[name]
        for col, color, _ in series:
            ax.plot(d.index, d[col].cumsum().to_numpy(), color=color, lw=0.9)
        ax.set_title(name, fontsize=9, fontweight="normal")
        ax.tick_params(labelsize=7.5)
        _year_ticks(ax, d.index)
    for ax in axes.flat[len(names) :]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=c, lw=1.4) for _, c, _ in series]
    fig.legend(handles, [lab for *_, lab in series], loc="upper right", ncol=3, fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def paired_bars(table: pd.DataFrame, title: str, xlabel: str) -> plt.Figure:
    """Horizontal grouped bars, one group per row of ``table``, one bar per column (<= 3)."""
    n, m = table.shape
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * n * m / 1.6 + 1.2))
    height = 0.8 / m
    y = np.arange(n)
    for k, col in enumerate(table.columns):
        ax.barh(
            y + (k - (m - 1) / 2) * height,
            table[col].to_numpy(),
            height=height * 0.85,
            color=PALETTE[k],
            label=col,
        )
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.axvline(0, color=TEXT_2, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(loc="lower right")
    return fig


def training_curves(curves: Sequence[np.ndarray], title: str, label: str = "MSE") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for c in curves:
        ax.plot(np.arange(len(c)), c, color=PALETTE[0], lw=0.8, alpha=0.6)
    ax.set_xlabel("epoch")
    ax.set_ylabel(label)
    ax.set_yscale("log")
    ax.set_title(title)
    return fig


def scatter_truth(
    true: np.ndarray, est: np.ndarray, names: Sequence[str], title: str
) -> plt.Figure:
    """Estimated vs true derivative, one panel per input."""
    p = len(names)
    fig, axes = plt.subplots(1, p, figsize=(3.2 * p, 3.2), squeeze=False)
    for j, ax in enumerate(axes.flat):
        ax.scatter(true[:, j], est[:, j], s=6, color=PALETTE[0], alpha=0.5, lw=0)
        lo = float(min(true[:, j].min(), est[:, j].min()))
        hi = float(max(true[:, j].max(), est[:, j].max()))
        ax.plot([lo, hi], [lo, hi], color=TEXT_2, lw=0.8)
        corr = np.corrcoef(true[:, j], est[:, j])[0, 1] if np.std(true[:, j]) > 0 else np.nan
        ax.set_title(f"{names[j]}  (corr {corr:.2f})", fontsize=9.5)
        ax.set_xlabel("true derivative")
        if j == 0:
            ax.set_ylabel("LPD of trained net")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def lines(
    frame: pd.DataFrame, title: str, ylabel: str = "", colors: Sequence[str] | None = None
) -> plt.Figure:
    """A few series on one axis (same units), legend + end labels."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    colors = colors or PALETTE
    for k, col in enumerate(frame.columns):
        ax.plot(frame.index, frame[col].to_numpy(), color=colors[k % len(colors)], label=col)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best")
    return fig


def config_lines(
    frames: Mapping[str, pd.DataFrame],
    features: Sequence[str],
    title: str,
    ylabel: str = "",
    ncols: int = 2,
) -> plt.Figure:
    """One panel per feature, one line per config (same units, shared y-axis).

    The noisier series are drawn first so that a smooth series stays visible on top.
    """
    names = list(frames)
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.4 * ncols, 2.5 * nrows + 1.0),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    noise = {n: float(frames[n][list(features)].diff().std().mean()) for n in names}
    for ax, feat in zip(axes.flat, features, strict=False):
        for n in sorted(names, key=lambda m: -noise[m]):
            k = names.index(n)
            smooth = noise[n] == min(noise.values())
            ax.plot(
                frames[n].index,
                frames[n][feat].to_numpy(),
                color=PALETTE[k],
                lw=1.8 if smooth else 0.6,
                label=n,
                zorder=3 if smooth else 2,
            )
        ax.axhline(0, color=TEXT_2, lw=0.6, zorder=1)
        ax.set_title(feat, fontsize=9.5, fontweight="normal")
        _year_ticks(ax, frames[names[0]].index)
    for ax in axes.flat[len(features) :]:
        ax.set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel(ylabel)
    handles = [plt.Line2D([], [], color=PALETTE[k], lw=2) for k in range(len(names))]
    fig.legend(handles, names, loc="upper right", ncol=len(names), frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def net_vs_linear(
    panels: Mapping[str, tuple[np.ndarray, np.ndarray]], title: str, unit: str = "bp"
) -> plt.Figure:
    """Net forecast vs the forecast of its frozen linearisation, one panel per config."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.4), squeeze=False)
    for k, (ax, (name, (net, lin))) in enumerate(zip(axes.flat, panels.items(), strict=True)):
        net, lin = np.ravel(net), np.ravel(lin)
        ax.scatter(lin, net, s=3, color=PALETTE[k], alpha=0.25, lw=0, rasterized=True)
        lo, hi = float(min(net.min(), lin.min())), float(max(net.max(), lin.max()))
        ax.plot([lo, hi], [lo, hi], color=TEXT_2, lw=0.8)
        r2 = 1 - np.var(net - lin) / np.var(net)
        same = np.mean(np.sign(net) == np.sign(lin))
        ax.set_title(f"{name}\nR² {r2:.2f}, same sign on {same:.0%} of days", fontsize=9.5)
        ax.set_xlabel(f"frozen linear model ({unit})")
        if k == 0:
            ax.set_ylabel(f"net forecast ({unit})")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
