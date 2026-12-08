"""Download daily prices from Yahoo Finance and cache them as CSV (``getSymbols`` in R)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lpdnet.config import DataConfig


def cache_path(cfg: DataConfig, cache_dir: Path) -> Path:
    symbol = cfg.symbol.replace("^", "")
    return cache_dir / f"{symbol}_{cfg.start}_{cfg.end}.csv"


def download_prices(cfg: DataConfig, cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
    """Return a DataFrame indexed by date with columns ``adjusted`` and ``volume``.

    The first call downloads from Yahoo Finance and writes a CSV snapshot; later calls read
    the snapshot so that all experiments run on identical data.
    """
    path = cache_path(cfg, cache_dir)
    if path.exists() and not refresh:
        return load_prices(path)

    import yfinance as yf  # imported lazily: only needed for the download

    raw = yf.download(
        cfg.symbol,
        start=cfg.start,
        end=cfg.end,
        auto_adjust=False,
        progress=False,
        multi_level_index=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"No data returned for {cfg.symbol}")
    df = pd.DataFrame(
        {"adjusted": raw["Adj Close"].astype(float), "volume": raw["Volume"].astype(float)}
    )
    df.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    df.index.name = "date"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df


def load_prices(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="date", parse_dates=["date"])
    return df.astype(float)
