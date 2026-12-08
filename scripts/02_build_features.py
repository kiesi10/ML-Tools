"""Build the feature matrix, split it chronologically and plot the data overview."""

import numpy as np
import pandas as pd

from lpdnet import plotting
from lpdnet.data.download import download_prices
from lpdnet.data.features import build_features, clean_prices
from lpdnet.data.splits import split_by_date
from lpdnet.pipeline import parse_config, write_json


def main() -> None:
    cfg = parse_config(__doc__)
    prices = download_prices(cfg.data, cfg.cache_dir)
    frame, garch_params = build_features(prices, cfg.features, cfg.data.train_end)
    ds = split_by_date(frame, cfg.data.train_end, cfg.data.val_end)

    frame.to_csv(cfg.out("artifacts") / "features.csv")
    summary = pd.DataFrame(
        {
            s: {
                "start": ds[s].dates.min().date(),
                "end": ds[s].dates.max().date(),
                "days": len(ds[s].y),
                "cum_log_return": round(float(ds[s].y.sum()), 4),
                "ann_vol": round(float(ds[s].y.std() * np.sqrt(252)), 4),
            }
            for s in ("train", "val", "test")
        }
    ).T
    summary.to_csv(cfg.out("tables") / "data_splits.csv")
    write_json(cfg.out("artifacts") / "garch_params.json", garch_params.to_dict())
    write_json(cfg.out("artifacts") / "config_resolved.json", cfg.to_dict())
    print(summary.to_string())
    print(f"{len(ds.feature_names)} features: {ds.feature_names}")
    print("GARCH params (percent returns):", garch_params.round(4).to_dict())

    clean = clean_prices(prices)
    r = np.log(clean["adjusted"]).diff().dropna()
    lv = np.log(clean["volume"]).loc[r.index]
    split = pd.Series(
        np.select(
            [r.index <= cfg.data.train_end, r.index <= cfg.data.val_end], ["train", "val"], "test"
        ),
        index=r.index,
    )
    fig = plotting.split_overview(r, lv, split)
    plotting.save(fig, cfg.out("figures") / "data_split_overview.png")


if __name__ == "__main__":
    main()
