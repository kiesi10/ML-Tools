"""Download (or load the cached snapshot of) daily S&P 500 prices and volumes."""

from lpdnet.data.download import cache_path, download_prices
from lpdnet.pipeline import parse_config


def main() -> None:
    cfg = parse_config(__doc__)
    prices = download_prices(cfg.data, cfg.cache_dir)
    print(
        f"{cfg.data.symbol}: {len(prices)} rows, {prices.index.min().date()} .. "
        f"{prices.index.max().date()}  ->  {cache_path(cfg.data, cfg.cache_dir)}"
    )


if __name__ == "__main__":
    main()
