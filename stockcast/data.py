"""Download daily prices once and keep them in a local cache."""
from pathlib import Path

import pandas as pd

STOCKS = ["AAPL", "MSFT", "IBM"]
MARKET = ["SPY", "QQQ"]
START, END = "2005-01-01", "2026-12-01"
CACHE = Path("data/prices.csv")


def load_prices(cache: Path = CACHE) -> pd.DataFrame:
    """Return adjusted prices with two column levels: field (Close, High, ...) and ticker."""
    if cache.exists():
        return pd.read_csv(cache, header=[0, 1], index_col=0, parse_dates=True)

    import yfinance as yf

    prices = yf.download(STOCKS + MARKET, start=START, end=END, auto_adjust=True, progress=False, threads=False)
    missing = [t for t in STOCKS + MARKET if prices["Close"][t].isna().all()]
    if missing:
        raise RuntimeError(f"Download failed for {missing}; run again.")
    prices = prices.dropna()
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache)
    return prices
