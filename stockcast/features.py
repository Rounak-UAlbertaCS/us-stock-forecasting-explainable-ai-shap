"""Features for day t that use only prices up to the close of day t."""
import numpy as np
import pandas as pd

NOISE = ["noise_1", "noise_2", "noise_3"]


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 * gain / (gain + loss)


def make_features(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    close, volume = prices["Close"][ticker], prices["Volume"][ticker]
    returns = close.pct_change()
    x = pd.DataFrame(index=prices.index)

    for lag in range(5):
        x[f"return_lag_{lag}"] = returns.shift(lag)
    x["return_20d"] = close.pct_change(20)
    for window in (5, 20):
        x[f"volatility_{window}d"] = returns.rolling(window).std()
    for window in (5, 20, 50, 200):
        x[f"price_vs_ma{window}"] = close / close.rolling(window).mean() - 1
    x["rsi_14"] = rsi(close)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    x["macd"] = macd / close
    x["macd_signal_gap"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    x["bollinger_position"] = (close - close.rolling(20).mean()) / (2 * close.rolling(20).std())
    x["day_range"] = (prices["High"][ticker] - prices["Low"][ticker]) / close
    x["volume_vs_20d"] = volume / volume.rolling(20).mean() - 1

    for index in ("SPY", "QQQ"):
        market = prices["Close"][index]
        x[f"{index}_return"] = market.pct_change()
        x[f"{index}_return_5d"] = market.pct_change(5)
    x["SPY_volatility_20d"] = prices["Close"]["SPY"].pct_change().rolling(20).std()
    x["weekday"] = x.index.day_of_week
    return x


def make_dataset(prices: pd.DataFrame, tickers: list[str], horizon: int, seed: int = 0) -> pd.DataFrame:
    """Stack all stocks. `up` is 1 when the close `horizon` days later is higher than today's close."""
    rng = np.random.default_rng(seed)
    parts = []
    for ticker in tickers:
        close = prices["Close"][ticker]
        part = make_features(prices, ticker)
        for name in NOISE:  # carries no information: the yardstick for SHAP importance
            part[name] = rng.normal(size=len(part))
        part["future_return"] = close.shift(-horizon) / close - 1
        part["label_date"] = part.index.to_series().shift(-horizon)
        part["ticker"] = ticker
        parts.append(part.dropna())
    data = pd.concat(parts).rename_axis("date").reset_index().sort_values(["date", "ticker"], ignore_index=True)
    data["up"] = (data["future_return"] > 0).astype(int)
    return data


def feature_names(data: pd.DataFrame) -> list[str]:
    return [c for c in data.columns if c not in ("date", "ticker", "future_return", "label_date", "up")]
