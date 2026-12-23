"""One-day-ahead price forecasts: ARIMA against 'tomorrow equals today'."""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from .data import STOCKS
from .validation import monthly_bootstrap


def rolling_arima(close: np.ndarray, test_days: int, order=(5, 1, 0), refit_every: int = 1) -> np.ndarray:
    """Forecast each of the last `test_days` prices from the prices before it."""
    split = len(close) - test_days
    forecasts, model = [], None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(test_days):
            if i % refit_every == 0:
                model = ARIMA(close[: split + i], order=order).fit()
            else:
                model = model.append(close[split + i - 1 : split + i], refit=False)
            forecasts.append(model.forecast(1)[0])
    return np.array(forecasts)


def _one_stock(args) -> tuple[dict, pd.DataFrame]:
    ticker, close, test_days, history = args
    close = close.iloc[-(test_days + history):]
    actual, naive = close.to_numpy()[-test_days:], close.to_numpy()[-test_days - 1 : -1]
    arima = rolling_arima(close.to_numpy(), test_days)
    gain = (naive - actual) ** 2 - (arima - actual) ** 2  # above zero when ARIMA is better
    low, high = monthly_bootstrap(close.index[-test_days:].to_series(), gain)
    row = {
        "ticker": ticker,
        "rmse_arima": np.sqrt(np.mean((arima - actual) ** 2)),
        "rmse_naive": np.sqrt(np.mean((naive - actual) ** 2)),
        "bias_arima": np.mean(arima - actual),
        "r2_arima": 1 - np.sum((arima - actual) ** 2) / np.sum((actual - actual.mean()) ** 2),
        "r2_naive": 1 - np.sum((naive - actual) ** 2) / np.sum((actual - actual.mean()) ** 2),
        "arima_better": "yes" if low > 0 else "no" if high < 0 else "not significant",
    }
    return row, pd.DataFrame({"actual": actual, "arima": arima, "naive": naive}, index=close.index[-test_days:])


def compare(prices: pd.DataFrame, test_days: int = 500, history: int = 750) -> tuple[pd.DataFrame, dict]:
    jobs = [(t, prices["Close"][t], test_days, history) for t in STOCKS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        out = list(pool.map(_one_stock, jobs))
    return pd.DataFrame([row for row, _ in out]), {row["ticker"]: frame for row, frame in out}
