"""Time-ordered validation and honest uncertainty."""
from collections.abc import Iterator

import numpy as np
import pandas as pd


def walk_forward(data: pd.DataFrame, first_year: int) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (year, train rows, test rows). Training labels must be known before the test year starts."""
    for year in range(first_year, int(data["date"].dt.year.max()) + 1):
        start = pd.Timestamp(year, 1, 1)
        train = np.flatnonzero(data["label_date"] < start)
        test = np.flatnonzero(data["date"].dt.year == year)
        if len(test):
            yield year, train, test


def monthly_bootstrap(dates: pd.Series, values: np.ndarray, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for a mean, resampling whole months because neighbouring days are not independent."""
    groups = pd.DataFrame({"month": pd.to_datetime(dates).dt.to_period("M").to_numpy(), "value": values})
    totals = groups.groupby("month")["value"].agg(["sum", "count"]).to_numpy(float)
    picks = np.random.default_rng(seed).integers(0, len(totals), (draws, len(totals)))
    sampled = totals[picks].sum(axis=1)
    low, high = np.percentile(sampled[:, 0] / sampled[:, 1], [2.5, 97.5])
    return float(low), float(high)
