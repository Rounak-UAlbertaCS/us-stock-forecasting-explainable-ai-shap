"""SHAP importance on unseen years, judged against features that are pure noise."""
import numpy as np
import pandas as pd
import shap

from .direction import lightgbm
from .features import NOISE, feature_names
from .validation import walk_forward


def shap_values(model, x: pd.DataFrame) -> np.ndarray:
    """One value per row and feature, for the 'up' class, in log-odds."""
    values = shap.TreeExplainer(model).shap_values(x)
    if isinstance(values, list):
        values = values[1]
    return values[..., 1] if values.ndim == 3 else values


def yearly_importance(data: pd.DataFrame, first_year: int) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Refit each year; return mean |SHAP| per test year, and the raw values with their inputs."""
    names, rows, raw, inputs = feature_names(data), {}, [], []
    for year, train, test in walk_forward(data, first_year):
        model = lightgbm().fit(data.loc[train, names], data.loc[train, "up"])
        values = shap_values(model, data.loc[test, names])
        rows[year] = np.abs(values).mean(axis=0)
        raw.append(values)
        inputs.append(data.loc[test, names])
    return pd.DataFrame(rows, index=names).T, np.vstack(raw), pd.concat(inputs)


def summarise(importance: pd.DataFrame) -> pd.DataFrame:
    """How often does each feature beat the strongest noise feature of the same year?"""
    floor = importance[NOISE].max(axis=1)
    real = importance.drop(columns=NOISE)
    table = pd.DataFrame({"mean_abs_shap": real.mean(), "times_noise_floor": real.mean() / floor.mean(),
                          "years_above_noise": real.gt(floor, axis=0).mean()})
    return table.sort_values("mean_abs_shap", ascending=False)


def rank_stability(importance: pd.DataFrame) -> float:
    """Mean Spearman correlation of the feature ranking between one year and the next."""
    ranks = importance.drop(columns=NOISE).rank(axis=1)
    return float(np.mean([ranks.iloc[i].corr(ranks.iloc[i + 1]) for i in range(len(ranks) - 1)]))
