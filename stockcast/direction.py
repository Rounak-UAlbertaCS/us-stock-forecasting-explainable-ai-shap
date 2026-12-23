"""Will the price be higher after `horizon` days? Models, walk-forward scores and the shuffled-split trap."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import feature_names
from .validation import monthly_bootstrap, walk_forward


def lightgbm(seed: int = 0) -> LGBMClassifier:
    return LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.7, random_state=seed, n_jobs=4, verbose=-1)


def models() -> dict:
    return {
        "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": lambda: RandomForestClassifier(200, min_samples_leaf=50, max_features=0.4, n_jobs=4, random_state=0),
        "LightGBM": lightgbm,
    }


def walk_forward_probability(data: pd.DataFrame, build, first_year: int) -> pd.Series:
    names, parts = feature_names(data), []
    for _, train, test in walk_forward(data, first_year):
        model = build().fit(data.loc[train, names], data.loc[train, "up"])
        parts.append(pd.Series(model.predict_proba(data.loc[test, names])[:, 1], index=test))
    return pd.concat(parts)


def score(data: pd.DataFrame, probability: pd.Series) -> dict:
    rows = data.loc[probability.index]
    hit = ((probability > 0.5).astype(int) == rows["up"]).to_numpy(float)
    low, high = monthly_bootstrap(rows["date"], hit)
    return {"accuracy": hit.mean(), "ci_low": low, "ci_high": high, "auc": roc_auc_score(rows["up"], probability)}


def compare_models(data: pd.DataFrame, first_year: int) -> pd.DataFrame:
    table = [{"model": name, **score(data, walk_forward_probability(data, build, first_year))} for name, build in models().items()]
    up = data.loc[data["date"].dt.year >= first_year]
    low, high = monthly_bootstrap(up["date"], up["up"].to_numpy(float))
    table.insert(0, {"model": "Baseline: always up", "accuracy": up["up"].mean(), "ci_low": low, "ci_high": high, "auc": 0.5})
    return pd.DataFrame(table)


def shuffled_vs_walk_forward(data: pd.DataFrame, first_year: int) -> dict:
    """The same flexible model scored twice: random 80/20 split, then strictly forward in time."""
    names = feature_names(data)

    def build():
        return RandomForestClassifier(200, min_samples_leaf=2, max_features=0.4, n_jobs=4, random_state=0)

    train, test = train_test_split(np.arange(len(data)), test_size=0.2, random_state=0, shuffle=True)
    model = build().fit(data.loc[train, names], data.loc[train, "up"])
    shuffled = pd.Series(model.predict_proba(data.loc[test, names])[:, 1], index=test)
    forward = walk_forward_probability(data, build, first_year)
    return {"shuffled": score(data, shuffled), "walk_forward": score(data, forward),
            "always_up": float(data.loc[data["date"].dt.year >= first_year, "up"].mean())}
