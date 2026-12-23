import numpy as np
import pandas as pd
import pytest

from stockcast.direction import lightgbm
from stockcast.explain import shap_values, summarise
from stockcast.features import NOISE, feature_names, make_dataset, make_features
from stockcast.price_forecast import rolling_arima
from stockcast.validation import monthly_bootstrap, walk_forward


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2015-01-01", "2019-12-31")
    fields = {}
    for ticker in ("AAPL", "SPY", "QQQ"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        fields |= {("Close", ticker): close, ("High", ticker): close * 1.01, ("Low", ticker): close * 0.99,
                   ("Volume", ticker): rng.integers(1e6, 2e6, len(dates)).astype(float)}
    return pd.DataFrame(fields, index=dates)


def test_features_never_use_the_future(prices):
    changed = prices.copy()
    changed.iloc[801:] *= 3
    pd.testing.assert_frame_equal(make_features(prices, "AAPL").iloc[:801], make_features(changed, "AAPL").iloc[:801])


def test_label_is_the_future_move(prices):
    data = make_dataset(prices, ["AAPL"], horizon=5)
    row = data.iloc[100]
    later = prices["Close"]["AAPL"].loc[row["label_date"]]
    assert row["up"] == int(later > prices["Close"]["AAPL"].loc[row["date"]])


@pytest.mark.parametrize("horizon", [1, 5])
def test_training_labels_are_known_before_the_test_year(prices, horizon):
    data = make_dataset(prices, ["AAPL"], horizon)
    folds = list(walk_forward(data, 2017))
    assert [year for year, _, _ in folds] == [2017, 2018, 2019]
    for _, train, test in folds:
        assert data.loc[train, "label_date"].max() < data.loc[test, "date"].min()


def test_targets_are_not_features(prices):
    names = feature_names(make_dataset(prices, ["AAPL"], 1))
    assert not {"up", "future_return", "label_date", "date"} & set(names)
    assert set(NOISE) <= set(names)


def test_arima_forecast_ignores_the_value_it_predicts():
    series = np.cumsum(np.random.default_rng(0).normal(size=200)) + 100
    changed = series.copy()
    changed[-1] += 50
    np.testing.assert_allclose(rolling_arima(series, 3), rolling_arima(changed, 3))


def test_shap_values_add_up_to_the_prediction(prices):
    data = make_dataset(prices, ["AAPL"], 1)
    x = data[feature_names(data)]
    model = lightgbm().fit(x, data["up"])
    total = shap_values(model, x).sum(axis=1)
    offset = model.predict(x, raw_score=True) - total
    assert np.ptp(offset) < 1e-6


def test_noise_floor_is_the_strongest_noise_feature():
    table = summarise(pd.DataFrame({"signal": [3.0, 1.0], "noise_1": [1.0, 2.0], "noise_2": [0.5, 0.5], "noise_3": [0.1, 0.1]}))
    assert table.loc["signal", "years_above_noise"] == 0.5


def test_bootstrap_interval_contains_the_mean():
    dates = pd.Series(pd.bdate_range("2018-01-01", periods=500))
    values = np.random.default_rng(0).integers(0, 2, 500).astype(float)
    low, high = monthly_bootstrap(dates, values)
    assert low < values.mean() < high
