"""Reproduce every number and figure in the README."""
import json
from pathlib import Path

import matplotlib
import matplotlib.dates
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stockcast import direction, explain, price_forecast
from stockcast.data import STOCKS, load_prices
from stockcast.features import NOISE, make_dataset

BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#b8b6ae", "#33322e"
FIRST_YEAR = 2012
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def plot_shap(table: pd.DataFrame, floor: float) -> None:
    top = table.head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.barh(top.index, top["mean_abs_shap"], color=np.where(top["years_above_noise"] >= 0.9, BLUE, GREY), height=0.7)
    ax.axvline(floor, color=ORANGE, lw=2)
    ax.text(floor, len(top) - 0.3, " strongest noise feature", color=INK, va="bottom", fontsize=10)
    ax.set_xlabel("Mean |SHAP| on unseen years (log-odds)")
    ax.set_title("SHAP ranks every feature, but none reliably beats random noise", pad=22)
    ax.tick_params(length=0)
    fig.savefig("assets/shap_vs_noise.png")
    plt.close(fig)


def plot_leak(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names = ["Shuffled split\n(leaks the future)", "Walk-forward\n(honest)", "Always predict 'up'"]
    values = [results["shuffled"]["accuracy"], results["walk_forward"]["accuracy"], results["always_up"]]
    bars = ax.barh(names[::-1], values[::-1], color=[GREY, BLUE, ORANGE], height=0.6)
    ax.bar_label(bars, [f"{v:.1%}" for v in values[::-1]], padding=5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set_xlabel("Accuracy, 5-day direction")
    ax.set_title("Same model, two ways to test it")
    ax.tick_params(length=0)
    fig.savefig("assets/leakage.png")
    plt.close(fig)


def plot_arima(frames: dict) -> None:
    frame = frames["AAPL"].iloc[-60:]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(frame["actual"], color=INK, lw=2, label="Actual")
    ax.plot(frame["arima"], color=BLUE, lw=2, label="ARIMA forecast")
    ax.plot(frame["naive"], color=ORANGE, lw=1.5, ls="--", label="Yesterday's price")
    ax.set_ylabel("USD (adjusted)")
    ax.set_title("Apple: ARIMA is almost the same line as yesterday's price")
    ax.legend(frameon=False, ncol=3)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    fig.savefig("assets/arima_vs_naive.png")
    plt.close(fig)


def main() -> None:
    Path("assets").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    prices = load_prices()

    price_table, frames = price_forecast.compare(prices)
    price_table.to_csv("results/price_forecast.csv", index=False, float_format="%.4f")
    print(price_table.round(4).to_string(index=False), "\n")
    plot_arima(frames)

    daily = make_dataset(prices, STOCKS, horizon=1)
    model_table = direction.compare_models(daily, FIRST_YEAR)
    model_table.to_csv("results/next_day_direction.csv", index=False, float_format="%.4f")
    print(model_table.round(4).to_string(index=False), "\n")

    leak = direction.shuffled_vs_walk_forward(make_dataset(prices, STOCKS, horizon=5), FIRST_YEAR)
    plot_leak(leak)

    importance, _, _ = explain.yearly_importance(daily, FIRST_YEAR)
    table = explain.summarise(importance)
    table.to_csv("results/shap_importance.csv", float_format="%.4f")
    print(table.round(4).to_string(), "\n")
    plot_shap(table, importance[NOISE].max(axis=1).mean())

    summary = {"rows": len(daily), "first_day": str(daily["date"].min().date()), "last_day": str(daily["date"].max().date()),
               "first_test_year": FIRST_YEAR, "leakage_5_day": leak, "shap_rank_stability": explain.rank_stability(importance),
               "features_above_noise_in_90pct_of_years": int((table["years_above_noise"] >= 0.9).sum()), "features": len(table)}
    Path("results/summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
