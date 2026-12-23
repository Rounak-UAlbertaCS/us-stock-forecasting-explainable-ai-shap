# US Stock Forecasting: does SHAP find signal, or just rank noise?

Forecasts of Apple, Microsoft and IBM with ARIMA and machine learning, tested the strict way: every prediction is made
only with data that existed at the time. **SHAP values are then compared with random-noise features**, which shows whether
an "important" feature carries information at all.

![SHAP importance against random noise](assets/shap_vs_noise.png)

*Three random columns were added to the 24 real features. The orange line is the strongest of them. No real feature beats
it in at least 90% of the test years.*

## Results

Daily prices from January 2005 to November 2026. Direction models are retrained every year and tested on 2012–2026.

### 1. Next-day direction: no model beats "always up"

| Model | Accuracy | 95% interval | AUC |
|---|---|---|---|
| **Always predict "up"** | **52.6%** | 51.3–53.7 | 0.500 |
| LightGBM | 51.5% | 50.7–52.4 | 0.508 |
| Random Forest | 51.1% | 50.1–52.1 | 0.504 |
| Logistic regression | 50.9% | 49.8–52.1 | 0.495 |

### 2. A shuffled test split creates a false success

![Shuffled split against walk-forward test](assets/leakage.png)

The same Random Forest, predicting the direction over 5 days, scores 62.9% with a shuffled split and 53.5% with a
walk-forward test. Neighbouring days share most of their 5-day window, so shuffling leaks the answer into the training set.

### 3. ARIMA has an R² of 0.99 and still adds nothing

![ARIMA against yesterday's price](assets/arima_vs_naive.png)

One-day forecasts over the last 500 trading days:

| Stock | ARIMA(5,1,0) RMSE | Yesterday's price RMSE | ARIMA R² | Is ARIMA better? |
|---|---|---|---|---|
| AAPL | 4.55 | **4.52** | 0.990 | No significant difference |
| MSFT | 8.10 | **8.03** | 0.976 | No, worse |
| IBM | 6.71 | **6.64** | 0.938 | No, worse |

## How it works

1. **Features that cannot see the future.** Returns, volatility, moving averages, RSI, MACD, volume and market moves
   (SPY, QQQ). A test changes future prices and checks that past features stay the same.
2. **Walk-forward testing.** Train on all years before the test year, predict that year, move on. Training rows whose
   label reaches into the test year are removed.
3. **Honest intervals.** The bootstrap resamples whole months, because stocks move together and days are not independent.
4. **A noise floor for SHAP.** Random columns go through the same training. A real feature counts only if its mean |SHAP|
   on unseen data beats the strongest random column in almost every year.

## What I learned

- **SHAP explains the model, not the market.** The feature ranking is similar from year to year (rank correlation 0.80),
  so it looks trustworthy. Yet none of the 24 features reliably beats noise.
- **R² is misleading for prices.** Repeating yesterday's price already gives 0.99 for Apple. A forecast needs a naive baseline
  beside it.
- **The test design matters more than the model.** Changing the split moved accuracy by 9 points. Changing the model moved it by
  less than 1.

## Run it

```bash
pip install -r requirements.txt
python run_all.py        # downloads prices, then writes every number and figure above (about 3 minutes)
python -m pytest
```

Prices come from Yahoo Finance through `yfinance` and are not stored here. Yahoo adjusts past prices, so your numbers can
differ slightly.

| File | Content |
|---|---|
| `stockcast/features.py` | Features, noise columns and labels |
| `stockcast/validation.py` | Walk-forward splits and the month bootstrap |
| `stockcast/price_forecast.py` | ARIMA against the naive forecast |
| `stockcast/direction.py` | Direction models and the leakage experiment |
| `stockcast/explain.py` | SHAP against the noise floor |

## Status of this code

Written from scratch in 2026 on public data. I first worked on stock forecasting in 2020; no code or data from that work is
included. For learning, not investment advice.
