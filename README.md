![Project Poster](poster.jpg)

# Retail Sales Forecasting

Daily retail sales forecasting with gradient boosting over lag and calendar
features, backtested on a held-out 90-day window, with a recursive 90-day
future forecast.

Built by **Syed Hammad Ali** — Artificial Intelligence Engineer
([LinkedIn](https://www.linkedin.com/in/syed-hammad-ali-shah-620286417))

## Data
3 years (1,095 days) of seeded synthetic daily sales generated in
`src/forecast.py`: upward trend + weekly seasonality (weekend uplift) +
yearly seasonality + promotions + noise. Saved to `retail_sales.csv`.

## Method
`HistGradientBoostingRegressor` with features: day of week, month, day of
year, weekend flag, time index, lags (1/7/14/28 days) and rolling means
(7/28 days). Backtest = train on all but the last 90 days, predict those
90 days. Future forecast is recursive (each predicted day feeds the lags).

## Results (actual run)

| Metric | Value |
|---|---|
| Backtest MAE | 92.62 |
| Backtest RMSE | 143.92 |
| Backtest MAPE | **4.93%** |
| Forecast mean daily sales (next 90 days) | 2,000.79 |
| Forecast total (next 90 days) | 180,071.50 |

![Forecast chart](forecast.png)

Machine-readable results: [`metrics.json`](metrics.json) ·
Daily forecast: [`forecast_next_90_days.csv`](forecast_next_90_days.csv)

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/forecast.py
```

## Tech stack
Python · Scikit-learn · Pandas · NumPy · Matplotlib

## License
MIT
