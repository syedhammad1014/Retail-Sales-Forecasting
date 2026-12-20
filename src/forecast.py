"""Retail sales forecasting: Gradient Boosting with lag/calendar features.

Generates 3 years of daily sales (trend + weekly/yearly seasonality + noise),
backtests on the last 90 days, forecasts the next 90 days, and writes
metrics.json + forecast.png from the actual run.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(7)


def make_sales(days: int = 365 * 3) -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    t = np.arange(days)
    trend = 1000 + 0.9 * t
    weekly = 180 * np.sin(2 * np.pi * dates.day_of_week / 7) + np.where(dates.day_of_week >= 5, 260, 0)
    yearly = 320 * np.sin(2 * np.pi * (dates.day_of_year - 30) / 365)
    promo = np.where(RNG.random(days) < 0.06, RNG.normal(420, 90, days), 0)
    sales = np.asarray(trend + weekly + yearly + promo + RNG.normal(0, 85, days), dtype=float)
    return pd.DataFrame({"date": dates, "sales": sales.clip(200).round(2)})


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dayofweek"] = out["date"].dt.day_of_week
    out["month"] = out["date"].dt.month
    out["dayofyear"] = out["date"].dt.day_of_year
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["time_index"] = np.arange(len(out))
    for lag in (1, 7, 14, 28):
        out[f"lag_{lag}"] = out["sales"].shift(lag)
    out["rolling_mean_7"] = out["sales"].shift(1).rolling(7).mean()
    out["rolling_mean_28"] = out["sales"].shift(1).rolling(28).mean()
    return out.dropna().reset_index(drop=True)


FEATURES = ["dayofweek", "month", "dayofyear", "is_weekend", "time_index",
            "lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]


def main() -> None:
    raw = make_sales()
    raw.to_csv(ROOT / "retail_sales.csv", index=False)
    data = add_features(raw)
    horizon = 90
    train, test = data.iloc[:-horizon], data.iloc[-horizon:]

    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_depth=4, random_state=7)
    model.fit(train[FEATURES], train["sales"])
    pred = model.predict(test[FEATURES])

    mae = mean_absolute_error(test["sales"], pred)
    rmse = mean_squared_error(test["sales"], pred) ** 0.5
    mape = float(np.mean(np.abs((test["sales"] - pred) / test["sales"])) * 100)

    # Recursive 90-day forecast beyond the data.
    history = raw.copy()
    future_rows = []
    for step in range(1, horizon + 1):
        next_date = history["date"].iloc[-1] + pd.Timedelta(days=1)
        frame = add_features(pd.concat(
            [history, pd.DataFrame({"date": [next_date], "sales": [np.nan]})],
            ignore_index=True))
        row = frame.iloc[[-1]].copy()
        row["time_index"] = len(raw) + step
        value = float(model.predict(row[FEATURES])[0])
        future_rows.append({"date": next_date, "forecast": round(value, 2)})
        history = pd.concat([history, pd.DataFrame(
            {"date": [next_date], "sales": [value]})], ignore_index=True)
    future = pd.DataFrame(future_rows)
    future.to_csv(ROOT / "forecast_next_90_days.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(raw["date"].iloc[-365:], raw["sales"].iloc[-365:],
            label="Actual sales", color="#2563eb", lw=1.2)
    ax.plot(test["date"], pred, label="Backtest prediction (last 90 days)",
            color="#f59e0b", lw=1.4)
    ax.plot(future["date"], future["forecast"], label="Forecast (next 90 days)",
            color="#0e9f6e", lw=1.6)
    ax.set_title("Retail Sales — Actual, Backtest and 90-Day Forecast")
    ax.set_ylabel("Daily sales ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "forecast.png", dpi=150)

    output = {
        "model": "HistGradientBoostingRegressor with lag/calendar features",
        "data_days": len(raw), "backtest_days": horizon,
        "backtest": {"MAE": round(float(mae), 2), "RMSE": round(float(rmse), 2),
                     "MAPE_percent": round(mape, 2)},
        "forecast_next_90_days": {
            "mean_daily_sales": round(float(future["forecast"].mean()), 2),
            "total": round(float(future["forecast"].sum()), 2),
            "first_day": str(future["date"].iloc[0].date()),
            "last_day": str(future["date"].iloc[-1].date())},
    }
    (ROOT / "metrics.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
