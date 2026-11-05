# Retail Sales Forecasting

A machine learning and time-series regression solution for predicting retail demand, inventory optimization, and sales volume.

## Problem Statement
Accurately predicting retail sales helps businesses minimize stockouts, reduce inventory carrying costs, and optimize staffing schedules. This project builds a multi-featured time-series regression pipeline combining historical trend analysis with seasonal lag factors.

## Features Engineered
- **Temporal Features:** Day of week, month, quarter, weekend indicators, and holiday proximity.
- **Lag Variables:** Historical sales at $t-1$, $t-7$, and $t-30$ days.
- **Rolling Windows:** 7-day and 30-day rolling moving averages and standard deviations.
- **Promotional Effects:** Promotional discount flag and store size interaction terms.

## Models Evaluated
1. **Linear Regression (Baseline):** Fast, interpretable benchmark.
2. **Ridge & Lasso Regression:** Regularized linear models preventing overfitting on correlated lag features.
3. **Random Forest Regressor:** Captures non-linear promotional spikes and seasonal interactions.

## Installation & Running
```bash
git clone https://github.com/syedhammad1014/Retail-Sales-Forecasting.git
cd Retail-Sales-Forecasting
pip install -r requirements.txt
python forecast.py
```

## Technologies
- **Python 3.10+**
- **Scikit-learn**
- **Pandas & NumPy**
- **Matplotlib**
