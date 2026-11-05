import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def generate_retail_sales_data(days=365):
    dates = pd.date_range(start='2025-01-01', periods=days, freq='D')
    np.random.seed(42)
    
    # Base trend + weekly seasonality + noise
    trend = np.linspace(500, 800, days)
    seasonality = 150 * np.sin(2 * np.pi * dates.dayofweek / 7)
    promotions = np.random.choice([0, 1], size=days, p=[0.85, 0.15])
    promo_boost = promotions * 250
    noise = np.random.normal(0, 30, days)
    
    sales = trend + seasonality + promo_boost + noise
    
    df = pd.DataFrame({
        'date': dates,
        'sales': np.round(sales, 2),
        'promo': promotions,
        'day_of_week': dates.dayofweek,
        'month': dates.month,
        'is_weekend': (dates.dayofweek >= 5).astype(int)
    })
    
    # Lag features
    df['lag_1'] = df['sales'].shift(1)
    df['lag_7'] = df['sales'].shift(7)
    df['rolling_mean_7'] = df['sales'].shift(1).rolling(window=7).mean()
    
    df = df.dropna().reset_index(drop=True)
    return df

def run_forecast():
    print("[*] Generating retail time-series dataset...")
    df = generate_retail_sales_data(365)
    
    features = ['promo', 'day_of_week', 'month', 'is_weekend', 'lag_1', 'lag_7', 'rolling_mean_7']
    X = df[features]
    y = df['sales']
    
    # Train-test split preserving time order
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"[*] Training models on {len(X_train)} samples, testing on {len(X_test)} samples...")
    
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    y_pred_ridge = ridge.predict(X_test)
    
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    
    print("\n=== Model Comparison Results ===")
    print(f"Ridge Regression  -> MAE: {mean_absolute_error(y_test, y_pred_ridge):.2f} | RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_ridge)):.2f} | R²: {r2_score(y_test, y_pred_ridge):.4f}")
    print(f"Random Forest     -> MAE: {mean_absolute_error(y_test, y_pred_rf):.2f} | RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_rf)):.2f} | R²: {r2_score(y_test, y_pred_rf):.4f}")
    
    os.makedirs('outputs', exist_ok=True)
    df.to_csv('outputs/retail_sales_data.csv', index=False)
    print("\n[SUCCESS] Forecasting pipeline completed successfully!")

if __name__ == '__main__':
    run_forecast()
