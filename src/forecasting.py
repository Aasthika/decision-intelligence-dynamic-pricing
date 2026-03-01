import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib


def train_forecast_model():
    # 🔹 Load processed data
    df = pd.read_csv("data/processed_data.csv")

    # 🔹 Feature list (MUST match optimization.py)
    features = [
        'price',
        'sales_lag_1',
        'sales_lag_7',
        'rolling_7_sales',
        'day_of_week'
    ]

    X = df[features]
    y = df['sales']

    # 🔹 Time-aware split (no shuffle for time series)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # 🔹 Train model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    # 🔹 Predictions
    preds = model.predict(X_test)

    # ✅ FIX: compute RMSE safely (works in all sklearn versions)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    # 🔹 Baseline comparison (lag-1 naive forecast)
    baseline_preds = X_test['sales_lag_1']
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_preds))

    # 🔹 Save model
    joblib.dump(model, "data/demand_model.pkl")

    # 🔹 Print metrics
    print("✅ Baseline RMSE:", round(baseline_rmse, 3))
    print("✅ ML RMSE:", round(rmse, 3))

    if rmse < baseline_rmse:
        print("🎯 Model beats baseline — GOOD")
    else:
        print("⚠️ Model worse than baseline — investigate")


if __name__ == "__main__":
    train_forecast_model()