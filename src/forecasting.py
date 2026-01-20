import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib


def train_forecast_model():
    df = pd.read_csv("data/processed_data.csv")

    features = [
        'price',
        'sales_lag_1',
        'sales_lag_7',
        'rolling_7_sales',
        'day_of_week'
    ]

    X = df[features]
    y = df['sales']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # 🔹 Train ML model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # 🔹 ML RMSE (sklearn 1.6+ compatible)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    # 🔹 Baseline model: yesterday's sales
    baseline_preds = X_test['sales_lag_1']
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_preds))

    # 🔹 Save model
    joblib.dump(model, "data/demand_model.pkl")

    # 🔹 Results
    print("Baseline RMSE:", baseline_rmse)
    print("ML RMSE:", rmse)


if __name__ == "__main__":
    train_forecast_model()
