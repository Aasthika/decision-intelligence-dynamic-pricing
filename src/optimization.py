import pandas as pd
import numpy as np
import joblib

def optimize_price():
    df = pd.read_csv("data/processed_data.csv")
    model = joblib.load("data/demand_model.pkl")

    base_row = df.iloc[-1]

    prices = np.linspace(df['price'].min(), df['price'].max(), 20)
    revenues = []

    for p in prices:
        X = [[
            p,
            base_row['sales_lag_1'],
            base_row['sales_lag_7'],
            base_row['rolling_7_sales'],
            base_row['day_of_week']
        ]]
        demand = model.predict(X)[0]
        revenues.append(p * demand)

    revenues = np.array(revenues)

    best_price = prices[np.argmax(revenues)]
    expected_revenue = revenues.max()
    worst_case = np.percentile(revenues, 25)
    best_case = np.percentile(revenues, 75)

    return best_price, prices, revenues, expected_revenue, worst_case, best_case

if __name__ == "__main__":
    print(optimize_price())
