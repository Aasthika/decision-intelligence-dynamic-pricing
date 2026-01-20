import pandas as pd

def preprocess_data():
    df = pd.read_csv("data/sales_data.csv")

    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    df.rename(columns={
        'Unit price': 'price',
        'Quantity': 'sales'
    }, inplace=True)

    df['sales_lag_1'] = df['sales'].shift(1)
    df['sales_lag_7'] = df['sales'].shift(7)
    df['rolling_7_sales'] = df['sales'].rolling(7).mean()

    df['day_of_week'] = df['Date'].dt.dayofweek

    df.dropna(inplace=True)

    df.to_csv("data/processed_data.csv", index=False)
    return df

if __name__ == "__main__":
    preprocess_data()
