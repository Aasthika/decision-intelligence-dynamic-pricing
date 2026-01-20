import pandas as pd
import numpy as np
import statsmodels.api as sm


def price_elasticity():
    df = pd.read_csv("data/processed_data.csv")

    df['log_sales'] = np.log(df['sales'])
    df['log_price'] = np.log(df['price'])

    X = sm.add_constant(df['log_price'])
    y = df['log_sales']

    model = sm.OLS(y, X).fit()
    elasticity = model.params['log_price']

    print("Price Elasticity:", elasticity)

    # 🔹 Interpretation logic
    if elasticity < -1:
        interpretation = "Highly elastic: customers are very price sensitive"
    elif -1 <= elasticity < 0:
        interpretation = "Moderately elastic: controlled price changes possible"
    else:
        interpretation = "Unexpected behavior – needs investigation"

    print("Interpretation:", interpretation)

    return elasticity


if __name__ == "__main__":
    price_elasticity()
