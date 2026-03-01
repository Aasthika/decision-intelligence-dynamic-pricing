import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed_data.csv")

plt.figure()
plt.plot(pd.to_datetime(df['Date']), df['sales'])
plt.title("Sales Over Time")
plt.show()

plt.figure()
plt.scatter(df['price'], df['sales'], alpha=0.5)
plt.title("Price vs Sales")
plt.xlabel("Price")
plt.ylabel("Sales")
plt.show()
