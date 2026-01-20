import pandas as pd
import matplotlib.pyplot as plt

# Load processed data
df = pd.read_csv("data/processed_data.csv")

# 1. Sales trend over time
plt.figure(figsize=(8,4))
plt.plot(pd.to_datetime(df['Date']), df['sales'])
plt.title("Sales Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

# 2. Price vs Sales relationship
plt.figure(figsize=(6,4))
plt.scatter(df['price'], df['sales'], alpha=0.5)
plt.title("Price vs Sales")
plt.xlabel("Price")
plt.ylabel("Sales")
plt.show()
