import streamlit as st
import pandas as pd
from src.optimization import optimize_price
from src.elasticity import price_elasticity

st.set_page_config(layout="wide")

st.title("📊 Decision Intelligence: Dynamic Pricing")

# Get outputs
best_price, prices, revenues, exp_rev, worst_rev, best_rev = optimize_price()
elasticity = price_elasticity()

# KPI section
col1, col2, col3 = st.columns(3)
col1.metric("Optimal Price", round(best_price, 2))
col2.metric("Expected Revenue", round(exp_rev, 2))
col3.metric("Price Elasticity", round(elasticity, 2))

# Revenue curve
st.subheader("Revenue vs Price")
df_plot = pd.DataFrame({
    "Price": prices,
    "Revenue": revenues
})
st.line_chart(df_plot.set_index("Price"))

# Business insight
st.subheader("Risk & Business Insight")
st.write(f"""
• Worst-case revenue: {round(worst_rev,2)}  
• Best-case revenue: {round(best_rev,2)}  

📌 The recommended price balances revenue maximization with demand sensitivity and risk.
""")
