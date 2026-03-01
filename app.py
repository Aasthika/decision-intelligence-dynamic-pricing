import streamlit as st
import pandas as pd
from src.optimization import optimize_price
from src.elasticity import price_elasticity

st.set_page_config(layout="wide")
st.title("📊 Decision Intelligence: Dynamic Pricing")

best_price, prices, revenues, exp_rev, worst_rev, best_rev = optimize_price()
elasticity = price_elasticity()

col1, col2, col3 = st.columns(3)
col1.metric("Optimal Price", round(best_price, 2))
col2.metric("Expected Revenue", round(exp_rev, 2))
col3.metric("Price Elasticity", round(elasticity, 2))

df_plot = pd.DataFrame({
    "Price": prices,
    "Revenue": revenues
})

st.subheader("Revenue vs Price")
st.line_chart(df_plot.set_index("Price"))

st.subheader("Risk Insight")
st.write(f"""
• Worst-case revenue: {round(worst_rev,2)}  
• Best-case revenue: {round(best_rev,2)} 
📌 Recommendation balances revenue maximization with demand sensitivity.
""")
