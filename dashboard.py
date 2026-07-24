"""
dashboard.py
------------
Interactive Streamlit dashboard: shows price history, engineered
features, and the model's latest prediction.

Run:
    streamlit run dashboard.py
"""

import streamlit as st

from pipeline.db import load_prices
from pipeline.features import build_features
from pipeline.train_model import MODEL_PATH

st.set_page_config(page_title="Crypto Price Pipeline", layout="wide")
st.title("📈 Crypto Market Data Pipeline")

coin_id = st.sidebar.text_input("CoinGecko coin id", value="bitcoin")

rows = load_prices(coin_id)
if not rows:
    st.warning(
        f"No data found for '{coin_id}'. Run "
        f"`python -m pipeline.fetch_data --coin {coin_id}` first."
    )
    st.stop()

df = build_features(rows)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"{coin_id.title()} price history")
    st.line_chart(df.set_index("date")[["price_usd", "ma_7", "ma_30"]])

    st.subheader("Volatility (7-day rolling std of daily returns)")
    st.line_chart(df.set_index("date")[["volatility_7"]])

with col2:
    st.subheader("Latest prediction")
    if MODEL_PATH.exists():
        import joblib

        bundle = joblib.load(MODEL_PATH)
        model, features = bundle["model"], bundle["features"]
        latest = df.iloc[[-1]][features]
        proba_up = model.predict_proba(latest)[0][1]
        direction = "⬆️ UP" if proba_up >= 0.5 else "⬇️ DOWN"
        st.metric("Predicted next-day direction", direction, f"{proba_up:.1%} confidence")
    else:
        st.info("No trained model yet. Run `python -m pipeline.train_model` first.")

    st.subheader("Latest data snapshot")
    st.dataframe(df.tail(10)[["date", "price_usd", "return_1d"]])

st.caption("Data source: CoinGecko public API. Educational project — not financial advice.")
