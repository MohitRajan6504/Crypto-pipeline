"""
pipeline/predict.py
--------------------
Loads the trained model and prints today's prediction for tomorrow's
price direction, using the most recent row of engineered features.

Run:
    python -m pipeline.predict --coin bitcoin
"""

import argparse

import joblib

from pipeline.db import load_prices
from pipeline.features import build_features
from pipeline.train_model import MODEL_PATH


def predict_latest(coin_id: str):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No trained model found. Run `python -m pipeline.train_model` first."
        )

    bundle = joblib.load(MODEL_PATH)
    model, features = bundle["model"], bundle["features"]

    rows = load_prices(coin_id)
    df = build_features(rows)
    if df.empty:
        raise ValueError("Not enough data to build features for a prediction.")

    latest = df.iloc[[-1]][features]
    proba_up = model.predict_proba(latest)[0][1]
    direction = "UP" if proba_up >= 0.5 else "DOWN"

    print(f"Latest date in data: {df.iloc[-1]['date'].date()}")
    print(f"Predicted next-day direction for {coin_id}: {direction}")
    print(f"Model confidence (probability of UP): {proba_up:.2%}")
    return direction, proba_up


def main():
    parser = argparse.ArgumentParser(description="Predict tomorrow's price direction.")
    parser.add_argument("--coin", default="bitcoin")
    args = parser.parse_args()
    predict_latest(args.coin)


if __name__ == "__main__":
    main()
