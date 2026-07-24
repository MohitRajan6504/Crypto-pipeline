"""
pipeline/train_model.py
------------------------
Trains a classifier to predict whether the coin's price will go up the
next day, using time-ordered train/test split (never shuffle time series!).
Saves the trained model to models/model.joblib.

Run:
    python -m pipeline.train_model --coin bitcoin
"""

import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from pipeline.db import load_prices
from pipeline.features import FEATURE_COLUMNS, TARGET_COLUMN, build_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


def train(coin_id: str, test_size: float = 0.2):
    rows = load_prices(coin_id)
    if len(rows) < 60:
        raise ValueError(
            f"Not enough data for '{coin_id}' ({len(rows)} rows). "
            "Run fetch_data.py with a larger --days value first."
        )

    df = build_features(rows)

    # Time-ordered split: train on the past, test on the most recent slice.
    # Shuffling would leak future information into training and inflate
    # accuracy in a way that would not hold up in production.
    split_idx = int(len(df) * (1 - test_size))
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    model = RandomForestClassifier(
        n_estimators=200, max_depth=5, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"Test accuracy: {acc:.3f}")
    print(classification_report(y_test, preds, target_names=["down/flat", "up"]))

    # Baseline for comparison: always predicting the majority class.
    baseline_acc = max(y_test.mean(), 1 - y_test.mean())
    print(f"Naive baseline accuracy (always predict majority class): {baseline_acc:.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "coin_id": coin_id, "features": FEATURE_COLUMNS}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Train the next-day price direction model.")
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    train(args.coin, args.test_size)


if __name__ == "__main__":
    main()
