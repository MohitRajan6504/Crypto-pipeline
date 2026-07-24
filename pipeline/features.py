"""
pipeline/features.py
---------------------
Turns raw daily price rows into a feature table suitable for ML:
returns, moving averages, volatility, and the next-day direction label.
"""

import pandas as pd


def build_features(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Daily return
    df["return_1d"] = df["price_usd"].pct_change()

    # Rolling features
    df["ma_7"] = df["price_usd"].rolling(7).mean()
    df["ma_30"] = df["price_usd"].rolling(30).mean()
    df["volatility_7"] = df["return_1d"].rolling(7).std()
    df["volume_change_1d"] = df["volume"].pct_change()

    # Momentum: price relative to its own moving average
    df["price_vs_ma7"] = (df["price_usd"] - df["ma_7"]) / df["ma_7"]
    df["price_vs_ma30"] = (df["price_usd"] - df["ma_30"]) / df["ma_30"]

    # Label: did price go UP the following day? (1 = up, 0 = down/flat)
    df["target_next_day_up"] = (df["price_usd"].shift(-1) > df["price_usd"]).astype(int)

    feature_cols = [
        "return_1d",
        "ma_7",
        "ma_30",
        "volatility_7",
        "volume_change_1d",
        "price_vs_ma7",
        "price_vs_ma30",
    ]
    df = df.dropna(subset=feature_cols + ["target_next_day_up"]).reset_index(drop=True)
    return df


FEATURE_COLUMNS = [
    "return_1d",
    "ma_7",
    "ma_30",
    "volatility_7",
    "volume_change_1d",
    "price_vs_ma7",
    "price_vs_ma30",
]
TARGET_COLUMN = "target_next_day_up"
