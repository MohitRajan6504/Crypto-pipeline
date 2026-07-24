"""
tests/test_features.py
-----------------------
Basic unit tests for the feature engineering logic, using synthetic
price data so tests run instantly with no network calls.

Run:
    pytest
"""

import pandas as pd

from pipeline.features import FEATURE_COLUMNS, TARGET_COLUMN, build_features


def _synthetic_rows(n=40, start_price=100.0):
    """Generate n days of steadily rising synthetic price data."""
    rows = []
    price = start_price
    for i in range(n):
        price *= 1.01  # steady 1% daily growth
        rows.append(
            {
                "date": f"2026-01-{i + 1:02d}" if i < 31 else f"2026-02-{i - 30:02d}",
                "price_usd": price,
                "market_cap": price * 1_000_000,
                "volume": 5_000_000 + i * 1000,
            }
        )
    return rows


def test_build_features_returns_dataframe():
    df = build_features(_synthetic_rows())
    assert isinstance(df, pd.DataFrame)
    assert not df.empty


def test_feature_columns_present():
    df = build_features(_synthetic_rows())
    for col in FEATURE_COLUMNS:
        assert col in df.columns


def test_no_nulls_in_features_after_dropna():
    df = build_features(_synthetic_rows())
    assert df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum().sum() == 0


def test_target_reflects_rising_prices():
    # Our synthetic data always rises, so almost every label should be "up" (1),
    # except possibly the very last row before it was trimmed by dropna.
    df = build_features(_synthetic_rows())
    assert df[TARGET_COLUMN].mean() > 0.9


def test_empty_input_returns_empty_dataframe():
    df = build_features([])
    assert df.empty
