"""
pipeline/fetch_data.py
-----------------------
Pulls daily historical price/market-cap/volume data for a coin from the
CoinGecko public API (no API key required) and stores it in SQLite.

Run directly:
    python -m pipeline.fetch_data --coin bitcoin --days 365
"""

import argparse
import datetime as dt
import time

import requests

from pipeline.db import init_db, upsert_prices

COINGECKO_URL = "https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"


def fetch_market_chart(coin_id: str, days: int = 365, vs_currency: str = "usd") -> list[dict]:
    """
    Fetches daily price/market_cap/volume series for the last `days` days.
    CoinGecko returns three parallel arrays of [timestamp_ms, value] pairs.
    """
    params = {"vs_currency": vs_currency, "days": days, "interval": "daily"}
    resp = requests.get(COINGECKO_URL.format(coin_id=coin_id), params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    prices = payload.get("prices", [])
    market_caps = payload.get("market_caps", [])
    volumes = payload.get("total_volumes", [])

    rows = []
    for i, (ts_ms, price) in enumerate(prices):
        date = dt.datetime.utcfromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d")
        rows.append(
            {
                "date": date,
                "price_usd": price,
                "market_cap": market_caps[i][1] if i < len(market_caps) else None,
                "volume": volumes[i][1] if i < len(volumes) else None,
            }
        )
    return rows


def run(coin_id: str, days: int, retries: int = 3):
    init_db()
    for attempt in range(1, retries + 1):
        try:
            rows = fetch_market_chart(coin_id, days=days)
            upsert_prices(coin_id, rows)
            print(f"Stored {len(rows)} daily rows for '{coin_id}'.")
            return
        except requests.RequestException as e:
            print(f"Attempt {attempt}/{retries} failed: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to fetch data for '{coin_id}' after {retries} attempts.")


def main():
    parser = argparse.ArgumentParser(description="Fetch daily crypto market data into SQLite.")
    parser.add_argument(
        "--coin", default="bitcoin", help="CoinGecko coin id, e.g. bitcoin, ethereum"
    )
    parser.add_argument("--days", type=int, default=365, help="How many days of history to fetch")
    args = parser.parse_args()
    run(args.coin, args.days)


if __name__ == "__main__":
    main()
