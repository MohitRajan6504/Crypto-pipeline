"""
pipeline/db.py
--------------
Lightweight SQLite storage for daily OHLC price data.
Using SQLite keeps the project dependency-free and portable — anyone
cloning the repo can run it immediately with no external database setup.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "market.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    coin_id     TEXT NOT NULL,
    date        TEXT NOT NULL,
    price_usd   REAL NOT NULL,
    market_cap  REAL,
    volume      REAL,
    PRIMARY KEY (coin_id, date)
);
"""


@contextmanager
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute(SCHEMA)


def upsert_prices(coin_id: str, rows: list[dict]):
    """
    rows: list of {"date": "YYYY-MM-DD", "price_usd": float,
                    "market_cap": float, "volume": float}
    """
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO prices (coin_id, date, price_usd, market_cap, volume)
            VALUES (:coin_id, :date, :price_usd, :market_cap, :volume)
            ON CONFLICT(coin_id, date) DO UPDATE SET
                price_usd = excluded.price_usd,
                market_cap = excluded.market_cap,
                volume = excluded.volume
            """,
            [{**row, "coin_id": coin_id} for row in rows],
        )


def load_prices(coin_id: str) -> list[dict]:
    with get_connection() as conn:
        cur = conn.execute(
            "SELECT * FROM prices WHERE coin_id = ? ORDER BY date ASC",
            (coin_id,),
        )
        return [dict(row) for row in cur.fetchall()]
