# Crypto Market Data Pipeline & Price Direction Predictor

![CI](https://github.com/MohitRajan6504/crypto-pipeline/actions/workflows/ci.yml/badge.svg)

An automated pipeline that fetches daily cryptocurrency market data, engineers
time-series features, trains a classifier to predict next-day price direction,
and refreshes itself daily via GitHub Actions. Includes an interactive
dashboard for visualizing the data and the model's latest prediction.

**Live demo:** [https://crypto-pipeline-svc5wdf8fkjydxpzcigg9w.streamlit.app/](https://crypto-pipeline-svc5wdf8fkjydxpzcigg9w.streamlit.app/)

## Why this project

Most beginner ML projects train a model once on a static CSV and stop there.
This project is closer to a real production system:
- Data is fetched from a live API, not a pre-downloaded dataset
- It runs on a schedule (GitHub Actions, daily) and retrains automatically
- It's evaluated against a naive baseline, not just raw accuracy
- Train/test splitting respects time order (no data leakage from the future)

## Architecture

```
CoinGecko API → fetch_data.py → SQLite (market.db)
                                     │
                                     ▼
                              features.py (rolling stats, momentum, returns)
                                     │
                                     ▼
                          train_model.py → RandomForestClassifier → model.joblib
                                     │
                                     ▼
                         predict.py / dashboard.py (Streamlit UI)

GitHub Actions (daily cron) → runs fetch → train → predict → commits results
```

## Tech stack

Python · pandas · scikit-learn · SQLite · Streamlit · GitHub Actions · pytest

## Setup

```bash
git clone <your-repo-url>
cd crypto_pipeline
pip install -r requirements.txt

# 1. Fetch historical data (no API key needed)
python -m pipeline.fetch_data --coin bitcoin --days 365

# 2. Train the model
python -m pipeline.train_model --coin bitcoin

# 3. Get today's prediction
python -m pipeline.predict --coin bitcoin

# 4. Launch the dashboard
streamlit run dashboard.py
```

Run tests:
```bash
pytest -v
```

## Development & CI

For contributing or running the same checks CI runs:
```bash
pip install -r requirements-dev.txt

ruff check .          # lint
black --check .       # formatting check (drop --check to auto-format)
mypy pipeline/        # type checking
pytest -v             # tests
```

`.github/workflows/ci.yml` runs all of the above automatically on every push
and pull request against `main`, across Python 3.11 and 3.12.

## Automation

`.github/workflows/daily_pipeline.yml` runs the full pipeline every day at
06:00 UTC: fetches fresh data, retrains the model, generates a prediction,
and commits the updated database/model back to the repo. Trigger it manually
from the Actions tab with "Run workflow" any time.

## Model details

- **Target:** whether tomorrow's closing price will be higher than today's (binary)
- **Features:** 1-day return, 7/30-day moving averages, 7-day rolling
  volatility, volume change, price-vs-moving-average momentum
- **Evaluation:** held-out, time-ordered test split (last 20% of days),
  compared against a naive "always predict the majority class" baseline —
  because for near-random daily price movements, beating that baseline
  meaningfully is the real bar, not raw accuracy alone

## Honest limitations

Daily crypto price direction is close to a random walk, so don't expect
(or claim) high accuracy — the point of this project is the *pipeline
engineering*, not a profitable trading signal. This is explicitly **not
financial advice** and shouldn't be used to make real trading decisions.

## Possible extensions

- Add more coins and compare model performance across them
- Swap SQLite for a cloud Postgres database (see [this project's sibling
  chatbot repo] for a pattern) to support multiple concurrent readers
- Add sentiment features from crypto news/Twitter APIs
- Try a proper time-series model (ARIMA, Prophet, or an LSTM) as a comparison
- Deploy the dashboard permanently on Streamlit Community Cloud
