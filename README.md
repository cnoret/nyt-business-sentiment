# NYT Business Sentiment: forecasting the tone of New York Times business news

> [!WARNING]
> **The New York Times is shutting down its public APIs, a decision outside the author's control.** New registrations are closed and existing keys stop working from January 4, 2027. The data was collected one last time on December 20, 2026 and frozen in this repository. The live app runs offline on that snapshot and is no longer updated; the ingestion code is kept for reference.

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://nyt-business-sentiment.streamlit.app)
[![Tests](https://github.com/cnoret/nyt-business-sentiment/actions/workflows/tests.yml/badge.svg)](https://github.com/cnoret/nyt-business-sentiment/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Airflow](https://img.shields.io/badge/Apache%20Airflow-3.3-017CEE?logo=apacheairflow&logoColor=white)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**An end-to-end MLOps pipeline that scores every NYT business article with a DistilBERT sentiment model and forecasts a daily sentiment index 30 days ahead: negative articles outnumber positive ones about 4 to 1, for an average index of −0.07.**

**Data:** 3,182 articles · NYT Archive API, Business section · Dec 2025 → Nov 2026 · about 9 articles a day · frozen snapshot (headlines and links only)

**Live app:** <https://nyt-business-sentiment.streamlit.app>

![Dashboard](docs/images/dashboard.png)

## What it shows

| | |
|---|---|
| **Sentiment mix** | 80.6% neutral, 15.5% negative, 4.0% positive |
| **Average index** | −0.07 on a −1 to +1 scale, slightly negative |
| **Lowest months** | October 2026 (−0.10) and July 2026 (−0.09) |
| **Forecast** | Prophet with weekly seasonality, 30 days ahead with an 80% interval |

## How it works

```mermaid
flowchart TB
    API[NYT Archive API] --> PKG

    subgraph PKG ["nyt_sentiment package"]
        direction LR
        F[Fetch and clean<br/>business articles] --> S[Sentiment<br/>DistilBERT, 5 labels] --> I[Daily index<br/>mean polarity] --> P[Prophet<br/>30-day forecast]
    end

    PKG -->|online| Online
    PKG -->|local| Local

    subgraph Online ["Public demo"]
        direction LR
        GA[GitHub Actions<br/>final collection] --> D[(Frozen Parquet<br/>snapshot in data/)] --> APP[Streamlit<br/>Community Cloud]
    end

    subgraph Local ["Local stack (Docker)"]
        direction LR
        AF[Airflow 3] --> PG[(PostgreSQL<br/>articles, forecast)] --> ST[Streamlit]
        AF --> S3[(RustFS S3<br/>raw JSON)]
        AF --> ML[MLflow<br/>runs, artifacts]
    end
```

1. **Ingestion.** The [Archive API](https://developer.nytimes.com/docs/archive-product/1/overview) returns every article of a month. Only the Business section is kept, and requests are paced to stay within the 5-per-minute limit.
2. **Sentiment.** [`tabularisai/multilingual-sentiment-analysis`](https://huggingface.co/tabularisai/multilingual-sentiment-analysis) labels each headline and abstract on a five-point scale, mapped to −1, −0.5, 0, +0.5 and +1. Abstracts are not kept in the published snapshot.
3. **Index.** The daily index is the mean polarity of the day's articles, alongside the share of positive and negative articles.
4. **Forecast.** Prophet is refit on the full history at every run.

All steps live in one package, `src/nyt_sentiment`, run in two ways:

- **Online**, a weekly GitHub Actions job ran `nyt-sentiment snapshot`, scored only the new articles and published Parquet files read by the Streamlit app. The schedule is now off (`refresh-data.yml` can still be started by hand) and the final snapshot is committed in [`data/`](data), so the demo needs no database, API key or network access.
- **Locally**, an Airflow DAG (`fetch_raw_articles → score_new_articles → forecast_sentiment`) stores raw payloads in S3-compatible storage, upserts articles into PostgreSQL and tracks every forecast run in MLflow.

## Run it locally

The dashboard alone runs on the frozen snapshot, with no API key:

```bash
pip install -r streamlit/requirements.txt
streamlit run streamlit/app.py   # reads ./data
```

The full stack needs Docker with about 4 GB of memory, and a working NYT API key to fetch articles.

```bash
cp .env.example .env          # add your NYT_API_KEY
docker compose up -d --build
```

| Service | URL |
|---|---|
| Airflow (no login locally) | <http://localhost:8080> |
| MLflow | <http://localhost:5000> |
| Streamlit | <http://localhost:8501> |
| RustFS S3 console | <http://localhost:9001> |

Unpause and trigger `nyt_sentiment_pipeline` in Airflow, with `lookback_months` set to 12 for a first backfill. The first run downloads the sentiment model (about 500 MB).

The snapshot was built without Docker, using the command line (same API key requirement):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[ml]" -r streamlit/requirements.txt
NYT_API_KEY=... nyt-sentiment snapshot --months 12 --until 2026-11
```

## Tests

```bash
pip install -r requirements-dev.txt && pip install --no-deps -e .
python -m pytest            # set TEST_DATABASE_URL to also run the PostgreSQL tests
ruff check src tests airflow streamlit
```

The suite covers the API client (errors, retries, rate-limit pacing), cleaning, the polarity mapping, the daily index, the Prophet forecast, idempotent PostgreSQL writes, the incremental snapshot and a Streamlit `AppTest` smoke test. GitHub Actions runs it on every push and pull request, against a PostgreSQL service.

## Project structure

```text
src/nyt_sentiment/   ingestion, cleaning, sentiment, forecast, storage, snapshot CLI
airflow/             Airflow 3 image and DAGs (pipeline + dashboard health check)
streamlit/           dashboard and its data loader (PostgreSQL, URL or local Parquet)
data/                frozen Parquet snapshot read by the live app
docker/              PostgreSQL init script and MLflow image
tests/               unit, integration and app tests
.github/workflows/   CI (tests.yml) and the legacy, manual data refresh (refresh-data.yml)
```

## Design notes

- The first version, a bootcamp project, read the Newswire endpoint, which only returns the latest items. A daily time series needs history, hence the Archive API.
- That version also ran CI on a self-hosted Jenkins server. GitHub Actions covered both CI and the weekly refresh with nothing to host, so Jenkins was removed.
- The local stack uses RustFS for S3 storage because MinIO no longer publishes community images on Docker Hub.
- Articles are upserted by id and each run replaces the stored forecast, so re-running a DAG does not duplicate data.

## Limitations

- The data stops on November 30, 2026. The forecast covers the 30 days after that date and has not been compared with what actually happened.
- January 2026 returns far fewer business articles (38) than other months (about 290), which leaves a gap in the series.
- Most headlines are factual, so the model labels about 80% of them neutral and the index moves within a narrow band.

## License and data

- **Code:** released under the [MITNC-1.0 License (MIT + No Claude)](LICENSE).
- **Data:** headlines and links come from the [NYT Archive API](https://developer.nytimes.com/docs/archive-product/1/overview) and remain the property of The New York Times. Article abstracts are not redistributed.
