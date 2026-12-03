# Hotel Cancellation Forecasting — INSY 684 MLOps project

Predicting, at booking time, whether a hotel reservation will be canceled, and taking that model
through an MLOps workflow (packaging, serving, deployment and a dashboard).

**Live dashboard:** https://hotel-cancelation-dashboard.vercel.app/

## Data

[Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes, 2019):
119,390 bookings from a city hotel and a resort hotel in Portugal, arrivals July 2015 – August 2017.
After removing 31,994 exact duplicates and 167 bookings with no guests or a negative price,
**87,229 bookings** remain, 27.5% of them canceled.

The CSV is not committed. Put `hotel_bookings.csv` in `frontend/data/raw/` to rebuild the dashboard data.

## Model

Final model (Task 2, `is_canceled`): an equal-weight average of two pipelines, with a decision threshold of 0.45.

| | |
|---|---|
| Members | Extra Trees (features V2) + MLP neural network (features V0) |
| Features | booking-time only; 7 post-booking / leaky columns removed (reservation status and date, assigned room, booking changes, days on waiting list, parking spaces, special requests) |
| Split | chronological 70 / 15 / 15 by arrival date; final refit on train + validation |
| Threshold | 0.45, chosen on validation by best F0.5 |

**Test period (May 5 – Aug 31, 2017, 17,088 bookings):**

| ROC AUC | Brier | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.804 | 0.170 | 0.609 | 0.520 | 0.561 |

The saved model is `model/cancellation_model.joblib`. Loading it needs `hotel_model.py` importable
(it defines the custom classes the pickle refers to); a copy is in `frontend/pipeline/`.

## Architecture

```mermaid
flowchart LR
    USER(("User")) ==> FE["Frontend<br/>booking form"]
    FE == "POST /predict" ==> API["Model API<br/>FastAPI"]
    API == "loads @production" ==> REG[("MLflow<br/>Model Registry")]
    FLOW["Prefect training flow"] -- runs, metrics --> REG
    SIM["Traffic simulator<br/>(--drift)"] --> API
    API -- logs predictions --> PG[("PostgreSQL")]
    EVI["Evidently monitor"] --> PG
    EVI -. drift → retrain .-> FLOW
    PROM["Prometheus"] -- scrapes /metrics --> API
    GRAF["Grafana<br/>dashboards + alerts"] --> PROM
    GRAF --> PG
```

Full diagram, the role of each tool and the request path: [docs/architecture.md](docs/architecture.md).

## Repository layout

```
model/
  cancellation_model.joblib   trained final ensemble
frontend/                     results dashboard (see below)
  pipeline/
    hotel_model.py            model components (feature engineering, pipelines, ensemble)
    train.py                  cleaning, chronological split, training, export to joblib
    build_data.py             retrains the model and writes the dashboard's data
  data/processed/             dashboard data (aggregates only)
  web/                        Next.js site
api/                          prediction API (loads the model from the MLflow registry)
training/                     Prefect flow + MLflow training (flow.py, train_mlflow.py)
mlflow-server/                MLflow tracking server image
drift_monitor/                Evidently monitor (can trigger Prefect retrain)
simulator/                    traffic simulator (--drift)
monitoring/                   Prometheus + Grafana config as code
postgres/                     init.sql for mlflow + monitoring databases
```

## Orchestration (Prefect)

Training runs as a **Prefect flow** (`training/flow.py`), not a notebook.

`docker compose up` starts:

- **prefect-server** — UI at http://localhost:4200
- **prefect-worker** — serves deployment `training-pipeline/retrain`
- **model-registrar** — one-off flow run that registers the committed joblib as
  `hotel-cancellation@production` if the registry is empty

When Evidently flags dataset drift, `drift-monitor` triggers `training-pipeline/retrain`
and sets `retrain_triggered` in `drift_metrics`.

Manual full training (Prefect flow + MLflow tracking):

```bash
docker compose up -d postgres mlflow prefect-server prefect-worker
docker compose run --rm -v "$PWD/frontend/data/raw:/data" model-registrar --data /data/hotel_bookings.csv
docker compose restart api        # pick up the new @production version
```

## Database and drift monitoring

`docker compose up` also starts **PostgreSQL** and the **Evidently drift monitor**:

- `postgres` creates two databases from `postgres/init.sql`: `mlflow` (MLflow's backend store) and
  `monitoring` (the `predictions`, `drift_metrics` and `feature_drift` tables). The API logs every
  `/predict` call to `predictions` through `DATABASE_URL`.
- `drift-monitor` runs every 30 seconds: it compares the latest 200 predictions with the held-out
  reference bookings, writes the result to `drift_metrics` / `feature_drift` for Grafana, and saves
  Evidently's HTML report to `./reports/`. On drift it triggers Prefect retrain. Run one check by hand
  with `docker compose run --rm drift-monitor --once`.
- Credentials: `cp .env.example .env` and change the password (`.env` is git-ignored). Without a `.env`,
  local-only defaults are used. `init.sql` only runs on an empty volume, so after changing it run
  `docker compose down -v`.

## Experiment tracking and model registry (MLflow)

`docker compose up` starts an MLflow server (UI: http://localhost:5050) and a one-off
`model-registrar` Prefect flow. If the registry is empty, it registers `model/cancellation_model.joblib`
as **`hotel-cancellation`** with the alias **`@production`**. The API then loads
`models:/hotel-cancellation@production` and reports the version in `/health`. Without
`MLFLOW_TRACKING_URI` (tests, CI) the API falls back to the joblib file.

Each training run creates a parent run `training-pipeline` with nested runs:

| Run | Fit on | Evaluated on | Purpose |
|---|---|---|---|
| `baseline` | — | validation | majority-class reference |
| `extra_trees_v2` | train | validation | candidate |
| `mlp_v0` | train | validation | candidate |
| `ensemble` | train | validation | the final recipe, threshold 0.45 |
| `final-ensemble` | train + validation | test (once) | registered model |

The new version takes `@production` only if its test ROC AUC is at least that of the current
production model (`--force-promote` overrides this). Code: `training/train_mlflow.py`;
server image: `mlflow-server/Dockerfile`. In docker-compose MLflow stores runs and the registry in the
Postgres `mlflow` database (`MLFLOW_BACKEND_STORE_URI`); model files live in the `mlflow_data` volume.

## Dashboard (`frontend/`)

A static Next.js site with three pages:

- **Bookings** – volumes, cancellation rate and price by month and hotel, lead time, stay length, countries, data cleaning steps.
- **Who cancels?** – cancellation rate by lead time, deposit, market segment, customer type, guest history.
- **Model** – train/validation/test timeline, ROC and precision–recall curves, confusion matrix, an interactive threshold slider,
  calibration, score distribution, which inputs the model relies on, and performance by group.

It shows precomputed results only; it does not call the model live.

### Run it locally

```bash
cd frontend/web
npm install
npm run dev            # http://localhost:3000
```

### Rebuild its data (after a model change)

```bash
pip install -r frontend/pipeline/requirements.txt
python frontend/pipeline/build_data.py    # retrains, checks the test metrics, writes data/processed/*.json
```

Then commit `frontend/data/processed/` and `frontend/web/src/data/`.

### Deploy

Vercel, with **Root Directory** set to `frontend/web`, framework Next.js, no environment variables.
Each push to the deployed branch redeploys.

### Train the model on its own

```bash
python frontend/pipeline/train.py --data frontend/data/raw/hotel_bookings.csv --out model/cancellation_model.joblib
```

## Team

Aleksander - Docker connection
Alessandro - API 
Justin - Project management
Eglantine - Dashboard (UI)
Alek - CI/CD
Daniel - GitHub setup

