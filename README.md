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

Full diagram and request path: [docs/architecture.md](docs/architecture.md).

## Local setup and teardown

```bash
cp .env.example .env          # optional; change passwords for anything beyond local use
docker compose up --build     # starts the full stack
docker compose down           # stop containers
docker compose down -v        # stop and wipe volumes (Postgres / MLflow data)
```

| Service | URL |
|---|---|
| Frontend (booking form) | http://localhost:3000/predict |
| Model API | http://localhost:8000/docs · `/health` · `/metrics` |
| MLflow | http://localhost:5050 |
| Prefect | http://localhost:4200 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3001 (admin / `GRAFANA_ADMIN_PASSWORD`, default `admin`) |

Traffic simulator (not started by `up`; run on demand):

```bash
docker compose run --rm simulator --requests 500            # normal
docker compose run --rm simulator --requests 500 --drift    # inject drift
```

## Tools used

| Tool | Role |
|---|---|
| **docker-compose** | One command starts and stops the full stack |
| **Prefect** | Orchestrates training as a flow; drift can trigger `training-pipeline/retrain` |
| **MLflow** | Experiment tracking and Model Registry (`hotel-cancellation@production`) |
| **FastAPI** | Model API: validate booking, predict, log to Postgres, expose `/metrics` |
| **Frontend (Next.js)** | Booking form container that calls the API |
| **Traffic simulator** | Sends unseen test-period bookings; `--drift` shifts inputs |
| **PostgreSQL** | `mlflow` DB + `monitoring` DB (predictions and Evidently metrics) |
| **Evidently** | Data drift / quality checks on logged predictions |
| **Prometheus** | Scrapes the API `/metrics` (requests, latency, errors, outcomes) |
| **Grafana** | Dashboards and alerts over Prometheus and Postgres (config as code) |
| **GitHub Actions** | CI: lint + tests on every PR. CD: build/push images to GHCR on merge to `main` |

## CI/CD

Workflow: [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

- **CI (every PR / push):** Ruff lint, unit tests, and an integration test against a built API container.
- **CD (push to `main`, after CI passes):** Builds and publishes `hotel-api` and `hotel-frontend` to GitHub Container Registry (`ghcr.io`).

Secrets stay out of the repo: use `.env` locally (git-ignored) and GitHub Actions secrets in CI.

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

## Demo: the stack under normal traffic and under drift

All screenshots below were taken from one `docker compose up --build` run. Files live in `docs/screenshots/`.

### 1. The stack is up

**Booking form (`localhost:3000/predict`).** A booking is submitted from the frontend, which calls the model API and shows a readable cancellation prediction.

![Frontend form with a prediction](docs/screenshots/01-frontend-prediction.jpg)

**API health (`localhost:8000/health`).** The API reports `model_loaded: true` and the registry version it loaded.

![API health check](docs/screenshots/02-api-health.jpg)

**MLflow (`localhost:5050`).** The bootstrap run is tracked in the `hotel-cancellation` experiment, and the model is registered as `hotel-cancellation` with the `@production` alias.

![MLflow experiment runs](docs/screenshots/03-mlflow-runs.jpg)
![MLflow model registry showing hotel-cancellation@production](docs/screenshots/04-mlflow-registry.jpg)

**Prefect (`localhost:4200`).** The bootstrap `training-pipeline` flow run that registered the model shows as Completed.

![Prefect flow runs](docs/screenshots/05-prefect-bootstrap-run.jpg)

**Prometheus (`localhost:9090`).** The `api:8000` target is up, and `api_requests_total` is being scraped.

![Prometheus targets and api_requests_total](docs/screenshots/06-prometheus.jpg)

### 2. Normal traffic

```
docker compose run --rm simulator --requests 500
```

**Grafana before drift (`localhost:3001`, "Hotel Cancellation Model Monitoring").** Request rate and latency are steady, the dataset-drift panel reads "No drift" and the share of drifted columns is 5.26%. Accuracy shows "No data" because the simulator sends no ground-truth labels.

![Grafana dashboard under normal traffic](docs/screenshots/07-grafana-before-drift.jpg)

### 3. After injecting drift

```
docker compose run --rm simulator --requests 500 --drift
```

**Grafana after drift.** The Evidently monitor checks every 30 seconds. Dataset drift flipped from "No drift" to DRIFT, the share of drifted columns rose from 5.26% to 26.3%, and "Retrains triggered" went from 1 to 3.

![Grafana dashboard after drift is injected](docs/screenshots/08-grafana-after-drift.jpg)

**Prefect after drift.** The drift check triggered the `training-pipeline/retrain` deployment automatically.

![Prefect retrain run triggered by drift](docs/screenshots/09-prefect-retrain-triggered.jpg)

**Evidently report.** The monitor writes its HTML report to `reports/drift_report.html`. Run a check by hand with `docker compose run --rm drift-monitor --once`.

![Evidently drift report](docs/screenshots/10-evidently-report.jpg)

## Team

Summary of each member's contributions, based on the repository's commit and pull-request history.

| Member | GitHub | Main areas |
|---|---|---|
| Daniel | `cudapuca0` | Repo setup, MLflow tracking and registry, Postgres + drift monitor in compose |
| Justin | `JayDbb` | Project management, folder structure, Prefect orchestration, README setup docs |
| Eglantine | `eglantinedupuy-hub` | Model and dashboard, monitoring config, simulator, ML tests, architecture docs |
| Alessandro | `AlessandroBoccanfuso` | FastAPI model API, prediction logging, Evidently drift monitor, CD to GHCR |
| Aleksander | Aleksander | Docker Compose stack, frontend booking form, demo screenshots, stack fixes |
| Alek | `AlekBlain-Rogers` | CI workflow, traffic simulator service |

**Daniel**
- Created the repository and a reference starter branch (`starter-full`) with Codespaces config.
- Built MLflow experiment tracking and the model registry: `training/train_mlflow.py`, the `mlflow-server` image, and the API loading `hotel-cancellation@production` from the registry, with MLflow tests.
- Added PostgreSQL and the Evidently drift monitor to `docker-compose.yml`, plus `.env.example` for credentials.

**Justin**
- Project management: reviewed and merged most pull requests.
- Set up the initial folder structure and added the missing `hotel_model.py` needed to load the model.
- Added Prefect orchestration: the training flow (`training/flow.py`), the `training-pipeline/retrain` deployment, drift-triggered retraining, and its tests.
- Wrote the README's local setup, tools and CI/CD sections.

**Eglantine**
- Built the cancellation model pipeline (`frontend/pipeline/`: feature engineering, training, ensemble) and uploaded the trained `cancellation_model.joblib`.
- Built the Next.js results dashboard (Bookings, Who cancels?, Model pages) deployed on Vercel.
- Wrote the Prometheus scrape config and the Grafana dashboard and alerts as code, and added Grafana to docker-compose.
- Wrote the traffic simulator with drift injection, the Postgres `init.sql` schema, and the ML unit tests (data validation, preprocessing, model vs. baseline).
- Wrote the original README and the architecture diagram (`docs/architecture.md`).

**Alessandro**
- Built the FastAPI model API with input validation and tests, then added logging of every prediction to PostgreSQL.
- Built the Evidently drift monitor writing to `drift_metrics` and `feature_drift`.
- Added the API container integration test and the CD step that publishes images to GHCR; fixed API tests in CI.
- Added the Prometheus service to docker-compose.

**Aleksander**
- Wired the API and frontend together with Docker Compose and the Dockerfiles.
- Added the frontend booking form (`/predict`) that calls the model API.
- Captured the demo screenshots and captions, and fixed stack issues (MLflow allowed hosts, Prefect version pin).

**Alek**
- Created the CI workflow (Ruff lint + unit tests on every PR).
- Added the traffic simulator service to docker-compose, made it wait for the API to be healthy, and tested that step.

