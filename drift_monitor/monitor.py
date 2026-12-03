"""Drift monitor: compares recent predictions with the training data using Evidently.

What it does, each time it runs:
  1. Reads the latest N rows of the `predictions` table (what the API actually received).
  2. Loads the reference data (held-out bookings the model was evaluated on) from a CSV.
  3. Asks Evidently, column by column, whether the incoming data looks different from the reference.
  4. Writes one row to `drift_metrics` and one row per column to `feature_drift`.
     Grafana reads those two tables (see monitoring/ on the monitoring-config branch).
  5. Saves Evidently's HTML report, handy for screenshots in the README.

Examples:
    python -m drift_monitor.monitor --once                  # one check, then exit
    python -m drift_monitor.monitor --interval 60           # a check every 60 seconds
    docker compose run --rm drift-monitor --once            # once it's in docker-compose

Settings (environment variables):
    DATABASE_URL    e.g. postgresql+psycopg://user:password@postgres:5432/monitoring   (required)
    REFERENCE_PATH  CSV with the reference bookings   (default tests/data/hotel_bookings_sample.csv)
    REFERENCE_FROM  bookings arriving on or after this date are the reference   (default 2017-05-05,
                    the start of the held-out test period the model never trained on)
    REFERENCE_TO    optional end date (bookings arriving before it)
    WINDOW_SIZE     how many recent predictions to compare   (default 200)
    MIN_WINDOW      skip the check if fewer predictions exist   (default 30)
    DRIFT_SHARE     share of drifted columns that counts as dataset drift   (default 0.2)
    REPORT_DIR      where the HTML report goes   (default reports)
    PREFECT_API_URL Prefect API (e.g. http://prefect-server:4200/api); when set and drift is
                    detected, triggers deployment training-pipeline/retrain
    TRAINING_DATA_PATH  CSV passed to that retrain run (default tests/data/hotel_bookings_sample.csv)

Why the reference is the test period and not the training period: this dataset runs 2015 to 2017,
so ordinary 2017 bookings already differ from 2015-2016 ones (new agents, countries, prices).
Against a training reference, drift would be flagged all the time and the check would tell us nothing.
Against a held-out period, normal traffic stays quiet and a real shift stands out.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

log = logging.getLogger("drift_monitor")

# The 22 inputs the API accepts (api/main.py, class Booking).
NUMERIC = [
    "lead_time", "arrival_date_year", "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "previous_cancellations",
    "previous_bookings_not_canceled", "agent", "company", "adr",
]
CATEGORICAL = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment", "is_repeated_guest",
    "reserved_room_type", "deposit_type", "customer_type",
]
FEATURES = NUMERIC + CATEGORICAL

# Calendar columns are not monitored: they always move forward with time, so they would
# "drift" on every run without telling us anything about the guests.
CALENDAR = ["arrival_date_year", "arrival_date_month", "arrival_date_day_of_month"]
MONITORED_NUMERIC = [c for c in NUMERIC if c not in CALENDAR]
MONITORED_CATEGORICAL = [c for c in CATEGORICAL if c not in CALENDAR]
MONITORED = MONITORED_NUMERIC + MONITORED_CATEGORICAL

# Evidently's default tests flag tiny differences once there are enough rows. These measure
# how big the shift is instead (Wasserstein distance in standard deviations for numbers,
# Jensen-Shannon distance for categories), so small random wobble is not called drift.
NUM_TEST, CAT_TEST, TEST_THRESHOLD = "wasserstein", "jensenshannon", 0.2

# Share of monitored columns that must drift before the whole dataset counts as drifted.
# Normal traffic drifts 1-3 columns out of 19; the simulator's drift mode drifts 4 or more.
DEFAULT_DRIFT_SHARE = 0.2

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


# ---------------------------------------------------------------- data preparation

def _clean_types(df: pd.DataFrame) -> pd.DataFrame:
    """Same column types for reference and current data, so Evidently compares like with like."""
    df = df[FEATURES].copy()
    df["children"] = df["children"].fillna(0)
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df.reset_index(drop=True)


def load_reference(path: str | Path, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Reference bookings: those arriving on or after `start` and before `end` (either may be None)."""
    raw = pd.read_csv(path).drop_duplicates()
    arrival = pd.to_datetime({
        "year": raw["arrival_date_year"],
        "month": raw["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)}),
        "day": raw["arrival_date_day_of_month"],
    })
    keep = pd.Series(True, index=raw.index)
    if start:
        keep &= arrival >= pd.Timestamp(start)
    if end:
        keep &= arrival < pd.Timestamp(end)
    return _clean_types(raw[keep])


def _as_dict(value) -> dict:
    """features is JSONB in Postgres (already a dict) but plain text in SQLite (tests)."""
    return json.loads(value) if isinstance(value, str) else dict(value)


def read_window(engine, window_size: int) -> pd.DataFrame:
    """Latest `window_size` predictions, one row each, with the booking's features as columns."""
    query = text(
        "SELECT id, features, probability, prediction, actual FROM predictions "
        "ORDER BY id DESC LIMIT :n"
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {"n": window_size}).fetchall()
    if not rows:
        return pd.DataFrame(columns=FEATURES + ["probability", "prediction", "actual"])
    features = pd.DataFrame([_as_dict(r.features) for r in rows])
    for col in FEATURES:  # a field missing from an old row becomes a missing value
        if col not in features:
            features[col] = None
    out = _clean_types(features)
    out["probability"] = [r.probability for r in rows]
    out["prediction"] = [r.prediction for r in rows]
    out["actual"] = [r.actual for r in rows]
    return out


# ---------------------------------------------------------------- the checks

def quality_metrics(window: pd.DataFrame) -> dict:
    """Accuracy, precision, recall, F1 and ROC AUC, only when true outcomes are known.

    `actual` is empty until someone records what really happened (did the guest cancel?),
    so these are usually None and the Grafana panels stay empty."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    known = window.dropna(subset=["actual"])
    empty = {"accuracy": None, "precision_score": None, "recall_score": None, "f1": None, "roc_auc": None}
    if len(known) < 10:
        return empty
    y_true = known["actual"].astype(int)
    y_pred = known["prediction"].astype(int)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_score": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_score": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
    }
    if y_true.nunique() == 2:  # AUC is undefined when only one outcome appears
        result["roc_auc"] = float(roc_auc_score(y_true, known["probability"]))
    return result


def _finite(x):
    """A float, or None for a missing or NaN score (Postgres and Grafana prefer NULL)."""
    return None if x is None or pd.isna(x) else float(x)


def run_evidently(reference: pd.DataFrame, current: pd.DataFrame, drift_share: float, report_path=None):
    """Run Evidently's data drift report. Returns (summary, per_feature)."""
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    mapping = ColumnMapping(numerical_features=MONITORED_NUMERIC, categorical_features=MONITORED_CATEGORICAL)
    report = Report(metrics=[DataDriftPreset(
        drift_share=drift_share,
        num_stattest=NUM_TEST, num_stattest_threshold=TEST_THRESHOLD,
        cat_stattest=CAT_TEST, cat_stattest_threshold=TEST_THRESHOLD,
    )])
    report.run(reference_data=reference[MONITORED], current_data=current[MONITORED], column_mapping=mapping)
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(report_path))

    metrics = {m["metric"]: m["result"] for m in report.as_dict()["metrics"]}
    overall = metrics["DatasetDriftMetric"]
    per_column = metrics["DataDriftTable"]["drift_by_columns"]
    summary = {
        "dataset_drift": bool(overall["dataset_drift"]),
        "drift_share": float(overall["share_of_drifted_columns"]),
        "n_drifted_columns": int(overall["number_of_drifted_columns"]),
    }
    per_feature = [
        {
            "feature": name,
            "drift_score": _finite(col["drift_score"]),
            "drift_detected": bool(col["drift_detected"]),
        }
        for name, col in per_column.items()
    ]
    return summary, per_feature


def trigger_retrain(data_path: str) -> bool:
    """Ask Prefect to run training-pipeline/retrain. Returns True if the run was created.

    No-op when PREFECT_API_URL is unset (local checks without the orchestrator).
    """
    if not os.environ.get("PREFECT_API_URL"):
        log.warning("PREFECT_API_URL not set: not triggering retrain.")
        return False
    try:
        from prefect.deployments.flow_runs import run_deployment

        run_deployment(
            name="training-pipeline/retrain",
            parameters={"data_path": data_path, "force_promote": False},
            timeout=0,
        )
        log.info("Triggered Prefect deployment training-pipeline/retrain (data_path=%s).", data_path)
        return True
    except Exception as exc:  # monitor must keep running even if Prefect is down
        log.error("Could not trigger retrain: %s", exc)
        return False


def build_check(reference: pd.DataFrame, window: pd.DataFrame, drift_share: float, report_path=None):
    """Everything one monitoring check records: (row for drift_metrics, rows for feature_drift)."""
    summary, per_feature = run_evidently(reference, window, drift_share, report_path)
    retrain_triggered = False
    if summary["dataset_drift"]:
        data_path = os.environ.get(
            "TRAINING_DATA_PATH", "tests/data/hotel_bookings_sample.csv"
        )
        retrain_triggered = trigger_retrain(data_path)
    row = {
        "window_size": int(len(window)),
        **summary,
        "mean_probability": float(window["probability"].mean()),
        "predicted_cancel_rate": float(window["prediction"].astype(int).mean()),
        **quality_metrics(window),
        "retrain_triggered": retrain_triggered,
    }
    return row, per_feature


def save_check(engine, row: dict, per_feature: list[dict]) -> int:
    """Insert into drift_metrics and feature_drift in one transaction. Returns the check id."""
    columns = ", ".join(row)
    values = ", ".join(f":{k}" for k in row)
    with engine.begin() as conn:
        check_id = conn.execute(
            text(f"INSERT INTO drift_metrics ({columns}) VALUES ({values}) RETURNING id"), row
        ).scalar_one()
        for item in per_feature:
            conn.execute(
                text(
                    "INSERT INTO feature_drift (check_id, feature, drift_score, drift_detected) "
                    "VALUES (:check_id, :feature, :drift_score, :drift_detected)"
                ),
                {"check_id": check_id, **item},
            )
    return check_id


def run_once(engine, reference: pd.DataFrame, window_size: int, min_window: int,
             drift_share: float, report_dir: str | Path):
    """One full check. Returns the saved row, or None when there are too few predictions yet."""
    window = read_window(engine, window_size)
    if len(window) < min_window:
        log.info("Only %d predictions logged so far (need %d): skipping this check.", len(window), min_window)
        return None
    row, per_feature = build_check(reference, window, drift_share, Path(report_dir) / "drift_report.html")
    check_id = save_check(engine, row, per_feature)
    log.info(
        "Check %d: %d predictions, %d/%d columns drifted (share %.2f), dataset drift = %s",
        check_id, row["window_size"], row["n_drifted_columns"], len(MONITORED),
        row["drift_share"], row["dataset_drift"],
    )
    return row


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="run one check and exit")
    parser.add_argument("--interval", type=int, default=60, help="seconds between checks (default 60)")
    args = parser.parse_args()

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set")
    engine = create_engine(url, pool_pre_ping=True)
    reference = load_reference(
        os.environ.get("REFERENCE_PATH", "tests/data/hotel_bookings_sample.csv"),
        os.environ.get("REFERENCE_FROM", "2017-05-05"),
        os.environ.get("REFERENCE_TO") or None,
    )
    log.info("Reference data: %d bookings.", len(reference))
    settings = dict(
        window_size=int(os.environ.get("WINDOW_SIZE", 200)),
        min_window=int(os.environ.get("MIN_WINDOW", 30)),
        drift_share=float(os.environ.get("DRIFT_SHARE", DEFAULT_DRIFT_SHARE)),
        report_dir=os.environ.get("REPORT_DIR", "reports"),
    )
    while True:
        try:
            run_once(engine, reference, **settings)
        except Exception:  # a database hiccup should not kill the loop
            log.exception("Check failed")
            if args.once:
                raise
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
