"""Tests for the Evidently drift monitor (drift_monitor/monitor.py).

They use an in-memory SQLite database in place of PostgreSQL and the committed sample data,
so no containers are needed. The tests that call Evidently skip themselves when it is not
installed (pip install -r drift_monitor/requirements.txt).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from drift_monitor import monitor

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "hotel_bookings_sample.csv"
REFERENCE_FROM = "2017-05-05"


@pytest.fixture(scope="module")
def reference():
    return monitor.load_reference(SAMPLE, REFERENCE_FROM)


@pytest.fixture
def engine():
    """SQLite stand-in with the same table and column names as postgres/init.sql."""
    eng = create_engine("sqlite://")
    with eng.begin() as conn:
        conn.execute(text(
            "CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, features TEXT, "
            "probability REAL, prediction INTEGER, actual INTEGER)"))
        conn.execute(text(
            "CREATE TABLE drift_metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, window_size INTEGER, "
            "dataset_drift INTEGER, drift_share REAL, n_drifted_columns INTEGER, mean_probability REAL, "
            "predicted_cancel_rate REAL, accuracy REAL, precision_score REAL, recall_score REAL, "
            "f1 REAL, roc_auc REAL, retrain_triggered INTEGER)"))
        conn.execute(text(
            "CREATE TABLE feature_drift (id INTEGER PRIMARY KEY AUTOINCREMENT, check_id INTEGER, "
            "feature TEXT, drift_score REAL, drift_detected INTEGER)"))
    return eng


def log_bookings(engine, bookings: pd.DataFrame, actual=None):
    """Write bookings into predictions the way the API does (features as JSON)."""
    rng = np.random.default_rng(0)
    with engine.begin() as conn:
        for i, row in enumerate(bookings.to_dict("records")):
            features = {k: (None if pd.isna(v) else v) for k, v in row.items()}
            prob = float(rng.uniform())
            conn.execute(
                text("INSERT INTO predictions (features, probability, prediction, actual) "
                     "VALUES (:f, :p, :y, :a)"),
                {"f": json.dumps(features, default=str), "p": prob, "y": int(prob > 0.45),
                 "a": None if actual is None else int(actual[i])},
            )


def shifted(df: pd.DataFrame) -> pd.DataFrame:
    """Bookings that look like a different population: booked far ahead, pricier, other guests."""
    out = df.copy()
    out["lead_time"] = out["lead_time"] + 300
    out["adr"] = out["adr"] * 3 + 50
    out["stays_in_week_nights"] = out["stays_in_week_nights"] + 6
    out["adults"] = 4
    out["hotel"] = "City Hotel"
    out["country"] = "GBR"
    out["market_segment"] = "Complementary"
    out["deposit_type"] = "Non Refund"
    out["customer_type"] = "Group"
    out["reserved_room_type"] = "H"
    return out


# ---------------------------------------------------------------- data preparation

def test_reference_only_has_bookings_from_the_start_date(reference):
    raw = pd.read_csv(SAMPLE).drop_duplicates()
    assert 0 < len(reference) < len(raw)  # earlier bookings were left out
    assert (reference["arrival_date_year"] == 2017).all()
    assert list(reference.columns) == monitor.FEATURES


def test_reference_end_date_is_respected():
    ref = monitor.load_reference(SAMPLE, "2016-01-01", "2016-07-01")
    assert (ref["arrival_date_year"] == 2016).all()
    assert not ref["arrival_date_month"].isin(["July", "August", "December"]).any()


def test_calendar_columns_are_not_monitored():
    assert not set(monitor.CALENDAR) & set(monitor.MONITORED)
    assert len(monitor.MONITORED) == len(monitor.FEATURES) - len(monitor.CALENDAR)


def test_read_window_returns_latest_rows_as_columns(engine, reference):
    log_bookings(engine, reference.head(40))
    window = monitor.read_window(engine, 25)
    assert len(window) == 25
    assert set(monitor.FEATURES) <= set(window.columns)
    assert {"probability", "prediction", "actual"} <= set(window.columns)
    assert window["lead_time"].dtype == float


def test_read_window_on_empty_table(engine):
    assert monitor.read_window(engine, 10).empty


# ---------------------------------------------------------------- quality metrics

def test_quality_metrics_are_empty_without_true_outcomes(engine, reference):
    log_bookings(engine, reference.head(40))
    metrics = monitor.quality_metrics(monitor.read_window(engine, 40))
    assert all(v is None for v in metrics.values())


def test_quality_metrics_with_true_outcomes(engine, reference):
    actual = np.random.default_rng(1).integers(0, 2, 40)
    log_bookings(engine, reference.head(40), actual=actual)
    metrics = monitor.quality_metrics(monitor.read_window(engine, 40))
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


# ---------------------------------------------------------------- Evidently

def test_no_drift_when_data_matches_the_reference(reference):
    pytest.importorskip("evidently")
    shuffled = reference.sample(frac=1, random_state=0)
    ref, current = shuffled.iloc[:300], shuffled.iloc[300:500]  # same population, different rows
    summary, per_feature = monitor.run_evidently(ref, current, drift_share=monitor.DEFAULT_DRIFT_SHARE)
    assert summary["dataset_drift"] is False
    assert len(per_feature) == len(monitor.MONITORED)


def test_drift_is_detected_when_data_shifts(reference):
    pytest.importorskip("evidently")
    current = shifted(reference.sample(200, random_state=1))
    summary, per_feature = monitor.run_evidently(reference, current, drift_share=monitor.DEFAULT_DRIFT_SHARE)
    detected = {f["feature"] for f in per_feature if f["drift_detected"]}
    assert {"lead_time", "adr", "deposit_type", "market_segment"} <= detected
    assert summary["dataset_drift"] is True


def test_run_once_writes_both_tables(engine, reference, tmp_path):
    pytest.importorskip("evidently")
    log_bookings(engine, shifted(reference.sample(60, random_state=2)))
    row = monitor.run_once(engine, reference, window_size=200, min_window=30,
                           drift_share=monitor.DEFAULT_DRIFT_SHARE, report_dir=tmp_path)
    assert row["window_size"] == 60
    assert (tmp_path / "drift_report.html").exists()
    with engine.connect() as conn:
        saved = conn.execute(text("SELECT window_size, n_drifted_columns FROM drift_metrics")).one()
        n_features = conn.execute(text("SELECT COUNT(*) FROM feature_drift")).scalar_one()
    assert saved.window_size == 60 and saved.n_drifted_columns > 0
    assert n_features == len(monitor.MONITORED)


def test_run_once_skips_when_too_few_predictions(engine, reference, tmp_path):
    log_bookings(engine, reference.head(5))
    assert monitor.run_once(engine, reference, 200, 30, monitor.DEFAULT_DRIFT_SHARE, tmp_path) is None
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM drift_metrics")).scalar_one() == 0


def test_trigger_retrain_is_noop_without_prefect_api(monkeypatch):
    monkeypatch.delenv("PREFECT_API_URL", raising=False)
    assert monitor.trigger_retrain("tests/data/hotel_bookings_sample.csv") is False
