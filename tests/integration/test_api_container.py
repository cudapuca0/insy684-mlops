"""Integration test: talk to a RUNNING API over HTTP, the way the frontend does.

The unit tests call the API code inside Python. This test checks the real thing:
the Docker container is up, the model is loaded, and a request gets an answer.

It only runs when API_URL is set, so a normal `pytest tests` skips it. CI sets it
after building and starting the container (see .github/workflows/ci.yml).

Run it by hand against a local container:
    docker build -f api/Dockerfile -t hotel-api .
    docker run -d -p 8000:8000 --name hotel-api hotel-api
    API_URL=http://localhost:8000 python -m pytest tests/integration -v
"""

import os

import httpx
import pytest

API_URL = os.environ.get("API_URL", "")

pytestmark = pytest.mark.skipif(not API_URL, reason="set API_URL to a running API to run this test")

BOOKING = {
    "hotel": "City Hotel", "lead_time": 120, "arrival_date_year": 2017,
    "arrival_date_month": "August", "arrival_date_day_of_month": 14,
    "stays_in_weekend_nights": 1, "stays_in_week_nights": 3, "adults": 2,
    "children": 0, "babies": 0, "meal": "BB", "country": "PRT",
    "market_segment": "Online TA", "is_repeated_guest": 0,
    "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A", "deposit_type": "No Deposit", "agent": 9,
    "company": None, "customer_type": "Transient", "adr": 110.0,
}


@pytest.fixture(scope="module")
def api():
    with httpx.Client(base_url=API_URL, timeout=30) as client:
        yield client


def test_container_is_healthy_and_model_is_loaded(api):
    body = api.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_prediction_request_gets_a_probability(api):
    r = api.post("/predict", json=BOOKING, headers={"X-Source": "integration-test"})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["cancel_probability"] <= 1.0
    assert body["label"] in ("Likely to cancel", "Likely to keep booking")


def test_bad_request_is_rejected_by_the_running_api(api):
    r = api.post("/predict", json={**BOOKING, "lead_time": -1})
    assert r.status_code == 422


def test_metrics_count_the_requests_we_just_made(api):
    api.post("/predict", json=BOOKING)
    metrics = api.get("/metrics").text
    assert 'api_requests_total{endpoint="/predict",status="200"}' in metrics
