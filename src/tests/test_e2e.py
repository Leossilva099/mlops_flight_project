"""End-to-end tests against a running serving container.

The tests only use HTTP, so they work against either mode:
- SERVING_DUMMY_MODE=true: every label must be "on_time".
- real model: labels must be valid and consistent, whatever their values.

Configuration:
- SERVING_BASE_URL     (default http://localhost:8080)
- E2E_STARTUP_TIMEOUT  seconds to wait for /health (default 60)
"""
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

pytestmark = pytest.mark.e2e

BASE_URL = os.getenv("SERVING_BASE_URL", "http://localhost:8080").rstrip("/")
STARTUP_TIMEOUT = float(os.getenv("E2E_STARTUP_TIMEOUT", "60"))
REQUEST_TIMEOUT = 120
LABELS = {"on_time", "moderate_delay", "severe_delay"}

# Pre-departure records taken from data/features.csv (ARR_DELAY removed).
FLIGHTS = [
    {
        "YEAR": 2022, "QUARTER": 1, "MONTH": 1, "DAY_OF_MONTH": 4, "DAY_OF_WEEK": 2,
        "FL_DATE": "2022-01-04", "OP_UNIQUE_CARRIER": "YX", "OP_CARRIER_AIRLINE_ID": 20452,
        "OP_CARRIER": "YX", "TAIL_NUM": "N402YX", "OP_CARRIER_FL_NUM": 4880,
        "ORIGIN_AIRPORT_ID": 10397, "ORIGIN_AIRPORT_SEQ_ID": 1039707, "ORIGIN_CITY_MARKET_ID": 30397,
        "ORIGIN": "ATL", "ORIGIN_CITY_NAME": "Atlanta, GA", "ORIGIN_STATE_ABR": "GA",
        "ORIGIN_STATE_FIPS": 13, "ORIGIN_STATE_NM": "Georgia", "ORIGIN_WAC": 34,
        "DEST_AIRPORT_ID": 12953, "DEST_AIRPORT_SEQ_ID": 1295304, "DEST_CITY_MARKET_ID": 31703,
        "DEST": "LGA", "DEST_CITY_NAME": "New York, NY", "DEST_STATE_ABR": "NY",
        "DEST_STATE_FIPS": 36, "DEST_STATE_NM": "New York", "DEST_WAC": 22,
        "CRS_DEP_TIME": 1439, "DEP_TIME_BLK": "1400-1459", "CRS_ARR_TIME": 1700,
        "ARR_TIME_BLK": "1700-1759", "CRS_ELAPSED_TIME": 141.0, "DISTANCE": 762.0, "DISTANCE_GROUP": 4,
    },
    {
        "YEAR": 2022, "QUARTER": 1, "MONTH": 1, "DAY_OF_MONTH": 1, "DAY_OF_WEEK": 6,
        "FL_DATE": "2022-01-01", "OP_UNIQUE_CARRIER": "YX", "OP_CARRIER_AIRLINE_ID": 20452,
        "OP_CARRIER": "YX", "TAIL_NUM": "N426YX", "OP_CARRIER_FL_NUM": 4886,
        "ORIGIN_AIRPORT_ID": 12478, "ORIGIN_AIRPORT_SEQ_ID": 1247805, "ORIGIN_CITY_MARKET_ID": 31703,
        "ORIGIN": "JFK", "ORIGIN_CITY_NAME": "New York, NY", "ORIGIN_STATE_ABR": "NY",
        "ORIGIN_STATE_FIPS": 36, "ORIGIN_STATE_NM": "New York", "ORIGIN_WAC": 22,
        "DEST_AIRPORT_ID": 14122, "DEST_AIRPORT_SEQ_ID": 1412202, "DEST_CITY_MARKET_ID": 30198,
        "DEST": "PIT", "DEST_CITY_NAME": "Pittsburgh, PA", "DEST_STATE_ABR": "PA",
        "DEST_STATE_FIPS": 42, "DEST_STATE_NM": "Pennsylvania", "DEST_WAC": 23,
        "CRS_DEP_TIME": 1221, "DEP_TIME_BLK": "1200-1259", "CRS_ARR_TIME": 1404,
        "ARR_TIME_BLK": "1400-1459", "CRS_ELAPSED_TIME": 103.0, "DISTANCE": 340.0, "DISTANCE_GROUP": 2,
    },
    {
        "YEAR": 2022, "QUARTER": 1, "MONTH": 1, "DAY_OF_MONTH": 4, "DAY_OF_WEEK": 2,
        "FL_DATE": "2022-01-04", "OP_UNIQUE_CARRIER": "YX", "OP_CARRIER_AIRLINE_ID": 20452,
        "OP_CARRIER": "YX", "TAIL_NUM": "N446YX", "OP_CARRIER_FL_NUM": 4905,
        "ORIGIN_AIRPORT_ID": 13930, "ORIGIN_AIRPORT_SEQ_ID": 1393007, "ORIGIN_CITY_MARKET_ID": 30977,
        "ORIGIN": "ORD", "ORIGIN_CITY_NAME": "Chicago, IL", "ORIGIN_STATE_ABR": "IL",
        "ORIGIN_STATE_FIPS": 17, "ORIGIN_STATE_NM": "Illinois", "ORIGIN_WAC": 41,
        "DEST_AIRPORT_ID": 12339, "DEST_AIRPORT_SEQ_ID": 1233904, "DEST_CITY_MARKET_ID": 32337,
        "DEST": "IND", "DEST_CITY_NAME": "Indianapolis, IN", "DEST_STATE_ABR": "IN",
        "DEST_STATE_FIPS": 18, "DEST_STATE_NM": "Indiana", "DEST_WAC": 42,
        "CRS_DEP_TIME": 1715, "DEP_TIME_BLK": "1700-1759", "CRS_ARR_TIME": 1921,
        "ARR_TIME_BLK": "1900-1959", "CRS_ELAPSED_TIME": 66.0, "DISTANCE": 177.0, "DISTANCE_GROUP": 1,
    },
]


@pytest.fixture(scope="module", autouse=True)
def health():
    """Wait for the service; fail (never skip) if it does not come up in time."""
    deadline = time.monotonic() + STARTUP_TIMEOUT
    last_error = "no response"
    while time.monotonic() < deadline:
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                return response.json()
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(1)
    pytest.fail(
        f"Service at {BASE_URL} not healthy after {STARTUP_TIMEOUT:.0f}s ({last_error})",
        pytrace=False,
    )


@pytest.fixture(scope="module")
def dummy(health):
    return health["mode"] == "dummy"


def classify(instances):
    return requests.post(f"{BASE_URL}/classify", json={"instances": instances}, timeout=REQUEST_TIMEOUT)


def labels_for(instances):
    response = classify(instances)
    assert response.status_code == 200, response.text[:500]
    labels = response.json()["classifications"]
    assert len(labels) == len(instances)
    assert set(labels) <= LABELS, f"unexpected labels: {set(labels) - LABELS}"
    return labels


# --- Service state ----------------------------------------------------------

def test_health(health):
    assert health["status"] == "healthy"
    assert health["mode"] in {"dummy", "mlflow"}


def test_model_is_loaded(health):
    # No automatic /reload here: a model that failed to load at startup is a
    # deployment failure and must show up as one.
    assert health["model_loaded"] is True, "Model failed to load at startup; see the container logs"


def test_model_info(dummy):
    response = requests.get(f"{BASE_URL}/model-info", timeout=REQUEST_TIMEOUT)
    assert response.status_code == 200, response.text[:500]
    info = response.json()
    assert info["model_name"] and info["alias"]
    if not dummy:
        assert info["version"] and info["run_id"]


# --- /classify ---------------------------------------------------------------

def test_classify_batch(dummy):
    labels = labels_for(FLIGHTS)
    if dummy:
        assert labels == ["on_time"] * len(FLIGHTS)


def test_classify_preserves_order():
    # The same records in reverse order must yield the same per-record labels, reversed.
    # (Rotation features are batch-scoped, so a record's label need NOT match classifying
    # it alone; what must hold is that each record keeps its label regardless of position.)
    forward = labels_for(FLIGHTS)
    backward = labels_for(FLIGHTS[::-1])
    assert backward == forward[::-1]


def test_large_batch_spans_several_chunks(dummy):
    # More records than the default PREDICT_CHUNK_SIZE (10,000).
    count = 12_001
    batch = [FLIGHTS[i % len(FLIGHTS)] for i in range(count)]
    labels = labels_for(batch)
    assert len(labels) == count
    # Rotation features are batch-scoped, so labels are not required to equal the
    # single-flight label; only validity and completeness are guaranteed here.
    if dummy:
        assert set(labels) == {"on_time"}


def test_bad_records_do_not_reject_the_batch():
    unseen = {**FLIGHTS[0], "ORIGIN": "ZZZ", "OP_UNIQUE_CARRIER": "Q9", "DEST_CITY_NAME": "Nowhere"}
    wrong_types = {**FLIGHTS[1], "DISTANCE": "far", "CRS_DEP_TIME": None, "MONTH": [1], "EXTRA_FIELD": 1}
    instances = [FLIGHTS[2], unseen, wrong_types, {}, "not a record", None, 7, FLIGHTS[0]]
    labels = labels_for(instances)
    # Bad records must not reject or shift the batch; every position still gets a valid label.
    assert len(labels) == len(instances)
    assert set(labels) <= LABELS


@pytest.mark.parametrize("body", [
    "{not json",
    "{}",
    '{"instances": null}',
    '{"instances": "abc"}',
    '{"instances": {"ORIGIN": "ATL"}}',
    '{"instances": []}',
], ids=["malformed", "missing", "null", "string", "object", "empty"])
def test_malformed_requests_return_422(body):
    response = requests.post(
        f"{BASE_URL}/classify", data=body,
        headers={"Content-Type": "application/json"}, timeout=REQUEST_TIMEOUT,
    )
    assert response.status_code == 422
    assert response.json()["detail"]


def test_concurrent_requests():
    expected = labels_for(FLIGHTS)
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda _: classify(FLIGHTS), range(32)))
    for response in responses:
        assert response.status_code == 200, response.text[:500]
        assert response.json()["classifications"] == expected


# --- /labels -----------------------------------------------------------------
# These requests use mode "e2e-test" so they never mix with sandbox or live data,
# even when the tests are pointed at production.

def test_prediction_store_is_available(health):
    assert health["storage"] is True, "Prediction store not available; see the container logs"


def test_labels_are_joined_to_the_classify_request():
    request_id = f"e2e-{uuid.uuid4()}"
    response = requests.post(
        f"{BASE_URL}/classify",
        json={"request_id": request_id, "mode": "e2e-test", "instances": FLIGHTS},
        timeout=REQUEST_TIMEOUT,
    )
    assert response.status_code == 200, response.text[:500]
    delivery = {
        "request_id": request_id, "mode": "e2e-test",
        "labels": ["on_time"] * len(FLIGHTS),
        "outcomes": [{"ARR_DELAY": -3.0} for _ in FLIGHTS],
    }
    response = requests.post(f"{BASE_URL}/labels", json=delivery, timeout=REQUEST_TIMEOUT)
    assert response.status_code == 200, response.text[:500]
    assert response.json() == {"status": "received", "matched": len(FLIGHTS)}


def test_labels_for_an_unknown_request_still_return_200():
    delivery = {"request_id": f"e2e-unknown-{uuid.uuid4()}", "mode": "e2e-test", "labels": ["on_time"]}
    response = requests.post(f"{BASE_URL}/labels", json=delivery, timeout=REQUEST_TIMEOUT)
    assert response.status_code == 200, response.text[:500]
    assert response.json()["matched"] == 0


# --- /reload -----------------------------------------------------------------

def test_reload_requires_post():
    assert requests.get(f"{BASE_URL}/reload", timeout=REQUEST_TIMEOUT).status_code == 405


def test_reload_keeps_service_working():
    response = requests.post(f"{BASE_URL}/reload", timeout=REQUEST_TIMEOUT)
    assert response.status_code == 200, response.text[:500]
    assert requests.get(f"{BASE_URL}/health", timeout=10).json()["model_loaded"] is True
    labels_for(FLIGHTS)
