"""Unit tests for the FastAPI serving app. MLflow is always mocked."""
import json
import math
import sqlite3
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import FLIGHT_FIELDS, app
from preprocessing.rotation import ROTATION_FEATURES
from preprocessing.recency import RECENCY_FEATURES

CONTEXT_FEATURES = ROTATION_FEATURES + RECENCY_FEATURES

# Each test origin maps to a distinct label so the response order can be checked.
LABEL_BY_ORIGIN = {"CMH": "on_time", "ORD": "moderate_delay", "JFK": "severe_delay"}


def flight(**overrides):
    """A pre-departure BTS record (first row of data/features.csv)."""
    record = {
        "YEAR": 2022, "QUARTER": 1, "MONTH": 1, "DAY_OF_MONTH": 14, "DAY_OF_WEEK": 5,
        "FL_DATE": "2022-01-14", "OP_UNIQUE_CARRIER": "YX", "OP_CARRIER_AIRLINE_ID": 20452,
        "OP_CARRIER": "YX", "TAIL_NUM": "N119HQ", "OP_CARRIER_FL_NUM": 4879,
        "ORIGIN_AIRPORT_ID": 11066, "ORIGIN_AIRPORT_SEQ_ID": 1106606, "ORIGIN_CITY_MARKET_ID": 31066,
        "ORIGIN": "CMH", "ORIGIN_CITY_NAME": "Columbus, OH", "ORIGIN_STATE_ABR": "OH",
        "ORIGIN_STATE_FIPS": 39, "ORIGIN_STATE_NM": "Ohio", "ORIGIN_WAC": 44,
        "DEST_AIRPORT_ID": 11278, "DEST_AIRPORT_SEQ_ID": 1127805, "DEST_CITY_MARKET_ID": 30852,
        "DEST": "DCA", "DEST_CITY_NAME": "Washington, DC", "DEST_STATE_ABR": "VA",
        "DEST_STATE_FIPS": 51, "DEST_STATE_NM": "Virginia", "DEST_WAC": 38,
        "CRS_DEP_TIME": 1224, "DEP_TIME_BLK": "1200-1259", "CRS_ARR_TIME": 1352,
        "ARR_TIME_BLK": "1300-1359", "CRS_ELAPSED_TIME": 88.0, "DISTANCE": 323.0, "DISTANCE_GROUP": 2,
    }
    record.update(overrides)
    return record


def label_by_origin(frame):
    return frame["ORIGIN"].map(LABEL_BY_ORIGIN).fillna("on_time").to_numpy()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "serving.db"


@pytest.fixture
def env(monkeypatch, db_path):
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "flight_delay_model")
    monkeypatch.setenv("MODEL_ALIAS", "staging")
    monkeypatch.setenv("SERVING_DB_PATH", str(db_path))
    monkeypatch.delenv("SERVING_DUMMY_MODE", raising=False)
    monkeypatch.delenv("PREDICT_CHUNK_SIZE", raising=False)
    return monkeypatch


def query(db_path, sql, *params):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(sql, params)]
    finally:
        conn.close()


@pytest.fixture
def mock_model():
    model = Mock()
    model.predict.side_effect = label_by_origin
    return model


@pytest.fixture(autouse=True)
def registry():
    """Fake MLflow registry: the alias points to version 7 unless a test changes it."""
    with patch("mlflow.MlflowClient") as client_cls:
        client_cls.return_value.get_model_version_by_alias.return_value = Mock(version="7", run_id="run-7")
        yield client_cls.return_value


@pytest.fixture
def load_model(mock_model):
    with patch("mlflow.pyfunc.load_model", return_value=mock_model) as mock:
        yield mock


@pytest.fixture
def client(env, load_model):
    # Entering the TestClient context runs the app's lifespan (startup).
    with TestClient(app) as client:
        yield client


@pytest.fixture
def dummy_client(env, load_model):
    env.setenv("SERVING_DUMMY_MODE", "true")
    with TestClient(app) as client:
        yield client


def model_frame(mock_model, call=0):
    return mock_model.predict.call_args_list[call].args[0]


# --- Startup configuration ---------------------------------------------------

@pytest.mark.parametrize("dummy", ["", "true"])
@pytest.mark.parametrize("missing", ["MODEL_ALIAS", "MLFLOW_MODEL_NAME"])
def test_startup_fails_without_required_env(env, load_model, missing, dummy):
    env.setenv("SERVING_DUMMY_MODE", dummy)
    env.delenv(missing)
    with pytest.raises(RuntimeError, match=missing):
        with TestClient(app):
            pass


@pytest.mark.parametrize("value", ["0", "-5", "abc"])
def test_startup_fails_with_invalid_chunk_size(env, load_model, value):
    env.setenv("PREDICT_CHUNK_SIZE", value)
    with pytest.raises(RuntimeError, match="PREDICT_CHUNK_SIZE"):
        with TestClient(app):
            pass


def test_startup_loads_model_by_alias(client, load_model):
    load_model.assert_called_once_with(model_uri="models:/flight_delay_model@staging")
    assert client.get("/health").json() == {
        "status": "healthy", "mode": "mlflow", "model_loaded": True, "storage": True,
    }


def test_startup_survives_model_load_failure(env, load_model):
    load_model.side_effect = Exception("MLflow unreachable")
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        response = client.post("/classify", json={"instances": [flight()]})
    assert response.status_code == 503
    assert "Model not loaded" in response.json()["detail"]


# --- Dummy mode -------------------------------------------------------------

def test_dummy_mode_never_contacts_mlflow(dummy_client, load_model):
    with patch("mlflow.MlflowClient") as mlflow_client:
        assert dummy_client.get("/health").json() == {
            "status": "healthy", "mode": "dummy", "model_loaded": True, "storage": True,
        }
        assert dummy_client.post("/classify", json={"instances": [flight()]}).status_code == 200
        assert dummy_client.post("/reload").status_code == 200
        info = dummy_client.get("/model-info").json()
    assert info == {"mode": "dummy", "model_name": "flight_delay_model", "alias": "staging"}
    load_model.assert_not_called()
    mlflow_client.assert_not_called()


def test_dummy_mode_classifies_every_record_on_time(dummy_client):
    instances = [flight(), flight(ORIGIN="JFK"), "not a record", {}]
    response = dummy_client.post("/classify", json={"instances": instances})
    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"] * 4}


# --- /classify: results -------------------------------------------------------

def test_classify_preserves_request_order(client):
    origins = ["JFK", "CMH", "ORD", "JFK", "ORD"]
    response = client.post("/classify", json={"instances": [flight(ORIGIN=o) for o in origins]})
    assert response.status_code == 200
    assert response.json() == {"classifications": [LABEL_BY_ORIGIN[o] for o in origins]}


def test_classify_preserves_order_across_chunk_boundaries(env, load_model, mock_model):
    env.setenv("PREDICT_CHUNK_SIZE", "2")
    origins = ["JFK", "CMH", "ORD", "ORD", "CMH", "JFK", "ORD"]
    with TestClient(app) as client:
        response = client.post("/classify", json={"instances": [flight(ORIGIN=o) for o in origins]})
    assert response.status_code == 200
    assert response.json()["classifications"] == [LABEL_BY_ORIGIN[o] for o in origins]
    # 7 records with chunk size 2: the model sees 4 chunks, each in request order.
    chunks = [list(call.args[0]["ORIGIN"]) for call in mock_model.predict.call_args_list]
    assert chunks == [["JFK", "CMH"], ["ORD", "ORD"], ["CMH", "JFK"], ["ORD"]]


def test_classify_accepts_single_column_dataframe_output(client, mock_model):
    mock_model.predict.side_effect = lambda frame: pd.DataFrame({"label": label_by_origin(frame)})
    response = client.post("/classify", json={"instances": [flight(ORIGIN="ORD")]})
    assert response.status_code == 200
    assert response.json() == {"classifications": ["moderate_delay"]}


# --- /classify: lenient record content ----------------------------------------

def test_model_input_has_fixed_columns_and_dtypes(client, mock_model):
    client.post("/classify", json={"instances": [flight()]})
    frame = model_frame(mock_model)
    assert list(frame.columns) == list(FLIGHT_FIELDS) + CONTEXT_FEATURES
    for name, kind in FLIGHT_FIELDS.items():
        assert frame[name].dtype == ("float64" if kind == "numeric" else "object"), name
    assert frame.loc[0, "DISTANCE"] == 323.0
    assert frame.loc[0, "ORIGIN"] == "CMH"


def test_missing_and_unknown_fields(client, mock_model):
    record = flight(UNKNOWN_FIELD="ignored", ARR_DELAY=45.0)
    del record["DISTANCE"], record["DEST"]
    response = client.post("/classify", json={"instances": [record]})
    assert response.status_code == 200
    frame = model_frame(mock_model)
    assert "UNKNOWN_FIELD" not in frame.columns and "ARR_DELAY" not in frame.columns
    assert math.isnan(frame.loc[0, "DISTANCE"])
    assert pd.isna(frame.loc[0, "DEST"])


def test_bad_values_become_nan_or_strings(client, mock_model):
    record = flight(
        DISTANCE="not a number", CRS_DEP_TIME="1224", CRS_ARR_TIME=True, MONTH=[1],
        CRS_ELAPSED_TIME="__HUGE__", ORIGIN="ZZZ", DEST="", TAIL_NUM=None, OP_CARRIER=7,
        DEST_CITY_NAME={"city": "x"},
    )
    # httpx refuses to encode infinity, so write the overflowing literal by hand.
    body = json.dumps({"instances": [record]}).replace('"__HUGE__"', "1e400")
    response = client.post("/classify", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 200
    row = model_frame(mock_model).loc[0]
    assert math.isnan(row["DISTANCE"])
    assert row["CRS_DEP_TIME"] == 1224.0  # Numeric strings are parsed.
    assert math.isnan(row["CRS_ARR_TIME"])  # Booleans are not numbers.
    assert math.isnan(row["MONTH"])
    assert math.isnan(row["CRS_ELAPSED_TIME"])  # Infinity is not a usable value.
    assert row["ORIGIN"] == "ZZZ"  # Unseen categories pass through untouched.
    assert pd.isna(row["DEST"]) and pd.isna(row["TAIL_NUM"]) and pd.isna(row["DEST_CITY_NAME"])
    assert row["OP_CARRIER"] == "7"


def test_one_bad_record_does_not_reject_the_batch(client, mock_model):
    instances = [flight(ORIGIN="JFK"), "garbage", None, 42, [], {}, flight(ORIGIN="ORD")]
    response = client.post("/classify", json={"instances": instances})
    assert response.status_code == 200
    labels = response.json()["classifications"]
    assert len(labels) == len(instances)
    assert labels[0] == "severe_delay" and labels[-1] == "moderate_delay"
    # Non-object records reach the model as all-NaN rows (context columns are filled from the batch).
    assert model_frame(mock_model).iloc[1:6][list(FLIGHT_FIELDS)].isna().all().all()


# --- /classify: request structure errors ---------------------------------------

@pytest.mark.parametrize("body", [
    b"{not json",
    b"",
    b"[]",
    b'"instances"',
    b"{}",
    b'{"records": [{}]}',
    b'{"instances": null}',
    b'{"instances": "abc"}',
    b'{"instances": {"ORIGIN": "CMH"}}',
    b'{"instances": 5}',
    b'{"instances": []}',
], ids=["malformed", "empty-body", "body-is-list", "body-is-string", "empty-object",
        "wrong-key", "null", "string", "object", "number", "empty-list"])
def test_malformed_request_structure_returns_422(client, mock_model, body):
    response = client.post("/classify", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"]
    mock_model.predict.assert_not_called()


def test_422_points_at_the_problem(client):
    detail = client.post("/classify", json={"instances": []}).json()["detail"]
    assert detail[0]["loc"] == ["body", "instances"]
    assert "at least 1" in detail[0]["msg"]


# --- /classify: model failures --------------------------------------------------

def test_classify_model_exception_returns_500(client, mock_model):
    mock_model.predict.side_effect = RuntimeError("boom")
    response = client.post("/classify", json={"instances": [flight()]})
    assert response.status_code == 500
    assert "boom" in response.json()["detail"]


@pytest.mark.parametrize("output, message", [
    (["on_time", "late"], "unknown labels"),
    ([0, 1], "unknown labels"),
    (["on_time"], "1 predictions for 2 records"),
    (["on_time"] * 3, "3 predictions for 2 records"),
    (pd.DataFrame({"a": ["on_time"] * 2, "b": ["on_time"] * 2}), "2 output columns"),
])
def test_classify_rejects_bad_model_output(client, mock_model, output, message):
    mock_model.predict.side_effect = None
    mock_model.predict.return_value = output
    response = client.post("/classify", json={"instances": [flight(), flight()]})
    assert response.status_code == 500
    assert message in response.json()["detail"]


# --- Prediction store ---------------------------------------------------------------

def test_classify_stores_each_instance(client, db_path):
    origins = ["JFK", "CMH", "ORD"]
    body = {"request_id": "req-1", "mode": "live", "instances": [flight(ORIGIN=o) for o in origins]}
    assert client.post("/classify", json=body).status_code == 200
    rows = query(db_path, "SELECT * FROM predictions ORDER BY position")
    assert [(r["request_id"], r["mode"], r["position"]) for r in rows] == [("req-1", "live", i) for i in range(3)]
    assert [r["prediction"] for r in rows] == [LABEL_BY_ORIGIN[o] for o in origins]
    assert [r["origin"] for r in rows] == origins
    assert {(r["carrier"], r["dest"], r["fl_date"]) for r in rows} == {("YX", "DCA", "2022-01-14")}
    assert json.loads(rows[0]["instance"]) == flight(ORIGIN="JFK")
    assert all(r["label"] is None and r["predicted_at"] for r in rows)


def test_classify_stores_requests_without_request_id_or_odd_records(client, db_path):
    assert client.post("/classify", json={"instances": [flight(), "junk", None]}).status_code == 200
    rows = query(db_path, "SELECT request_id, mode, origin, instance FROM predictions ORDER BY position")
    assert len(rows) == 3
    assert all(r["request_id"] is None and r["mode"] is None for r in rows)
    assert [r["origin"] for r in rows] == ["CMH", None, None]
    assert [json.loads(r["instance"]) for r in rows[1:]] == ["junk", None]


def test_classify_still_answers_when_storing_fails(client, db_path):
    with patch("serving.store.PredictionStore.save_predictions", side_effect=sqlite3.OperationalError("disk full")):
        response = client.post("/classify", json={"request_id": "r", "instances": [flight(ORIGIN="ORD")]})
    assert response.status_code == 200
    assert response.json() == {"classifications": ["moderate_delay"]}


def test_service_runs_without_a_usable_store(env, load_model, tmp_path):
    env.setenv("SERVING_DB_PATH", str(tmp_path / "missing-dir" / "serving.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["storage"] is False
        assert client.post("/classify", json={"instances": [flight()]}).status_code == 200
        response = client.post("/labels", json={"request_id": "r", "labels": ["on_time"]})
    assert response.status_code == 503  # Non-200 makes the leaderboard retry later.


def test_predictions_store_the_model_version(client, db_path):
    client.post("/classify", json={"request_id": "r", "instances": [flight(), flight()]})
    assert query(db_path, "SELECT DISTINCT model_version FROM predictions") == [{"model_version": "7"}]


def test_dummy_mode_stores_dummy_as_version(dummy_client, db_path):
    dummy_client.post("/classify", json={"instances": [flight()]})
    assert query(db_path, "SELECT model_version FROM predictions") == [{"model_version": "dummy"}]


def test_unknown_version_does_not_stop_serving(env, load_model, registry, db_path):
    registry.get_model_version_by_alias.side_effect = Exception("registry down")
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        assert client.post("/classify", json={"instances": [flight()]}).status_code == 200
    assert query(db_path, "SELECT model_version FROM predictions") == [{"model_version": None}]


def test_reload_picks_up_the_new_version(client, registry, db_path):
    client.post("/classify", json={"request_id": "before", "instances": [flight()]})
    registry.get_model_version_by_alias.return_value = Mock(version="8", run_id="run-8")
    response = client.post("/reload")
    assert response.json()["model_version"] == "8"
    client.post("/classify", json={"request_id": "after", "instances": [flight()]})
    assert query(db_path, "SELECT request_id, model_version FROM predictions ORDER BY id") == [
        {"request_id": "before", "model_version": "7"}, {"request_id": "after", "model_version": "8"},
    ]


def test_store_adds_model_version_to_an_existing_database(tmp_path):
    from serving.store import PredictionStore

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)  # schema as deployed before model_version existed
    old.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY, request_id TEXT, mode TEXT,"
                " position INTEGER NOT NULL, predicted_at TEXT NOT NULL, fl_date TEXT, carrier TEXT,"
                " origin TEXT, dest TEXT, instance TEXT NOT NULL, prediction TEXT NOT NULL,"
                " label TEXT, outcome TEXT, labeled_at TEXT)")
    old.execute("INSERT INTO predictions (request_id, position, predicted_at, instance, prediction)"
                " VALUES ('old', 0, '2026-12-01T00:00:00+00:00', '{}', 'on_time')")
    old.commit()
    old.close()

    store = PredictionStore(str(path))
    store.save_predictions("new", "live", [flight()], ["severe_delay"], "9")
    PredictionStore(str(path))  # opening again must not try to add the column twice
    assert query(path, "SELECT request_id, model_version FROM predictions ORDER BY id") == [
        {"request_id": "old", "model_version": None}, {"request_id": "new", "model_version": "9"},
    ]


# --- /labels ------------------------------------------------------------------------

def outcome(arr_delay):
    return {"DEP_TIME": 851, "DEP_DELAY": -5.0, "ARR_DELAY": arr_delay, "CARRIER_DELAY": None}


def test_labels_join_on_request_id_and_position(client, db_path):
    client.post("/classify", json={"request_id": "req-1", "mode": "sandbox",
                                   "instances": [flight(ORIGIN=o) for o in ["JFK", "CMH", "ORD"]]})
    client.post("/classify", json={"request_id": "req-2", "mode": "sandbox", "instances": [flight()]})
    delivery = {
        "request_id": "req-1", "mode": "sandbox",
        "labels": ["severe_delay", "moderate_delay", "on_time"],
        "outcomes": [outcome(88.0), outcome(20.0), outcome(-11.0)],
    }
    response = client.post("/labels", json=delivery)
    assert response.status_code == 200
    assert response.json() == {"status": "received", "matched": 3}
    rows = query(db_path, "SELECT request_id, prediction, label, outcome, labeled_at FROM predictions"
                          " ORDER BY request_id, position")
    assert [r["label"] for r in rows] == ["severe_delay", "moderate_delay", "on_time", None]
    assert [r["prediction"] for r in rows[:3]] == ["severe_delay", "on_time", "moderate_delay"]
    assert json.loads(rows[0]["outcome"])["ARR_DELAY"] == 88.0
    assert rows[3]["request_id"] == "req-2" and rows[3]["labeled_at"] is None
    deliveries = query(db_path, "SELECT request_id, mode, matched, payload FROM label_deliveries")
    assert [(d["request_id"], d["mode"], d["matched"]) for d in deliveries] == [("req-1", "sandbox", 3)]
    assert json.loads(deliveries[0]["payload"]) == delivery


def test_labels_for_unknown_request_are_kept_and_acknowledged(client, db_path):
    response = client.post("/labels", json={"request_id": "never-seen", "mode": "live", "labels": ["on_time"]})
    assert response.status_code == 200
    assert response.json() == {"status": "received", "matched": 0}
    assert query(db_path, "SELECT request_id, matched FROM label_deliveries") == [
        {"request_id": "never-seen", "matched": 0},
    ]


def test_labels_retry_is_harmless(client, db_path):
    client.post("/classify", json={"request_id": "req-1", "instances": [flight()]})
    delivery = {"request_id": "req-1", "mode": "live", "labels": ["severe_delay"], "outcomes": [outcome(70.0)]}
    for _ in range(2):
        assert client.post("/labels", json=delivery).json()["matched"] == 1
    assert [r["label"] for r in query(db_path, "SELECT label FROM predictions")] == ["severe_delay"]


def test_labels_with_more_or_fewer_entries_match_what_aligns(client, db_path):
    client.post("/classify", json={"request_id": "req-1", "instances": [flight(), flight()]})
    response = client.post("/labels", json={"request_id": "req-1", "labels": ["on_time", "on_time", "on_time"]})
    assert response.json()["matched"] == 2
    client.post("/classify", json={"request_id": "req-2", "instances": [flight(), flight()]})
    response = client.post("/labels", json={"request_id": "req-2", "labels": ["severe_delay"]})
    assert response.json()["matched"] == 1
    assert query(db_path, "SELECT label FROM predictions WHERE request_id = 'req-2' ORDER BY position") == [
        {"label": "severe_delay"}, {"label": None},
    ]


def test_labels_with_unexpected_content_are_still_acknowledged(client, db_path):
    response = client.post("/labels", json={"request_id": 123, "labels": "oops", "outcomes": None, "extra": 1})
    assert response.status_code == 200
    assert response.json()["matched"] == 0
    assert query(db_path, "SELECT request_id FROM label_deliveries") == [{"request_id": "123"}]


@pytest.mark.parametrize("body", [b"[]", b'"labels"', b"{not json"])
def test_labels_rejects_a_body_that_is_not_a_json_object(client, body):
    response = client.post("/labels", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_labels_storage_failure_returns_500(client):
    with patch("serving.store.PredictionStore.save_labels", side_effect=sqlite3.OperationalError("disk full")):
        response = client.post("/labels", json={"request_id": "r", "labels": ["on_time"]})
    assert response.status_code == 500
    assert "disk full" in response.json()["detail"]


# --- /reload ----------------------------------------------------------------------

def test_reload_requires_post(client):
    assert client.get("/reload").status_code == 405


def test_reload_swaps_in_new_model(client, load_model):
    new_model = Mock()
    new_model.predict.return_value = np.array(["severe_delay"])
    load_model.return_value = new_model
    response = client.post("/reload")
    assert response.status_code == 200
    assert "reloaded successfully" in response.json()["message"]
    assert client.post("/classify", json={"instances": [flight()]}).json() == {"classifications": ["severe_delay"]}


def test_reload_failure_keeps_previous_model(client, load_model):
    load_model.side_effect = Exception("MLflow error")
    response = client.post("/reload")
    assert response.status_code == 502
    assert "MLflow error" in response.json()["detail"]
    assert client.get("/health").json()["model_loaded"] is True
    assert client.post("/classify", json={"instances": [flight()]}).status_code == 200


# --- /model-info ------------------------------------------------------------------

def test_model_info(client):
    with patch("mlflow.MlflowClient") as mlflow_client:
        mlflow_client.return_value.get_model_version_by_alias.return_value = Mock(version="3", run_id="abc123")
        response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json() == {
        "mode": "mlflow", "model_name": "flight_delay_model", "alias": "staging",
        "version": "3", "run_id": "abc123",
    }
    mlflow_client.return_value.get_model_version_by_alias.assert_called_once_with("flight_delay_model", "staging")


def test_model_info_mlflow_failure_returns_502(client):
    with patch("mlflow.MlflowClient") as mlflow_client:
        mlflow_client.return_value.get_model_version_by_alias.side_effect = Exception("not found")
        response = client.get("/model-info")
    assert response.status_code == 502
    assert "not found" in response.json()["detail"]
