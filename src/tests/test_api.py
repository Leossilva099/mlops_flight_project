"""Unit tests for the FastAPI serving app. MLflow is always mocked."""
import json
import math
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import FLIGHT_FIELDS, app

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
def env(monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "flight_delay_model")
    monkeypatch.setenv("MODEL_ALIAS", "staging")
    monkeypatch.delenv("SERVING_DUMMY_MODE", raising=False)
    monkeypatch.delenv("PREDICT_CHUNK_SIZE", raising=False)
    return monkeypatch


@pytest.fixture
def mock_model():
    model = Mock()
    model.predict.side_effect = label_by_origin
    return model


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
    assert client.get("/health").json() == {"status": "healthy", "mode": "mlflow", "model_loaded": True}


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
        assert dummy_client.get("/health").json() == {"status": "healthy", "mode": "dummy", "model_loaded": True}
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
    assert list(frame.columns) == list(FLIGHT_FIELDS)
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
    # Non-object records reach the model as all-NaN rows.
    assert model_frame(mock_model).iloc[1:6].isna().all().all()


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
