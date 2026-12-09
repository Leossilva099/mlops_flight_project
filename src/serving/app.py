import logging
import math
import os
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

try:
    from .store import PredictionStore
except ImportError:
    from store import PredictionStore

try:
    from preprocessing.recency import WINDOW_DAYS as RECENCY_WINDOW_DAYS, add_recency_features
    from preprocessing.rotation import LOOKBACK_DAYS, add_rotation_features
except ImportError:
    from recency import WINDOW_DAYS as RECENCY_WINDOW_DAYS, add_recency_features
    from rotation import LOOKBACK_DAYS, add_rotation_features

logger = logging.getLogger("uvicorn.error")

LABELS = ("on_time", "moderate_delay", "severe_delay")
Label = Literal["on_time", "moderate_delay", "severe_delay"]

NUMERIC, CATEGORICAL = "numeric", "categorical"

FLIGHT_FIELDS = {
    "YEAR": NUMERIC,
    "QUARTER": NUMERIC,
    "MONTH": NUMERIC,
    "DAY_OF_MONTH": NUMERIC,
    "DAY_OF_WEEK": NUMERIC,
    "FL_DATE": CATEGORICAL,
    "OP_UNIQUE_CARRIER": CATEGORICAL,
    "OP_CARRIER_AIRLINE_ID": NUMERIC,
    "OP_CARRIER": CATEGORICAL,
    "TAIL_NUM": CATEGORICAL,
    "OP_CARRIER_FL_NUM": NUMERIC,
    "ORIGIN_AIRPORT_ID": NUMERIC,
    "ORIGIN_AIRPORT_SEQ_ID": NUMERIC,
    "ORIGIN_CITY_MARKET_ID": NUMERIC,
    "ORIGIN": CATEGORICAL,
    "ORIGIN_CITY_NAME": CATEGORICAL,
    "ORIGIN_STATE_ABR": CATEGORICAL,
    "ORIGIN_STATE_FIPS": NUMERIC,
    "ORIGIN_STATE_NM": CATEGORICAL,
    "ORIGIN_WAC": NUMERIC,
    "DEST_AIRPORT_ID": NUMERIC,
    "DEST_AIRPORT_SEQ_ID": NUMERIC,
    "DEST_CITY_MARKET_ID": NUMERIC,
    "DEST": CATEGORICAL,
    "DEST_CITY_NAME": CATEGORICAL,
    "DEST_STATE_ABR": CATEGORICAL,
    "DEST_STATE_FIPS": NUMERIC,
    "DEST_STATE_NM": CATEGORICAL,
    "DEST_WAC": NUMERIC,
    "CRS_DEP_TIME": NUMERIC,
    "DEP_TIME_BLK": CATEGORICAL,
    "CRS_ARR_TIME": NUMERIC,
    "ARR_TIME_BLK": CATEGORICAL,
    "CRS_ELAPSED_TIME": NUMERIC,
    "DISTANCE": NUMERIC,
    "DISTANCE_GROUP": NUMERIC,
}

DEFAULT_CHUNK_SIZE = 10_000
DEFAULT_DB_PATH = "/data/serving.db"
TRUE_VALUES = {"1", "true", "yes"}


class ClassifyRequest(BaseModel):
    instances: list[Any] = Field(min_length=1)
    request_id: Any = None
    mode: Any = None


class ClassifyResponse(BaseModel):
    classifications: list[Label]


class DummyModel:

    def predict(self, frame: pd.DataFrame) -> list[str]:
        return ["on_time"] * len(frame)


def required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required env var: {name}")
    return value


def chunk_size() -> int:
    raw = os.getenv("PREDICT_CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE))
    try:
        size = int(raw)
    except ValueError:
        size = 0
    if size < 1:
        raise RuntimeError(f"PREDICT_CHUNK_SIZE must be a positive integer, got {raw!r}")
    return size


def model_uri(state) -> str:
    return f"models:/{state.model_name}@{state.model_alias}"


def load_model(model_uri: str):
    import mlflow.pyfunc

    return mlflow.pyfunc.load_model(model_uri=model_uri)


def model_version_of(state) -> str | None:
    try:
        from mlflow import MlflowClient

        return str(MlflowClient().get_model_version_by_alias(state.model_name, state.model_alias).version)
    except Exception:
        logger.warning("Could not resolve the version behind %s; predictions are stored without it",
                       model_uri(state), exc_info=True)
        return None


def open_store() -> PredictionStore | None:
    path = os.getenv("SERVING_DB_PATH", DEFAULT_DB_PATH)
    try:
        store = PredictionStore(path)
        logger.info("Storing predictions and labels in %s", path)
        return store
    except Exception:
        logger.exception("Could not open prediction store at %s; predictions will not be stored", path)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = app.state
    state.model_name = required_env("MLFLOW_MODEL_NAME")
    state.model_alias = required_env("MODEL_ALIAS")
    state.dummy = os.getenv("SERVING_DUMMY_MODE", "").strip().lower() in TRUE_VALUES
    state.chunk_size = chunk_size()
    state.model = None
    state.model_version = None
    state.store = open_store()

    if state.dummy:
        state.model = DummyModel()
        state.model_version = "dummy"
        logger.info("Dummy mode: every record is classified as on_time; MLflow is not contacted.")
    else:
        try:
            state.model = load_model(model_uri(state))
            state.model_version = model_version_of(state)
            logger.info("Loaded model %s (version %s)", model_uri(state), state.model_version)
        except Exception:
            logger.exception("Could not load model %s at startup", model_uri(state))
    yield


app = FastAPI(title="Flight delay severity classifier", lifespan=lifespan)


def to_number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return math.nan
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def to_category(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip() or np.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return str(value)
    return np.nan


def records_to_frame(records: list[Any]) -> pd.DataFrame:
    rows = [record if isinstance(record, dict) else {} for record in records]
    columns = {}
    for name, kind in FLIGHT_FIELDS.items():
        if kind == NUMERIC:
            columns[name] = pd.Series([to_number(row.get(name)) for row in rows], dtype="float64")
        else:
            columns[name] = pd.Series([to_category(row.get(name)) for row in rows], dtype="object")
    return pd.DataFrame(columns)


def as_labels(predictions: Any, expected: int) -> list[str]:
    if isinstance(predictions, pd.DataFrame):
        if predictions.shape[1] != 1:
            raise ValueError(f"model returned {predictions.shape[1]} output columns, expected 1")
        predictions = predictions.iloc[:, 0]
    values = np.asarray(predictions, dtype=object).ravel().tolist()
    if len(values) != expected:
        raise ValueError(f"model returned {len(values)} predictions for {expected} records")
    unknown = sorted({repr(value) for value in values if value not in LABELS})
    if unknown:
        raise ValueError(f"model returned unknown labels: {', '.join(unknown[:5])}")
    return [str(value) for value in values]


def attach_context(frame: pd.DataFrame, store: PredictionStore | None, mode: Any) -> pd.DataFrame:
    if store is None:
        return add_recency_features(add_rotation_features(frame), None)
    dates = pd.to_datetime(frame["FL_DATE"], errors="coerce").dropna()
    if dates.empty:
        return add_recency_features(add_rotation_features(frame), None)
    start = (dates.min() - pd.Timedelta(days=max(LOOKBACK_DAYS, RECENCY_WINDOW_DAYS))).date().isoformat()
    try:
        history = store.flight_history(None, start, dates.max().date().isoformat(), mode=mode)
    except Exception:
        logger.exception("Could not read flight history; computing context from the request only")
        history = None
    frame = add_rotation_features(frame, history)
    return add_recency_features(frame, history)


def predict_labels(model, frame: pd.DataFrame, chunk_size: int) -> list[str]:
    labels = []
    for start in range(0, len(frame), chunk_size):
        chunk = frame.iloc[start:start + chunk_size]
        labels.extend(as_labels(model.predict(chunk), len(chunk)))
    return labels


@app.get("/health")
def health(request: Request):
    state = request.app.state
    return {
        "status": "healthy",
        "mode": "dummy" if state.dummy else "mlflow",
        "model_loaded": state.model is not None,
        "storage": state.store is not None,
    }


@app.get("/model-info")
def model_info(request: Request):
    state = request.app.state
    info = {
        "mode": "dummy" if state.dummy else "mlflow",
        "model_name": state.model_name,
        "alias": state.model_alias,
    }
    if state.dummy:
        return info
    try:
        from mlflow import MlflowClient

        version = MlflowClient().get_model_version_by_alias(state.model_name, state.model_alias)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not query MLflow: {exc}")
    return {**info, "version": version.version, "run_id": version.run_id}


@app.post("/classify", response_model=ClassifyResponse)
def classify(body: ClassifyRequest, request: Request):
    state = request.app.state
    model, model_version = state.model, state.model_version
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. POST /reload to retry loading it.")
    try:
        frame = attach_context(records_to_frame(body.instances), state.store, body.mode)
        labels = predict_labels(model, frame, state.chunk_size)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    if state.store is not None:
        try:
            state.store.save_predictions(body.request_id, body.mode, body.instances, labels, model_version)
        except Exception:
            logger.exception("Could not store predictions for request %s", body.request_id)
    return ClassifyResponse(classifications=labels)


@app.post("/labels")
def receive_labels(body: dict[str, Any], request: Request):
    store = request.app.state.store
    if store is None:
        raise HTTPException(status_code=503, detail="Prediction store unavailable; labels not saved.")
    try:
        matched = store.save_labels(body)
    except Exception as exc:
        logger.exception("Could not store labels for request %s", body.get("request_id"))
        raise HTTPException(status_code=500, detail=f"Could not store labels: {exc}")
    return {"status": "received", "matched": matched}


@app.post("/reload")
def reload_model(request: Request):
    state = request.app.state
    if state.dummy:
        return {"message": "Dummy mode: nothing to reload."}
    try:
        model = load_model(model_uri(state))
    except Exception as exc:
        logger.exception("Could not reload model %s", model_uri(state))
        raise HTTPException(status_code=502, detail=f"Failed to load model {model_uri(state)}: {exc}")
    state.model_version = model_version_of(state)
    state.model = model
    return {"message": f"Model {model_uri(state)} reloaded successfully.", "model_version": state.model_version}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
