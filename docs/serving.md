# Inference service (serving)

## Purpose

The FastAPI service answers the course evaluation server's `/classify` requests. It keeps every
prediction, together with the labels that arrive later, so that monitoring and the replay gate can
use them.

## Inputs and outputs

| | What |
|---|---|
| Input | `POST /classify` with raw BTS records that hold only fields known before departure, and `POST /labels` with the true labels, which arrive later |
| Input | The model `models:/<MLFLOW_MODEL_NAME>@<MODEL_ALIAS>`, loaded from MLflow at startup |
| Output | One label per record, in input order: `on_time`, `moderate_delay` or `severe_delay` |
| Output | Rows in the SQLite prediction store (`/data/serving.db`) |

Code: `src/serving/app.py` (API) and `src/serving/store.py` (store). Image: `src/serving/Dockerfile`.

## Endpoints

| Method and path | Purpose | Responses |
|---|---|---|
| `POST /classify` | Batch classification | 200; 422 for a malformed body; 503 if no model is loaded; 500 if prediction fails |
| `POST /labels` | Receive delayed ground truth for an earlier request | 200 `{"status": "received", "matched": n}`; 503 without a store |
| `GET /health` | Liveness, and whether the model and the store are available | 200 |
| `GET /model-info` | Name, alias, resolved version and `run_id` | 200; 502 if MLflow cannot be reached |
| `POST /reload` | Reload the model behind the alias (for example after a promotion) | 200; 502 on failure, while the previous model stays loaded |

### `/classify` contract

Request: the records go in `instances`, using the BTS field names. `request_id` and `mode` are optional.
The evaluator sends them, and they are used to join labels and to keep live traffic apart from test traffic.

```json
{
  "request_id": "round-3-batch-17",
  "mode": "live",
  "instances": [
    {"FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "DL", "TAIL_NUM": "N123DL",
     "ORIGIN": "ATL", "DEST": "JFK", "CRS_DEP_TIME": 1435, "CRS_ARR_TIME": 1705,
     "CRS_ELAPSED_TIME": 150, "DISTANCE": 760, "MONTH": 5, "DAY_OF_MONTH": 15, "DAY_OF_WEEK": 4}
  ]
}
```

Response:

```json
{"classifications": ["on_time"]}
```

### `/labels` payload

```json
{"request_id": "round-3-batch-17", "mode": "live",
 "labels": ["moderate_delay"], "outcomes": [{"ARR_DELAY": 27}]}
```

Labels are matched to predictions by `(request_id, position)`. A label for an unknown request is
still stored, in `label_deliveries`, and still answered with 200, so the evaluator never sees a
failure. Each `outcomes[i].ARR_DELAY` is copied into `flight_schedule`, which feeds the recency
features.

## How it works

1. **Validation and coercion** (`records_to_frame`) runs at two levels:
   - **The request.** The body must be an object with a non-empty `instances` list; otherwise the
     API returns 422 with the Pydantic error, which points at the field.
   - **Each record.** Every one of the 36 BTS fields is coerced to its type. A wrong type, a
     non-finite number, a missing field or a record that is not a dict turns into NaN; it never
     raises an error. **One bad record therefore never rejects the batch.** Unknown fields are ignored.
2. **Unseen categories.** A new carrier or airport becomes NaN in the model's frozen category
   list (`FlightDelayModel`), and LightGBM routes it as missing.
3. **Live context features** are added from the store's flight history (see below).
4. **Chunked prediction.** Records are predicted in chunks of `PREDICT_CHUNK_SIZE` (default
   10,000). This bounds memory on large batches and keeps the input order.
5. **Output check.** The model must return exactly one valid label per record. Anything else
   returns 500 instead of a wrong answer.
6. **Storage.** Every record is stored with the prediction and the model version. If storing
   fails, the error is logged and the client still gets its answer.

### Live context features

The rotation and recency features need the aircraft's other legs and the realized delays of earlier
days. `attach_context` reads them from the store's `flight_schedule` table, from the request's
earliest date minus `max(ROTATION_LOOKBACK_DAYS, RECENCY_WINDOW_DAYS)` days, filtered by `mode`.
It then calls the same `rotation.py` / `recency.py` as training. If the store is unavailable, the
features are computed from the request alone.

### Prediction store schema (SQLite, WAL mode)

| Table | Holds |
|---|---|
| `predictions` | One row per classified record: `request_id`, `mode`, `position`, `fl_date`, `carrier`, `origin`, `dest`, the raw `instance` (JSON), `prediction`, `model_version`, and later `label`, `outcome`, `labeled_at` |
| `label_deliveries` | Every `/labels` payload as received, with the count of matched rows |
| `flight_schedule` | Scheduled legs per `(mode, fl_date, tail)` plus the realized `arr_delay` once known; used as the context for features |

The store migrates older databases in place (adding missing columns, backfilling `flight_schedule`).

## Decisions and rationale

- **FastAPI and Pydantic.** Request validation and 422 responses come for free, the OpenAPI docs
  are served at `/docs`, and uvicorn is a light ASGI server.
- **Lenient per-record handling.** The assignment requires that unseen or invalid values cause no
  unexpected failures. Rejecting a whole batch because one field is malformed would lose every
  other prediction in it.
- **The model comes from the registry by alias, not baked into the image.** One image serves any
  model version. Promotion and rollback move an alias and call `POST /reload` or redeploy.
- **Storing predictions inside the API.** Monitoring with delayed labels needs the exact inputs
  and predictions, so the API that makes the predictions is the one that records them.
- **A hardened image.** It uses a multi-stage build (no `uv` or build tools at runtime), excludes
  test-only dependencies, runs as the non-root user `app` (uid 10001), has a Docker `HEALTHCHECK`
  on `/health`, and installs `libgomp1` for LightGBM.

## Configuration

| Env var | Required | Default | Effect |
|---|---|---|---|
| `MLFLOW_MODEL_NAME` | yes | – | Registered model name |
| `MODEL_ALIAS` | yes | – | `production` in prod, `<sha>` in CD tests |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | for MLflow mode | – | Registry access |
| `SERVING_DUMMY_MODE` | no | false | `true`: always `on_time`, never contacts MLflow (for local runs and tests) |
| `PREDICT_CHUNK_SIZE` | no | 10000 | Rows per prediction chunk |
| `SERVING_DB_PATH` | no | `/data/serving.db` | Prediction store location |

## Run / verify

Run locally in dummy mode (no MLflow needed):

```bash
uv sync --project src/serving
```

```bash
cd src/serving && SERVING_DUMMY_MODE=true MLFLOW_MODEL_NAME=flight-model MODEL_ALIAS=production SERVING_DB_PATH=/tmp/serving.db PYTHONPATH=.. uv run uvicorn app:app --port 8080
```

`PYTHONPATH=..` makes `src/preprocessing` importable, the same way the image puts `rotation.py`
and `recency.py` next to `app.py`.

```bash
curl -s -X POST localhost:8080/classify -H 'Content-Type: application/json' -d '{"instances":[{"FL_DATE":"2025-05-15","OP_UNIQUE_CARRIER":"DL","ORIGIN":"ATL","DEST":"JFK","CRS_DEP_TIME":1435}]}'
```

Build and run the image with a real model:

```bash
docker build -f src/serving/Dockerfile -t serving:local .
```

```bash
docker run -p 8080:8080 -v /tmp/serving-data:/data -e MLFLOW_TRACKING_URI -e MLFLOW_TRACKING_USERNAME -e MLFLOW_TRACKING_PASSWORD -e MLFLOW_MODEL_NAME -e MODEL_ALIAS=production serving:local
```

## Limitations

- **One uvicorn worker and one SQLite writer.** This is enough for the evaluation load, but the
  service does not scale horizontally.
- **Recency features are empty until labels arrive** (see [data.md](data.md#limitations)).
- **No authentication on the API.** The VM is only reachable inside DEI's network.
