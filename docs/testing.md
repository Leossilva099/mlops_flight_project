# Testing

## Purpose

This page lists the automated tests, what each suite protects, and how to run it. Every suite is
in `src/tests/`.

## Suites

| Suite | Kind | Runs in CI | What it protects |
|---|---|---|---|
| `test_api.py` | Unit, FastAPI `TestClient` with a mocked model and a temporary SQLite store | WF1 | Startup: fails without the required env vars, survives a model that cannot load, dummy mode. `/classify`: keeps the order across chunks, gives the model fixed columns and dtypes, turns missing, unknown and bad values into NaN, never lets one bad record reject the batch, returns 422 for a malformed body, returns 500 for bad model output. Store: saves every instance, records the model version, migrates old databases, keeps answering when the store fails. `/labels`: joins on `(request_id, position)`, accepts retries and unknown requests. `/reload` and `/model-info` |
| `test_train.py` | Unit, synthetic flights | WF1 | Label coding; MLflow URI fallback; split by year; training and best-model selection; beats the majority baseline; per-class and ranking metrics; balancing; feature importance; hhmm conversion identical to preprocessing; the pyfunc wrapper returns valid labels for raw input and survives NaN, unseen categories and missing columns; `YEAR` kept for the split; sampling per year |
| `test_e2e.py` | End-to-end, against a running container (HTTP) | WF2, against the newly trained real model | Health; model loaded; `/model-info`; batch classification and order; large batches over several chunks; bad records; 422 cases; concurrent requests; store available; labels joined to an earlier classify; unknown label deliveries; `/reload` |
| `test_monitor.py` | Unit, synthetic SQLite stores | WF1 | hhmm conversion; PSI is quiet for the same distribution and large after a shift; edge bins; categorical PSI; only live rows count; macro-F1; each alarm's rule (two days in a row, drop below the recent median, no alarm on unlabelled or in-progress days, mix jump fires once, only 3 alarm types); subgroup ranking; `--days` window; alarms JSON; Prometheus format and escaping; per-version report |
| `test_notify.py` | Unit, mocked GitHub API | WF1 | Issue titles; no duplicate issues; one issue per title; body content; existing label handling; pagination; dry run |

## Run / verify

```bash
uv sync
```

```bash
uv sync --project src/serving
```

```bash
uv run --project src/serving pytest src/tests/test_api.py
```

```bash
uv run pytest src/tests/test_train.py
```

```bash
uv run --project src/serving pytest src/tests/test_monitor.py src/tests/test_notify.py
```

E2E tests need a running service. `SERVING_BASE_URL` defaults to `http://localhost:8080`. Start
the service first, for example in dummy mode as described in
[serving.md](serving.md#run--verify), then run:

```bash
uv run --project src/serving pytest src/tests/test_e2e.py
```

## Decisions and rationale

- **All unit suites run in CI on every push and PR**, before any image is built, so a broken contract never reaches
  a registry.
- **The E2E tests run against the real candidate model** in WF2, inside the serving image that
  will be promoted. This catches problems that unit tests with a mocked model cannot see: loading
  from MLflow, the bundled feature code, and the image's dependencies.
- **Synthetic data in unit tests.** The suites need neither DVC data nor MLflow, so they run on a
  GitHub-hosted runner in seconds.

## Limitations

- **A bare `pytest` also collects `test_e2e.py`** (`testpaths = src/tests`), and those tests fail
  without a running service. Pass the file paths, as above, to run only the unit suites.
- **No coverage measurement.** Coverage is not measured, and there are no load or performance tests.
