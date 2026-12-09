# Build context: repo root  (docker build -f src/serving/Dockerfile .)
# Only the serving app and the shared feature modules are copied; see .dockerignore.

# ---- Build stage: resolve runtime dependencies into /app/.venv ----
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Copied before the code so this layer stays cached until the lockfile changes.
# --no-dev leaves out the test-only packages (pytest, httpx, requests).
COPY src/serving/pyproject.toml src/serving/uv.lock src/serving/.python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# ---- Runtime stage: only the virtualenv and the app, no uv ----
FROM python:3.13-slim

# libgomp1: OpenMP runtime that LightGBM (the served model) needs; not in the slim image.
# /data holds the prediction store (SQLite); in production a host folder is mounted there.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app \
    && mkdir /data && chown app:app /data

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY src/serving/app.py src/serving/store.py ./
# Shared feature engineering, imported flat at runtime (`from rotation import ...`).
COPY src/preprocessing/rotation.py src/preprocessing/recency.py ./

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# MLflow's defaults (7 retries, exponential backoff) block startup for ~4 min
# when the tracking server is unreachable. Fail fast instead; the app starts
# without a model and POST /reload retries. Override with -e if needed.
ENV MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
    MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR=1 \
    MLFLOW_HTTP_REQUEST_TIMEOUT=20

USER app
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4)"]

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
