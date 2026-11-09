# ---- Base Python image ----
FROM python:3.13-slim AS base

# Avoid pyc & flush output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ---- Install OS deps ----
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ---- Install uv ----
RUN pip install uv

# ---- Layout mirrors the repo so train_model.py finds PROJECT_ROOT=/app ----
# Build context: repo root (docker build -f src/training/Dockerfile .)
# Data is NOT baked in: mount the folder with train_flights.parquet (or data.csv) at /app/data.
WORKDIR /app
COPY src/training/ src/training/
COPY src/preprocessing/ src/preprocessing/
COPY src/eda/data_utils.py src/eda/data_utils.py

WORKDIR /app/src/training

# ---- Install dependencies (same as CI) ----
RUN uv sync --frozen

# ---- By default, run the CI training ----
ENTRYPOINT ["uv", "run", "python", "train_model.py"]
