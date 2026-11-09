#!/bin/bash
# Start MLflow server with all hosts allowed
exec mlflow server \
  --host 0.0.0.0 \
  --port 5050 \
  --backend-store-uri sqlite:////mlflow/mlflow.db \
  --artifacts-destination /mlflow/mlruns \
  --serve-artifacts \
  --allowed-hosts '*' \
  --cors-allowed-origins "${CORS_ALLOWED_ORIGINS}"