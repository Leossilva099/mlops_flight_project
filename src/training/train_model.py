"""CI-friendly training script for GitHub Actions."""
import os
import time
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for CI
import matplotlib.pyplot as plt
import lightgbm as lgb


COMMIT_SHA = os.getenv('COMMIT_SHA')
if not COMMIT_SHA:
    raise EnvironmentError("Missing required env var: COMMIT_SHA")

MODEL_NAME = os.getenv('MLFLOW_MODEL_NAME')
if not MODEL_NAME:
    raise EnvironmentError("Missing required env var: MLFLOW_MODEL_NAME")

EXP_NAME = os.getenv('MLFLOW_EXPERIMENT_NAME')
if not EXP_NAME:
    raise EnvironmentError("Missing required env var: MLFLOW_EXPERIMENT_NAME")

DEFAULT_CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "features.csv"
FEATURES_CSV_PATH = os.getenv("FEATURES_CSV_PATH", str(DEFAULT_CSV_PATH))
SAMPLE_FRAC = float(os.getenv("SAMPLE_FRAC", "0.10"))

TARGET = "ARR_DELAY"

# Baseline: raw columns only, no feature engineering (that's being built separately).
# Numeric/ID columns kept as-is; string duplicates of the same information
# (city names, state names, tail number, time blocks, raw FL_DATE) are dropped.
USECOLS = [
    "YEAR", "QUARTER", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK",
    "OP_CARRIER_AIRLINE_ID", "OP_CARRIER_FL_NUM",
    "ORIGIN_AIRPORT_ID", "ORIGIN_CITY_MARKET_ID", "ORIGIN_STATE_FIPS", "ORIGIN_WAC",
    "DEST_AIRPORT_ID", "DEST_CITY_MARKET_ID", "DEST_STATE_FIPS", "DEST_WAC",
    "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME", "DISTANCE", "DISTANCE_GROUP",
    TARGET,
]

DTYPES = {
    "YEAR": "int16", "QUARTER": "int8", "MONTH": "int8",
    "DAY_OF_MONTH": "int8", "DAY_OF_WEEK": "int8",
    "OP_CARRIER_AIRLINE_ID": "int32", "OP_CARRIER_FL_NUM": "int32",
    "ORIGIN_AIRPORT_ID": "int32", "ORIGIN_CITY_MARKET_ID": "int32",
    "ORIGIN_STATE_FIPS": "int16", "ORIGIN_WAC": "int16",
    "DEST_AIRPORT_ID": "int32", "DEST_CITY_MARKET_ID": "int32",
    "DEST_STATE_FIPS": "int16", "DEST_WAC": "int16",
    "CRS_DEP_TIME": "int16", "CRS_ARR_TIME": "int16",
    "CRS_ELAPSED_TIME": "float32", "DISTANCE": "float32",
    "DISTANCE_GROUP": "int8", TARGET: "float32",
}

# Already-numeric ID columns to treat as native LightGBM categoricals.
CATEGORICAL_COLS = [
    "OP_CARRIER_AIRLINE_ID", "ORIGIN_AIRPORT_ID", "ORIGIN_CITY_MARKET_ID",
    "ORIGIN_STATE_FIPS", "ORIGIN_WAC",
    "DEST_AIRPORT_ID", "DEST_CITY_MARKET_ID", "DEST_STATE_FIPS", "DEST_WAC",
    "DISTANCE_GROUP",
]

# Hyperparameter sweep: 3 combinations of n_estimators, num_leaves, learning_rate.
#Experiments setup to run in CI
HYPERPARAMS = [
    {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1},
    {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.05},
    {"n_estimators": 300, "num_leaves": 63, "learning_rate": 0.1},
]


def load_flight_data():
    """Load features.csv in chunks, sampling a fraction of each chunk.

    The file is not shuffled (consecutive rows are the same flight/route),
    so sampling must happen per-chunk before concatenation rather than via
    nrows/head, or the sample would be biased toward a few routes/dates.
    """
    chunks = []
    for chunk in pd.read_csv(
        FEATURES_CSV_PATH, usecols=USECOLS, dtype=DTYPES, chunksize=1_000_000
    ):
        if SAMPLE_FRAC < 1.0:
            chunk = chunk.sample(frac=SAMPLE_FRAC, random_state=42)
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    return df.dropna(subset=[TARGET])


def train_model():
    """Train a LightGBM flight-delay regressor and log results to MLflow."""
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5050")
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(EXP_NAME)

    print(f"Loading {FEATURES_CSV_PATH} (sample_frac={SAMPLE_FRAC})...")
    df = load_flight_data()

    # Dense-code the categorical ID columns (airport/carrier IDs aren't
    # consecutive) so LightGBM doesn't warn about sparse category codes.
    for col in CATEGORICAL_COLS:
        df[col] = pd.factorize(df[col])[0].astype("int32")

    train_df = df[df["YEAR"] == 2022].drop(columns=["YEAR"])
    test_df = df[df["YEAR"] == 2023].drop(columns=["YEAR"])

    feature_cols = [c for c in train_df.columns if c != TARGET]
    X_train, y_train = train_df[feature_cols], train_df[TARGET]
    X_test, y_test = test_df[feature_cols], test_df[TARGET]

    print(f"n_train={len(X_train)}, n_test={len(X_test)}, n_features={len(feature_cols)}")

    baseline_pred = np.full(len(y_test), y_train.mean())
    baseline_mae = mean_absolute_error(y_test, baseline_pred)
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

    client = MlflowClient()
    best_rmse = float("inf")
    best_run_id = None
    best_params = None

    # Group the hyperparameter sweep under one parent run so the 3 child
    # runs show up nested together in the MLflow UI instead of as 3
    # unrelated rows.
    sweep_name = f"sweep_sf{SAMPLE_FRAC}_{COMMIT_SHA[:8]}"
    with mlflow.start_run(run_name=sweep_name):
        mlflow.set_tags({
            "model_type": "lightgbm",
            "target": TARGET,
            "train_year": "2022",
            "test_year": "2023",
        })
        mlflow.log_param("sample_frac", SAMPLE_FRAC)

        for params in HYPERPARAMS:
            run_name = f"n{params['n_estimators']}_leaves{params['num_leaves']}_lr{params['learning_rate']}"
            with mlflow.start_run(run_name=run_name, nested=True) as run:
                print(f"Training model with {params}")
                mlflow.set_tags({"model_type": "lightgbm", "target": TARGET})
                model = lgb.LGBMRegressor(random_state=42, **params)

                start = time.time()
                model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLS)
                fit_seconds = time.time() - start

                preds = model.predict(X_test)
                mae = mean_absolute_error(y_test, preds)
                rmse = np.sqrt(mean_squared_error(y_test, preds))
                r2 = r2_score(y_test, preds)

                print(f"  MAE: {mae:.4f}  RMSE: {rmse:.4f}  R2: {r2:.4f}")

                mlflow.log_params(params)
                mlflow.log_params({
                    "sample_frac": SAMPLE_FRAC,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "n_features": len(feature_cols),
                })
                mlflow.log_metrics({
                    "mae": mae,
                    "rmse": rmse,
                    "r2": r2,
                    "baseline_mae": baseline_mae,
                    "baseline_rmse": baseline_rmse,
                    "fit_seconds": fit_seconds,
                })

                fig, ax = plt.subplots(figsize=(8, 6))
                lgb.plot_importance(model.booster_, importance_type="gain", ax=ax, max_num_features=15)
                mlflow.log_figure(fig, f"feature_importance_{run.info.run_id}.png")
                plt.close(fig)

                signature = mlflow.models.infer_signature(X_train, model.predict(X_train))
                mlflow.lightgbm.log_model(
                    model,
                    name="model",
                    signature=signature,
                    input_example=X_train.head(5),
                )

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_run_id = run.info.run_id
                    best_params = params

        mlflow.set_tag("best_run_id", best_run_id)
        mlflow.log_metric("best_rmse", best_rmse)

    # Tag the winning child run so it's identifiable at a glance in the UI.
    client.set_tag(best_run_id, "best_model", "true")

    # Register the best model
    print(f"\nBest model: {best_params}, rmse={best_rmse:.4f}")
    print(f"Best run ID: {best_run_id}")

    model_uri = f"runs:/{best_run_id}/model"

    try:
        registered_model = mlflow.register_model(model_uri, MODEL_NAME)
        print(f"Registered model version: {registered_model.version}")

        try:
            client.update_model_version(
                name=MODEL_NAME,
                version=registered_model.version,
                description=(
                    f"LightGBM baseline, params={best_params}, "
                    f"test_rmse={best_rmse:.2f} (mean-baseline_rmse={baseline_rmse:.2f}), "
                    f"run_id={best_run_id}"
                ),
            )
        except Exception as desc_err:
            # Known limitation of the local file-based MLflow registry
            # (MLflow 3.x) when a logged model has linked metrics; harmless
            # to skip, aliasing below is what actually matters.
            print(f"WARNING: could not set model version description: {desc_err}")

        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="staging",
            version=registered_model.version,
        )
        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias=COMMIT_SHA,
            version=registered_model.version,
        )

        print(f"✓ Model version {registered_model.version} promoted to staging")

    except Exception as e:
        print(f"ERROR: Failed to register/promote model: {e}")
        print(f"Model URI: {model_uri}")
        print(f"MLflow tracking URI: {os.getenv('MLFLOW_TRACKING_URI')}")
        raise  # Re-raise to fail the CI pipeline if registration fails

    return best_run_id, best_rmse, baseline_rmse


if __name__ == "__main__":
    print("Starting CI model training...")
    run_id, rmse, baseline_rmse = train_model()
    print(f"\nTraining complete!")
    print(f"Best run ID: {run_id}")
    print(f"Best RMSE: {rmse:.4f} (mean-baseline RMSE: {baseline_rmse:.4f})")

    # Sanity floor: the model must beat predicting the historical mean delay.
    assert rmse < baseline_rmse, f"Model RMSE {rmse:.4f} did not beat mean-baseline RMSE {baseline_rmse:.4f}"
    print("✓ Model beats mean-baseline")
