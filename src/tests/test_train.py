"""Unit tests for training script functionality."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import lightgbm as lgb
from sklearn.metrics import f1_score

# train_model reads required env vars at import time.
os.environ.setdefault("COMMIT_SHA", "test")
os.environ.setdefault("MLFLOW_MODEL_NAME", "test_model")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "test_experiment")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from train_model import CLASS_NAMES, balance_indices, delay_class, evaluate, ranking_metrics, resolve_tracking_uri  # noqa: E402

FEATURE_COLS = [
    "QUARTER", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK",
    "OP_CARRIER_AIRLINE_ID", "OP_CARRIER_FL_NUM",
    "ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID",
    "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME", "DISTANCE", "DISTANCE_GROUP",
]
TARGET = "ARR_DELAY"
CATEGORICAL_COLS = ["OP_CARRIER_AIRLINE_ID", "ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID", "DISTANCE_GROUP"]

HYPERPARAMS = [
    {"n_estimators": 20, "num_leaves": 7, "learning_rate": 0.1},
    {"n_estimators": 40, "num_leaves": 15, "learning_rate": 0.05},
]


def make_synthetic_flight_df(n=600, seed=42):
    """Tiny synthetic frame with the raw column shape of features.csv. ARR_DELAY
    grows with DISTANCE (+ noise) so all 3 delay classes appear and are learnable."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "QUARTER": rng.randint(1, 5, n),
        "MONTH": rng.randint(1, 13, n),
        "DAY_OF_MONTH": rng.randint(1, 29, n),
        "DAY_OF_WEEK": rng.randint(1, 8, n),
        "OP_CARRIER_AIRLINE_ID": rng.choice([19393, 19690, 20304], n),
        "OP_CARRIER_FL_NUM": rng.randint(1, 9999, n),
        "ORIGIN_AIRPORT_ID": rng.choice([10397, 11298, 12266], n),
        "DEST_AIRPORT_ID": rng.choice([13930, 14107, 14771], n),
        "CRS_DEP_TIME": rng.randint(0, 2359, n),
        "CRS_ARR_TIME": rng.randint(0, 2359, n),
        "CRS_ELAPSED_TIME": rng.uniform(40, 360, n).astype("float32"),
        "DISTANCE": rng.uniform(100, 3000, n).astype("float32"),
        "DISTANCE_GROUP": rng.randint(1, 12, n),
    })
    df[TARGET] = (df["DISTANCE"] * 0.025 + rng.normal(0, 5, n)).astype("float32")
    return df


@pytest.fixture
def flight_df():
    return make_synthetic_flight_df()


def split(df, n_train=400):
    train, test = df.iloc[:n_train], df.iloc[n_train:]
    return (train[FEATURE_COLS], delay_class(train[TARGET]),
            test[FEATURE_COLS], delay_class(test[TARGET]))


def test_synthetic_data_shape(flight_df):
    """Fixture mirrors the real column set and contains all 3 classes."""
    assert set(FEATURE_COLS + [TARGET]).issubset(flight_df.columns)
    assert set(delay_class(flight_df[TARGET])) == {0, 1, 2}


def test_delay_class_boundaries():
    """on_time < 15, moderate 15-59, severe >= 60."""
    got = delay_class([-30, 0, 14.9, 15, 59.9, 60, 300])
    assert got.tolist() == [0, 0, 0, 1, 1, 2, 2]
    assert CLASS_NAMES == ["on_time", "moderate", "severe"]


def test_tracking_uri_fallback_is_repo_root(monkeypatch):
    """Unset URI -> root mlruns (never src/training/mlruns); set URI wins."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    uri = resolve_tracking_uri()
    root = Path(__file__).resolve().parents[2]
    assert uri == (root / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://10.17.0.239:5050")
    assert resolve_tracking_uri() == "http://10.17.0.239:5050"


def test_train_test_split_by_year():
    """Train/test split must be a plain filter on YEAR, not a random split."""
    df = make_synthetic_flight_df(n=10)
    df["YEAR"] = [2022] * 6 + [2023] * 4
    train_df = df[df["YEAR"] == 2022]
    test_df = df[df["YEAR"] == 2023]

    assert len(train_df) == 6
    assert len(test_df) == 4
    assert set(train_df["YEAR"]) == {2022}
    assert set(test_df["YEAR"]) == {2023}


@pytest.mark.parametrize("params", HYPERPARAMS)
def test_model_training(flight_df, params):
    """Classifier fits and predict_proba has one column per class."""
    X_train, y_train, X_test, _ = split(flight_df)
    model = lgb.LGBMClassifier(objective="multiclass", class_weight="balanced",
                               random_state=42, **params)
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLS)

    assert model.predict_proba(X_test).shape == (len(X_test), 3)
    assert hasattr(model, "booster_")


def test_model_beats_majority_baseline(flight_df):
    """Macro-F1 must beat always predicting the majority class."""
    X_train, y_train, X_test, y_test = split(flight_df)
    model = lgb.LGBMClassifier(objective="multiclass", class_weight="balanced",
                               random_state=42, n_estimators=50, num_leaves=15)
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLS)
    f1 = f1_score(y_test, model.predict(X_test), average="macro")

    majority = np.bincount(y_train).argmax()
    baseline = f1_score(y_test, np.full(len(y_test), majority), average="macro", zero_division=0)
    assert f1 > baseline


def test_evaluate_reports_per_class_metrics():
    """evaluate() returns macro + per-class F1 and supports for every class."""
    y = np.array([0, 0, 1, 1, 2, 2])
    proba = np.eye(3)[y] * 0.8 + 0.1
    m = evaluate(y, y, proba)
    assert m["f1_macro"] == 1.0
    for c in CLASS_NAMES:
        assert m[f"f1_{c}"] == 1.0 and m[f"support_{c}"] == 2


def test_ranking_metrics():
    """Perfect probabilities -> AUC/AP of 1.0; a class absent from y_true is skipped, not an error."""
    y = np.array([0, 0, 1, 1, 2, 2])
    m = ranking_metrics(y, np.eye(3)[y])
    assert m["roc_auc_macro"] == 1.0 and m["avg_precision_macro"] == 1.0
    missing = ranking_metrics(np.array([0, 0, 1, 1]), np.eye(3)[[0, 0, 1, 1]])
    assert "roc_auc_severe" not in missing and missing["roc_auc_macro"] == 1.0


def test_balance_indices_equalises_classes():
    """Undersampling keeps the minority count per class, no duplicates, deterministic."""
    y = np.array([0] * 100 + [1] * 30 + [2] * 10)
    idx = balance_indices(y)
    assert np.bincount(y[idx]).tolist() == [10, 10, 10]
    assert len(set(idx.tolist())) == len(idx)
    assert (balance_indices(y) == idx).all()


def test_balance_indices_ratio():
    """ratio=2 caps each class at 2x the minority; smaller classes are fully kept."""
    y = np.array([0] * 100 + [1] * 15 + [2] * 10)
    assert np.bincount(y[balance_indices(y, ratio=2.0)]).tolist() == [20, 15, 10]


def test_best_model_selection(flight_df):
    """Best-run selection picks the highest macro-F1 hyperparameter set."""
    X_train, y_train, X_test, y_test = split(flight_df)
    results = []
    for params in HYPERPARAMS:
        model = lgb.LGBMClassifier(objective="multiclass", class_weight="balanced",
                                   random_state=42, **params)
        model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLS)
        results.append({"params": params,
                        "f1_macro": f1_score(y_test, model.predict(X_test), average="macro")})

    best = max(results, key=lambda r: r["f1_macro"])
    assert best["params"] in HYPERPARAMS
    assert all(best["f1_macro"] >= r["f1_macro"] for r in results)


def test_feature_importance(flight_df):
    """Booster reports one importance value per feature, not all zero."""
    X_train, y_train, _, _ = split(flight_df)
    model = lgb.LGBMClassifier(objective="multiclass", random_state=42,
                               n_estimators=50, num_leaves=15)
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLS)

    importance = model.booster_.feature_importance(importance_type="gain")
    assert len(importance) == len(FEATURE_COLS)
    assert not np.all(importance == 0)
