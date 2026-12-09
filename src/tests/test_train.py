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
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "training"))
sys.path.insert(0, str(ROOT / "src"))  # for `eda`, imported by the preprocessing module
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))

import data_preprocessing  # noqa: E402
import flight_model  # noqa: E402
from flight_model import CATEGORICAL_COLS, MODEL_FEATURES, FlightDelayModel  # noqa: E402
import train_model  # noqa: E402
from train_model import CLASS_NAMES, balance_indices, evaluate, label_codes, ranking_metrics, resolve_tracking_uri  # noqa: E402

FEATURE_COLS = MODEL_FEATURES
TARGET = "ARR_DELAY_SEVERITY"

HYPERPARAMS = [
    {"n_estimators": 20, "num_leaves": 7, "learning_rate": 0.1},
    {"n_estimators": 40, "num_leaves": 15, "learning_rate": 0.05},
]
CARRIERS, AIRPORTS = ["AA", "DL", "UA"], ["JFK", "LAX", "ORD", "ATL"]


def make_synthetic_flight_df(n=600, seed=42):
    """Tiny frame shaped like data/train_flights.parquet (preprocessing output). Delay
    grows with DISTANCE (+ noise) so all 3 classes appear and are learnable."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "MONTH": rng.randint(1, 13, n),
        "DAY_OF_MONTH": rng.randint(1, 29, n),
        "DAY_OF_WEEK": rng.randint(1, 8, n),
        "OP_UNIQUE_CARRIER": pd.Categorical(rng.choice(CARRIERS, n)),
        "ORIGIN": pd.Categorical(rng.choice(AIRPORTS, n)),
        "DEST": pd.Categorical(rng.choice(AIRPORTS, n)),
        "CRS_DEP_TIME_MINUTES": rng.randint(0, 1440, n).astype("float32"),
        "CRS_ARR_TIME_MINUTES": rng.randint(0, 1440, n).astype("float32"),
        "CRS_ELAPSED_TIME": rng.uniform(40, 360, n).astype("float32"),
        "DISTANCE": rng.uniform(100, 3000, n).astype("float32"),
        "ORIGIN_DEP_HOUR_VOL": rng.uniform(0, 40, n).astype("float32"),
        "DEST_ARR_HOUR_VOL": rng.uniform(0, 40, n).astype("float32"),
        "SCHED_PADDING_MIN": rng.uniform(-20, 20, n).astype("float32"),
        "TE_ROUTE_MOD": rng.uniform(0, 0.3, n).astype("float32"),
        "TE_ROUTE_SEV": rng.uniform(0, 0.15, n).astype("float32"),
        "TE_ORIGIN_HOUR_MOD": rng.uniform(0, 0.3, n).astype("float32"),
        "TE_ORIGIN_HOUR_SEV": rng.uniform(0, 0.15, n).astype("float32"),
        "HOUR_SIN": rng.uniform(-1, 1, n).astype("float32"),
        "HOUR_COS": rng.uniform(-1, 1, n).astype("float32"),
        "DOW_SIN": rng.uniform(-1, 1, n).astype("float32"),
        "DOW_COS": rng.uniform(-1, 1, n).astype("float32"),
        "MONTH_SIN": rng.uniform(-1, 1, n).astype("float32"),
        "MONTH_COS": rng.uniform(-1, 1, n).astype("float32"),
        "DOY_SIN": rng.uniform(-1, 1, n).astype("float32"),
        "DOY_COS": rng.uniform(-1, 1, n).astype("float32"),
        "IS_WEEKEND": rng.randint(0, 2, n).astype("float32"),
        "EVENING_BANK": rng.randint(0, 2, n).astype("float32"),
        "JULY4_WINDOW": rng.randint(0, 2, n).astype("float32"),
        "THANKSGIVING_WINDOW": rng.randint(0, 2, n).astype("float32"),
        "CHRISTMAS_WINDOW": rng.randint(0, 2, n).astype("float32"),
        "LEG_NUM_DAY": rng.randint(1, 6, n).astype("int16"),
        "LEGS_TODAY": rng.randint(1, 6, n).astype("int16"),
        "SCHED_TURNAROUND_MIN": rng.uniform(30, 180, n).astype("float32"),
        "CUM_ELAPSED_TIME": rng.uniform(0, 900, n).astype("float32"),
        "CUM_DISTANCE": rng.uniform(0, 4000, n).astype("float32"),
        "PREV_LEG_ELAPSED_TIME": rng.uniform(40, 360, n).astype("float32"),
        "PREV_LEG_ORIGIN": pd.Categorical(rng.choice(AIRPORTS, n)),
        "PREV_LEG_DEST": pd.Categorical(rng.choice(AIRPORTS, n)),
        "PREV_LEG_DISTANCE": rng.uniform(100, 3000, n).astype("float32"),
        "REPOSITIONED": rng.randint(0, 2, n).astype("float32"),
        "H_TAIL_ARR_MEAN_3D": rng.normal(5, 20, n).astype("float32"),
        "H_TAIL_DELAY_RATE_7D": rng.uniform(0, 0.4, n).astype("float32"),
        "H_TAIL_LAST_LEG_ARR_DELAY": rng.normal(5, 25, n).astype("float32"),
        "H_TAIL_TURN_MEAN_7D": rng.uniform(30, 120, n).astype("float32"),
        "H_TURN_VS_TAIL_MEAN": rng.normal(0, 15, n).astype("float32"),
        "H_ORIGIN_HOUR_ARR_MEAN_7D": rng.normal(8, 10, n).astype("float32"),
        "H_DEST_HOUR_ARR_MEAN_7D": rng.normal(8, 10, n).astype("float32"),
        "H_ORIGIN_DAY_ARR_MEAN_7D": rng.normal(8, 10, n).astype("float32"),
        "H_ROUTE_HOUR_ARR_MEAN_7D": rng.normal(8, 10, n).astype("float32"),
        "H_CARRIER_HOUR_ARR_MEAN_7D": rng.normal(8, 10, n).astype("float32"),
        "H_CARRIER_ROUTE_ARR_MEAN_7D": rng.normal(8, 10, n).astype("float32"),
        "H_ORIGIN_HOUR_SHARE_7D": rng.uniform(0, 0.3, n).astype("float32"),
    })
    delay = df["DISTANCE"] * 0.025 + rng.normal(0, 5, n)
    df[TARGET] = pd.cut(delay, [-np.inf, 15, 60, np.inf], labels=CLASS_NAMES, right=False)
    return df


def split(df, n_train=400):
    train, test = df.iloc[:n_train], df.iloc[n_train:]
    return (train[FEATURE_COLS], label_codes(train[TARGET]),
            test[FEATURE_COLS], label_codes(test[TARGET]))


@pytest.fixture
def flight_df():
    return make_synthetic_flight_df()


def test_synthetic_data_shape(flight_df):
    """Fixture mirrors the real column set and contains all 3 classes."""
    assert set(FEATURE_COLS + [TARGET]).issubset(flight_df.columns)
    assert set(label_codes(flight_df[TARGET])) == {0, 1, 2}


def test_label_codes_follow_class_names():
    """Class ids follow CLASS_NAMES, i.e. the labels the API must return."""
    assert CLASS_NAMES == ["on_time", "moderate_delay", "severe_delay"]
    assert label_codes(["severe_delay", "on_time", "moderate_delay"]).tolist() == [2, 0, 1]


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
    assert "roc_auc_severe_delay" not in missing and missing["roc_auc_macro"] == 1.0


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


def _raw_bts(df):
    """Rebuild raw BTS columns (HHMM times) from a processed frame, like the API would send."""
    raw = df[["MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST",
              "CRS_ELAPSED_TIME", "DISTANCE"]].copy()
    raw = raw.astype({c: object for c in CATEGORICAL_COLS if c in raw.columns})
    for src, dst in (("CRS_DEP_TIME_MINUTES", "CRS_DEP_TIME"), ("CRS_ARR_TIME_MINUTES", "CRS_ARR_TIME")):
        raw[dst] = (df[src] // 60 * 100 + df[src] % 60).astype(float)
    return raw


@pytest.fixture
def served_model(flight_df):
    X_train, y_train, _, _ = split(flight_df)
    model = lgb.LGBMClassifier(objective="multiclass", random_state=42, n_estimators=20, num_leaves=7)
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLS)
    return FlightDelayModel(model, {c: flight_df[c].cat.categories.tolist() for c in CATEGORICAL_COLS})


def test_hhmm_matches_preprocessing():
    """The serving copy of hhmm_to_minutes must behave exactly like the preprocessing one."""
    values = pd.Series([0, 5, 59, 100, 1435, 2359, 2400, 2460, 2500, -5, np.nan])
    pd.testing.assert_series_equal(flight_model.hhmm_to_minutes(values), data_preprocessing.hhmm_to_minutes(values))


def test_wrapper_returns_valid_labels_for_raw_input(flight_df, served_model):
    raw = _raw_bts(flight_df.iloc[400:])
    out = served_model.predict(None, raw)
    assert len(out) == len(raw) and set(out) <= set(CLASS_NAMES)


def test_wrapper_survives_nan_unseen_categories_and_missing_columns(served_model):
    raw = pd.DataFrame([
        {"MONTH": 3, "OP_UNIQUE_CARRIER": "ZZ", "ORIGIN": "XXX", "DEST": None, "CRS_DEP_TIME": 9999, "DISTANCE": "bad"},
        {},
        {"MONTH": np.nan, "ORIGIN": "JFK", "DEST": "LAX", "CRS_DEP_TIME": 1435, "CRS_ARR_TIME": 1800, "DISTANCE": 2475.0},
    ])
    out = served_model.predict(None, raw)
    assert len(out) == 3 and set(out) <= set(CLASS_NAMES)


def test_build_training_data_keeps_year_for_split():
    flights = pd.DataFrame({
        "FL_DATE": pd.to_datetime(["2022-05-01", "2023-05-01", "2021-05-01"]),
        "MONTH": 5, "DAY_OF_MONTH": 1, "DAY_OF_WEEK": 7,
        "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
        "CRS_DEP_TIME": 1435, "CRS_ARR_TIME": 1800, "CRS_ELAPSED_TIME": 360.0, "DISTANCE": 2475.0,
        "ARR_DELAY": [0.0, 70.0, 5.0],
    })
    out = data_preprocessing.build_training_data(flights, verbose=False)
    assert out["YEAR"].tolist() == [2022, 2023]
    assert out[TARGET].astype(str).tolist() == ["on_time", "severe_delay"]


def test_load_flight_data_samples_per_year(tmp_path, monkeypatch, flight_df):
    df = flight_df.assign(YEAR=[2022] * 400 + [2023] * 200)
    path = tmp_path / "train_flights.parquet"
    df.to_parquet(path)
    monkeypatch.setattr(train_model, "FEATURES_PARQUET_PATH", str(path))
    monkeypatch.setattr(train_model, "SAMPLE_FRAC", 0.5)
    out = train_model.load_flight_data()
    counts = out["YEAR"].value_counts().to_dict()
    assert set(counts) == {2022, 2023}
    assert 160 <= counts[2022] <= 240 and 80 <= counts[2023] <= 120
    assert all(out[c].dtype.name == "category" for c in CATEGORICAL_COLS)
