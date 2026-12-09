"""CI-friendly training script for GitHub Actions."""
import hashlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    balanced_accuracy_score, classification_report, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_recall_fscore_support,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for CI
import matplotlib.pyplot as plt
import lightgbm as lgb
import mlflow.pyfunc

from flight_model import CATEGORICAL_COLS, CLASS_NAMES, MODEL_FEATURES, TE_FEATURES, FlightDelayModel


COMMIT_SHA = os.getenv('COMMIT_SHA')
if not COMMIT_SHA:
    raise EnvironmentError("Missing required env var: COMMIT_SHA")

MODEL_NAME = os.getenv('MLFLOW_MODEL_NAME')
if not MODEL_NAME:
    raise EnvironmentError("Missing required env var: MLFLOW_MODEL_NAME")

EXP_NAME = os.getenv('MLFLOW_EXPERIMENT_NAME')
if not EXP_NAME:
    raise EnvironmentError("Missing required env var: MLFLOW_EXPERIMENT_NAME")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Output of src/preprocessing/data_preprocessing.py (mounted at /app/data in the training container).
FEATURES_PARQUET_PATH = os.getenv("FEATURES_PARQUET_PATH", str(PROJECT_ROOT / "data" / "train_flights.parquet"))
SAMPLE_FRAC = float(os.getenv("SAMPLE_FRAC", "0.10"))

TARGET = "ARR_DELAY_SEVERITY"  # on_time < 15 min, moderate_delay 15-59, severe_delay >= 60 (built by preprocessing)

# Balancing of the TRAINING set only (2022); the 2023 test set is never touched.
#   BALANCE_STRATEGY: "undersample" (default) | "none"
#   UNDERSAMPLE_RATIO: max rows per class = ratio * minority-class count (1.0 = fully balanced)
BALANCE_STRATEGY = os.getenv("BALANCE_STRATEGY", "none").lower()
if BALANCE_STRATEGY not in ("undersample", "none"):
    raise EnvironmentError(f"BALANCE_STRATEGY must be 'undersample' or 'none', got {BALANCE_STRATEGY!r}")
UNDERSAMPLE_RATIO = float(os.getenv("UNDERSAMPLE_RATIO", "1"))
# Balanced data makes class_weight redundant; keep it only when not resampling (env CLASS_WEIGHT overrides).
_cw = os.getenv("CLASS_WEIGHT", "none" if BALANCE_STRATEGY == "undersample" else "balanced").lower()
CLASS_WEIGHT = None if _cw == "none" else _cw
# Soft class weights: w = (N / (K * n_c)) ** alpha. 0 = off, 1 = fully balanced, 0.5 = mild.
WEIGHT_POWER = float(os.getenv("WEIGHT_POWER", "0"))
RANDOM_STATE = 42


def label_codes(labels):
    """Map label strings to class ids 0/1/2 following CLASS_NAMES."""
    return pd.Categorical(labels, categories=CLASS_NAMES).codes.astype("int64")


def file_md5(path):
    """MD5 of a data file: the same hash DVC records in dvc.lock (docs/DATA_VERSIONING.md)."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def resolve_tracking_uri():
    """MLFLOW_TRACKING_URI (the VM, from .env) or, if unset, the repo-root ./mlruns."""
    return os.getenv("MLFLOW_TRACKING_URI") or (Path(__file__).resolve().parents[2] / "mlruns").as_uri()

# Hyperparameter sweep: 3 combinations of n_estimators, num_leaves, learning_rate.
#Experiments setup to run in CI
HYPERPARAMS = [
    {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1},
    {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.05},
    {"n_estimators": 300, "num_leaves": 63, "learning_rate": 0.1},
]


def load_flight_data():
    """Load the preprocessed parquet (built from data.csv if missing), sampling SAMPLE_FRAC per year."""
    path = Path(FEATURES_PARQUET_PATH)
    required = [c for c in MODEL_FEATURES if c not in TE_FEATURES] + ["YEAR", TARGET]
    # Rebuild when the parquet is missing or predates a feature-list change (e.g. rotation features).
    if not path.exists() or not set(required).issubset(pq.ParquetFile(path).schema.names):
        sys.path.insert(0, str(PROJECT_ROOT / "src" / "preprocessing"))
        from data_preprocessing import process_data  # needs pyarrow + eda.data_utils
        process_data(output_path=path)
    if SAMPLE_FRAC < 1.0:
        # Sample per parquet batch so the full 13M-row frame is never materialised at once.
        reader = pq.ParquetFile(path)
        parts = []
        for batch in reader.iter_batches(batch_size=150_000, columns=required):
            parts.append(batch.to_pandas().sample(frac=SAMPLE_FRAC, random_state=RANDOM_STATE))
        df = pd.concat(parts, ignore_index=True)
        del parts
    else:
        df = pd.read_parquet(path, columns=required)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("category")
    return df.reset_index(drop=True)


def _te_tables(df_src, keys_src, m=20):
    """Smoothed P(moderate)/P(severe) per key (m-estimate)."""
    y_mod = df_src[TARGET].to_numpy() == "moderate_delay"
    y_sev = df_src[TARGET].to_numpy() == "severe_delay"
    g_mod = float(y_mod.mean()) if len(y_mod) else 0.0
    g_sev = float(y_sev.mean()) if len(y_sev) else 0.0
    tmp = pd.DataFrame({"k": np.asarray(keys_src), "mod": y_mod, "sev": y_sev})
    agg = tmp.groupby("k").agg(n=("mod", "size"), mod=("mod", "sum"), sev=("sev", "sum"))
    tables = {k: [(row["mod"] + m * g_mod) / (row["n"] + m), (row["sev"] + m * g_sev) / (row["n"] + m)]
              for k, row in agg.iterrows()}
    return tables, [g_mod, g_sev]


def add_te_oof(df, m=20):
    """Out-of-fold target encoding: month-wise OOF for 2022, frozen 2022 map for 2023."""
    route = (df["ORIGIN"].astype(str) + "|" + df["DEST"].astype(str)).to_numpy()
    hours = df["CRS_DEP_TIME_MINUTES"].to_numpy() // 60
    origin = df["ORIGIN"].astype(str).to_numpy()
    oh = np.array([f"{o}|{int(h)}" if not np.isnan(h) else f"{o}|nan" for o, h in zip(origin, hours)])
    for c in TE_FEATURES:
        df[c] = np.nan
    years, months = df["YEAR"].to_numpy(), df["MONTH"].to_numpy()
    is22 = years == 2022

    for mon in np.unique(months[is22]):
        dst = is22 & (months == mon)
        src = is22 & ~dst
        rmap, rp = _te_tables(df.loc[src], route[src], m)
        omap, op = _te_tables(df.loc[src], oh[src], m)
        idx = np.flatnonzero(dst)
        mask = pd.Series(dst, index=df.index)
        df.loc[mask, "TE_ROUTE_MOD"] = [rmap.get(k, rp)[0] for k in route[idx]]
        df.loc[mask, "TE_ROUTE_SEV"] = [rmap.get(k, rp)[1] for k in route[idx]]
        df.loc[mask, "TE_ORIGIN_HOUR_MOD"] = [omap.get(k, op)[0] for k in oh[idx]]
        df.loc[mask, "TE_ORIGIN_HOUR_SEV"] = [omap.get(k, op)[1] for k in oh[idx]]

    rmap, rp = _te_tables(df.loc[is22], route[is22], m)
    omap, op = _te_tables(df.loc[is22], oh[is22], m)
    idx = np.flatnonzero(years == 2023)
    future = pd.Series(years == 2023, index=df.index)
    df.loc[future, "TE_ROUTE_MOD"] = [rmap.get(k, rp)[0] for k in route[idx]]
    df.loc[future, "TE_ROUTE_SEV"] = [rmap.get(k, rp)[1] for k in route[idx]]
    df.loc[future, "TE_ORIGIN_HOUR_MOD"] = [omap.get(k, op)[0] for k in oh[idx]]
    df.loc[future, "TE_ORIGIN_HOUR_SEV"] = [omap.get(k, op)[1] for k in oh[idx]]

    return df, {"route": rmap, "route_prior": rp, "oh": omap, "oh_prior": op}


def balance_indices(y, ratio=1.0, seed=RANDOM_STATE):
    """Random undersampling: positional indices keeping at most ratio * (minority count) rows per class."""
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    cap = int(counts.min() * ratio)
    rng = np.random.default_rng(seed)
    keep = [rng.choice(np.flatnonzero(y == c), size=min(n, cap), replace=False)
            for c, n in zip(classes, counts)]
    return rng.permutation(np.concatenate(keep))


def class_fractions(y):
    counts = np.bincount(y, minlength=len(CLASS_NAMES))
    return counts / max(counts.sum(), 1)


def evaluate(y_true, y_pred, proba):
    """Return a flat dict of classification metrics (macro + per-class)."""
    labels = list(range(len(CLASS_NAMES)))
    m = {
        "f1_macro": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "log_loss": log_loss(y_true, proba, labels=labels),
    }
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    for i, name in enumerate(CLASS_NAMES):
        m[f"f1_{name}"], m[f"precision_{name}"] = f[i], p[i]
        m[f"recall_{name}"], m[f"support_{name}"] = r[i], int(sup[i])
    return m


def ranking_metrics(y_true, proba):
    """One-vs-rest ROC-AUC and average precision per class (+ macro). Absent classes are skipped."""
    y_true = np.asarray(y_true)
    onehot = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))
    out = {}
    for i, name in enumerate(CLASS_NAMES):
        if onehot[:, i].sum() == 0 or onehot[:, i].sum() == len(y_true):
            continue
        out[f"roc_auc_{name}"] = roc_auc_score(onehot[:, i], proba[:, i])
        out[f"avg_precision_{name}"] = average_precision_score(onehot[:, i], proba[:, i])
    for key in ("roc_auc", "avg_precision"):
        vals = [v for k, v in out.items() if k.startswith(key + "_")]
        if vals:
            out[f"{key}_macro"] = float(np.mean(vals))
    return out


def _log_fig(fig, name):
    fig.tight_layout()
    mlflow.log_figure(fig, f"plots/{name}")
    plt.close(fig)


def log_run_artifacts(model, X_train, y_test, preds, proba, metrics, baseline, train_frac, train_bal_frac, feature_cols):
    """Plots (plots/), reports, per-class table, feature importance, curves, source."""
    labels = list(range(len(CLASS_NAMES)))
    onehot = label_binarize(y_test, classes=labels)
    x = np.arange(len(CLASS_NAMES))

    # Confusion matrix: counts, by true class (recall), by predicted class (precision).
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    titles = ("counts", "normalised by true class (recall)", "normalised by predicted class (precision)")
    for ax, norm, title in zip(axes, (None, "true", "pred"), titles):
        ConfusionMatrixDisplay.from_predictions(
            y_test, preds, labels=labels, display_labels=CLASS_NAMES,
            normalize=norm, ax=ax, colorbar=False,
        )
        ax.set_title(f"Confusion matrix\n{title}", fontsize=10)
    _log_fig(fig, "confusion_matrix.png")
    mlflow.log_dict(
        {"labels": CLASS_NAMES, "matrix": confusion_matrix(y_test, preds, labels=labels).tolist()},
        "confusion_matrix.json",
    )

    # Per-class F1: model vs majority baseline.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, [metrics[f"f1_{c}"] for c in CLASS_NAMES], 0.4, label="model")
    ax.bar(x + 0.2, [baseline[f"f1_{c}"] for c in CLASS_NAMES], 0.4, label="majority baseline")
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title(f"Per-class F1 (macro-F1 {metrics['f1_macro']:.3f})")
    ax.legend()
    _log_fig(fig, "f1_per_class.png")

    # Precision-recall and ROC curves, one-vs-rest.
    fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    fig_cal, ax_cal = plt.subplots(figsize=(6, 5))
    ax_cal.plot([0, 1], [0, 1], "k--", label="perfect")
    for i, name in enumerate(CLASS_NAMES):
        if onehot[:, i].sum() == 0:
            continue
        pr, rc, _ = precision_recall_curve(onehot[:, i], proba[:, i])
        ax_pr.plot(rc, pr, label=f"{name} (AP {average_precision_score(onehot[:, i], proba[:, i]):.3f})")
        ax_pr.axhline(onehot[:, i].mean(), ls=":", color=ax_pr.lines[-1].get_color(), alpha=0.5)
        if onehot[:, i].sum() < len(y_test):
            fpr, tpr, _ = roc_curve(onehot[:, i], proba[:, i])
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(onehot[:, i], proba[:, i]):.3f})")
            frac_pos, mean_pred = calibration_curve(onehot[:, i], proba[:, i], n_bins=10, strategy="quantile")
            ax_cal.plot(mean_pred, frac_pos, marker="o", label=name)
    ax_pr.set(xlabel="recall", ylabel="precision", title="Precision-recall (one-vs-rest; dotted = class prevalence)")
    ax_roc.plot([0, 1], [0, 1], "k--")
    ax_roc.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (one-vs-rest)")
    ax_cal.set(xlabel="mean predicted probability", ylabel="observed fraction", title="Calibration (one-vs-rest)")
    for fig, ax, name in ((fig_pr, ax_pr, "pr_curves.png"), (fig_roc, ax_roc, "roc_curves.png"),
                          (fig_cal, ax_cal, "calibration.png")):
        ax.legend()
        _log_fig(fig, name)

    # Class distribution: train true vs test true vs test predicted.
    fig, ax = plt.subplots(figsize=(7, 4))
    for off, (lab, frac) in zip((-0.3, -0.1, 0.1, 0.3), (
        ("train original", train_frac),
        ("train balanced (fit)", train_bal_frac),
        ("test (true)", class_fractions(y_test)),
        ("test (predicted)", class_fractions(preds)),
    )):
        ax.bar(x + off, frac, 0.2, label=lab)
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylabel("fraction of flights")
    ax.set_title("Class distribution")
    ax.legend()
    _log_fig(fig, "class_distribution.png")

    mlflow.log_dict(
        classification_report(y_test, preds, labels=labels, target_names=CLASS_NAMES,
                              output_dict=True, zero_division=0),
        "classification_report.json",
    )
    mlflow.log_text(
        classification_report(y_test, preds, labels=labels, target_names=CLASS_NAMES, zero_division=0),
        "classification_report.txt",
    )
    mlflow.log_table(
        pd.DataFrame({
            "class": CLASS_NAMES,
            "precision": [metrics[f"precision_{c}"] for c in CLASS_NAMES],
            "recall": [metrics[f"recall_{c}"] for c in CLASS_NAMES],
            "f1": [metrics[f"f1_{c}"] for c in CLASS_NAMES],
            "support": [metrics[f"support_{c}"] for c in CLASS_NAMES],
        }),
        "per_class_metrics.json",
    )

    for imp in ("gain", "split"):
        values = model.booster_.feature_importance(importance_type=imp)
        mlflow.log_table(
            pd.DataFrame({"feature": feature_cols, imp: values}).sort_values(imp, ascending=False),
            f"feature_importance_{imp}.json",
        )
        fig, ax = plt.subplots(figsize=(8, 6))
        lgb.plot_importance(model.booster_, importance_type=imp, ax=ax, max_num_features=15)
        _log_fig(fig, f"feature_importance_{imp}.png")

    mlflow.log_dict({"features": feature_cols, "categorical": CATEGORICAL_COLS}, "features.json")
    mlflow.log_artifact(__file__, artifact_path="source")

    # Learning curves (train vs test multi_logloss per boosting iteration): step metrics + plot.
    curves = model.evals_result_
    train_curve, test_curve = curves["training"]["multi_logloss"], curves["valid_1"]["multi_logloss"]
    for i, (tr, te) in enumerate(zip(train_curve, test_curve), start=1):
        mlflow.log_metrics({"train_multi_logloss": tr, "test_multi_logloss": te}, step=i)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_curve, label="train")
    ax.plot(test_curve, label="test")
    ax.set(xlabel="boosting iteration", ylabel="multi_logloss", title="Learning curve")
    ax.legend()
    _log_fig(fig, "learning_curve.png")


def train_model():
    """Train LightGBM flight-delay classifiers (3 classes) and log results to MLflow."""
    mlflow_uri = resolve_tracking_uri()
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(EXP_NAME)
    mlflow.enable_system_metrics_logging()
    print(f"MLflow tracking URI: {mlflow_uri}")

    print(f"Loading {FEATURES_PARQUET_PATH} (sample_frac={SAMPLE_FRAC})...")
    df = load_flight_data()
    # Categories seen in training: the served model maps anything else to NaN.
    categories = {c: df[c].cat.categories.tolist() for c in CATEGORICAL_COLS}

    lookups_path = Path(FEATURES_PARQUET_PATH).with_name("lookups.json")
    lookups = json.loads(lookups_path.read_text()) if lookups_path.exists() else {}
    print(f"Lookups: {'loaded' if lookups else 'missing'} ({lookups_path})")

    df, te = add_te_oof(df)
    print(f"Target encoding: route keys={len(te['route'])}, origin-hour keys={len(te['oh'])}")

    train_df = df[df["YEAR"] == 2022].drop(columns=["YEAR"])
    test_df = df[df["YEAR"] == 2023].drop(columns=["YEAR"])

    feature_cols = list(MODEL_FEATURES)
    X_train, y_train = train_df[feature_cols], label_codes(train_df[TARGET])
    X_test, y_test = test_df[feature_cols], label_codes(test_df[TARGET])

    # Original (pre-balancing) training distribution: used for the baseline.
    train_frac, test_frac = class_fractions(y_train), class_fractions(y_test)
    n_train_original = len(X_train)
    majority = int(np.argmax(np.bincount(y_train, minlength=len(CLASS_NAMES))))
    print(f"n_train_original={n_train_original}, n_test={len(X_test)}, n_features={len(feature_cols)}")
    print(f"train class fractions (original): {dict(zip(CLASS_NAMES, train_frac.round(4).tolist()))}")
    print(f"test  class fractions: {dict(zip(CLASS_NAMES, test_frac.round(4).tolist()))}")

    # Balance the TRAINING set only (test set is never resampled).
    if BALANCE_STRATEGY == "undersample":
        idx = balance_indices(y_train, UNDERSAMPLE_RATIO)
        X_train, y_train, train_df = X_train.iloc[idx], y_train[idx], train_df.iloc[idx]
    train_bal_frac = class_fractions(y_train)
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(float)
    if WEIGHT_POWER > 0:
        w = (len(y_train) / (len(CLASS_NAMES) * np.clip(counts, 1, None))) ** WEIGHT_POWER
        w = w / w.mean()
        cw = {i: float(x) for i, x in enumerate(w)}
    else:
        cw = CLASS_WEIGHT
    print(f"n_train={len(X_train)} after balance_strategy={BALANCE_STRATEGY} (ratio={UNDERSAMPLE_RATIO}); "
          f"class_weight={cw} (weight_power={WEIGHT_POWER})")
    print(f"train class fractions (fit): {dict(zip(CLASS_NAMES, train_bal_frac.round(4).tolist()))}")

    # Baseline: always predict the majority class of the ORIGINAL training data.
    baseline_pred = np.full(len(y_test), majority)
    baseline_proba = np.tile(train_frac.clip(1e-15), (len(y_test), 1))
    baseline = evaluate(y_test, baseline_pred, baseline_proba)
    baseline_f1 = baseline["f1_macro"]

    data_metrics = {f"train_orig_frac_{c}": float(f) for c, f in zip(CLASS_NAMES, train_frac)}
    data_metrics.update({f"train_frac_{c}": float(f) for c, f in zip(CLASS_NAMES, train_bal_frac)})
    data_metrics.update({f"test_frac_{c}": float(f) for c, f in zip(CLASS_NAMES, test_frac)})

    env_tags = {
        "task": "multiclass_classification",
        "model_type": "lightgbm",
        "target": TARGET,
        "classes": ",".join(CLASS_NAMES),
        "train_year": "2022",
        "test_year": "2023",
        "commit_sha": COMMIT_SHA,
        "balance_strategy": BALANCE_STRATEGY,
        "tracking_uri": mlflow_uri,
        "hostname": socket.gethostname(),
        "python_version": platform.python_version(),
        "lightgbm_version": lgb.__version__,
        "sklearn_version": sklearn.__version__,
        "mlflow_version": mlflow.__version__,
        "pandas_version": pd.__version__,
        # Hashes of the files actually read: match them against dvc.lock to find the data version.
        "data_md5": file_md5(FEATURES_PARQUET_PATH),
        "lookups_md5": file_md5(lookups_path) if lookups_path.exists() else "missing",
    }

    client = MlflowClient()
    best_f1 = -1.0
    best_run_id = None
    best_params = None
    sweep_rows = []

    # Group the hyperparameter sweep under one parent run so the child
    # runs show up nested together in the MLflow UI.
    sweep_name = f"sweep_sf{SAMPLE_FRAC}_{COMMIT_SHA[:8]}"
    with mlflow.start_run(run_name=sweep_name):
        mlflow.set_tags(env_tags)
        mlflow.set_tag("run_type", "sweep")
        mlflow.log_params({
            "sample_frac": SAMPLE_FRAC,
            "features_parquet_path": FEATURES_PARQUET_PATH,
            "class_weight": cw,
            "weight_power": WEIGHT_POWER,
            "balance_strategy": BALANCE_STRATEGY,
            "undersample_ratio": UNDERSAMPLE_RATIO,
            "n_train_original": n_train_original,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": len(feature_cols),
            "n_configs": len(HYPERPARAMS),
        })
        mlflow.log_metrics({**data_metrics,
                            **{f"baseline_{k}": v for k, v in baseline.items()
                               if k in ("f1_macro", "accuracy", "balanced_accuracy", "log_loss")}})

        for params in HYPERPARAMS:
            run_name = f"n{params['n_estimators']}_leaves{params['num_leaves']}_lr{params['learning_rate']}"
            with mlflow.start_run(run_name=run_name, nested=True) as run:
                print(f"Training model with {params}")
                mlflow.set_tags({**env_tags, "run_type": "trial"})
                mlflow.log_params({
                    **params,
                    "objective": "multiclass",
                    "class_weight": cw,
                    "weight_power": WEIGHT_POWER,
                    "random_state": RANDOM_STATE,
                    "balance_strategy": BALANCE_STRATEGY,
                    "undersample_ratio": UNDERSAMPLE_RATIO,
                    "sample_frac": SAMPLE_FRAC,
                    "features_parquet_path": FEATURES_PARQUET_PATH,
                    "n_train_original": n_train_original,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "n_features": len(feature_cols),
                    "n_categorical": len(CATEGORICAL_COLS),
                })
                mlflow.log_metrics(data_metrics)
                mlflow.log_input(mlflow.data.from_pandas(
                    train_df, name=f"flights_2022_train_{BALANCE_STRATEGY}", targets=TARGET), context="training")
                mlflow.log_input(mlflow.data.from_pandas(
                    test_df, name="flights_2023_test", targets=TARGET), context="testing")

                model = lgb.LGBMClassifier(
                    objective="multiclass", class_weight=cw,
                    random_state=RANDOM_STATE, **params,
                )

                start = time.time()
                model.fit(
                    X_train, y_train, categorical_feature=CATEGORICAL_COLS,
                    eval_set=[(X_train, y_train), (X_test, y_test)],
                    eval_metric="multi_logloss",
                )
                fit_seconds = time.time() - start

                start = time.time()
                proba = model.predict_proba(X_test)
                preds = np.argmax(proba, axis=1)
                predict_seconds = time.time() - start

                metrics = evaluate(y_test, preds, proba)
                print(f"  macro-F1: {metrics['f1_macro']:.4f}  "
                      + "  ".join(f"{c}-F1: {metrics[f'f1_{c}']:.4f}" for c in CLASS_NAMES)
                      + f"  (baseline macro-F1: {baseline_f1:.4f})")

                rank = ranking_metrics(y_test, proba)
                mlflow.log_metrics({
                    **metrics,
                    **rank,
                    "baseline_f1_macro": baseline_f1,
                    "baseline_accuracy": baseline["accuracy"],
                    "f1_macro_gain_over_baseline": metrics["f1_macro"] - baseline_f1,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "best_iteration": model.best_iteration_ or params["n_estimators"],
                })

                log_run_artifacts(model, X_train, y_test, preds, proba, metrics, baseline, train_frac, train_bal_frac, feature_cols)

                # Serving contract: raw BTS columns in, label strings out. No signature on purpose:
                # the API sends ~35 raw columns and any of them may be NaN/missing.
                mlflow.pyfunc.log_model(
                    name="model",
                    python_model=FlightDelayModel(model, categories, lookups, te),
                    code_paths=[str(Path(__file__).with_name("flight_model.py"))],
                )
                if lookups:
                    mlflow.log_dict(lookups, "lookups.json")
                mlflow.log_dict(te, "te.json")

                sweep_rows.append({
                    "run_id": run.info.run_id, "run_name": run_name, **params,
                    **{k: metrics[k] for k in ("f1_macro", "f1_weighted", "accuracy", "balanced_accuracy", "log_loss")},
                    **{k: rank[k] for k in ("roc_auc_macro", "avg_precision_macro") if k in rank},
                    **{f"f1_{c}": metrics[f"f1_{c}"] for c in CLASS_NAMES},
                    "fit_seconds": fit_seconds,
                })

                if metrics["f1_macro"] > best_f1:
                    best_f1 = metrics["f1_macro"]
                    best_run_id = run.info.run_id
                    best_params = params

        mlflow.set_tag("best_run_id", best_run_id)
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_f1_macro", best_f1)
        mlflow.log_table(pd.DataFrame(sweep_rows), "sweep_summary.json")

    # Tag the winning child run so it's identifiable at a glance in the UI.
    client.set_tag(best_run_id, "best_model", "true")

    # Register the best model
    print(f"\nBest model: {best_params}, f1_macro={best_f1:.4f}")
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
                    f"LightGBM 3-class delay classifier {CLASS_NAMES}, params={best_params}, "
                    f"test_f1_macro={best_f1:.4f} (majority-baseline_f1_macro={baseline_f1:.4f}), "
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
            alias=COMMIT_SHA,
            version=registered_model.version,
        )

        print(f"✓ Model version {registered_model.version}  registeres with allias {COMMIT_SHA}")

    except Exception as e:
        print(f"ERROR: Failed to register/promote model: {e}")
        print(f"Model URI: {model_uri}")
        print(f"MLflow tracking URI: {mlflow_uri}")
        raise  # Re-raise to fail the CI pipeline if registration fails

    return best_run_id, best_f1, baseline_f1


if __name__ == "__main__":
    print("Starting CI model training...")
    run_id, f1, baseline_f1 = train_model()
    print(f"\nTraining complete!")
    print(f"Best run ID: {run_id}")
    print(f"Best macro-F1: {f1:.4f} (majority-baseline macro-F1: {baseline_f1:.4f})")

    # Sanity floor: the model must beat always predicting the majority class.
    assert f1 > baseline_f1, f"Model macro-F1 {f1:.4f} did not beat majority-baseline {baseline_f1:.4f}"
    print("✓ Model beats majority baseline")
