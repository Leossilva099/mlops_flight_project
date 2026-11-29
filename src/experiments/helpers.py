"""Shared helpers for the model-exploration notebook.

Kept identical to the production training where it matters (features, class
order, balancing), so results here carry over to src/training.
"""
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "training"))
from flight_model import CATEGORICAL_COLS, CLASS_NAMES, MODEL_FEATURES  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "train_flights.parquet"
TARGET = "ARR_DELAY_SEVERITY"
RANDOM_STATE = 42

# Fixed splits. All choices are made on VALID; 2023 (TEST) is scored once, at the end.
TRAIN_MONTHS = range(1, 10)   # 2022, January-September
VALID_MONTHS = range(10, 13)  # 2022, October-December


def setup_mlflow(experiment="exploration"):
    """Local tracking in the repo-root mlruns/ (gitignored). Models are never registered."""
    uri = (PROJECT_ROOT / "mlruns").as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    print(f"MLflow: {uri}  (experiment '{experiment}')")
    print("UI:     uv run --project src/training mlflow ui --backend-store-uri ./mlruns --port 5051")


def load_flights(path=DATA_PATH):
    """The preprocessed flights, plus `y`: class ids 0/1/2 in CLASS_NAMES order."""
    df = pd.read_parquet(path, columns=MODEL_FEATURES + ["YEAR", TARGET])
    df["y"] = pd.Categorical(df[TARGET], categories=CLASS_NAMES).codes.astype("int8")
    return df


def make_splits(df):
    """Train / valid / test frames, with categories taken from the training split only.

    Airlines and airports not seen in training become NaN, which is exactly
    what the served model does with them.
    """
    is_2022 = df["YEAR"] == 2022
    parts = {
        "train": df[is_2022 & df["MONTH"].isin(TRAIN_MONTHS)],
        "valid": df[is_2022 & df["MONTH"].isin(VALID_MONTHS)],
        "test": df[df["YEAR"] == 2023],
    }
    categories = {c: pd.Index(parts["train"][c].dropna().unique()).sort_values() for c in CATEGORICAL_COLS}
    splits = {}
    for name, part in parts.items():
        part = part.copy()
        for c in CATEGORICAL_COLS:
            part[c] = pd.Categorical(part[c].astype("object"), categories=categories[c])
        splits[name] = part.reset_index(drop=True)
    return splits, categories


# --- Candidate features (experiment 3) ------------------------------------------
# Every feature here can be computed at serving time from one request record
# (FL_DATE / YEAR+MONTH+DAY_OF_MONTH, scheduled times, ORIGIN, DEST).

TIME_FEATURES = ["DEP_HOUR", "ARR_HOUR", "OVERNIGHT", "DAYS_TO_HOLIDAY"]


def flight_dates(df):
    return pd.to_datetime(pd.DataFrame({"year": df["YEAR"], "month": df["MONTH"], "day": df["DAY_OF_MONTH"]}))


def days_to_holiday(dates, cap=30):
    """Days to the nearest US federal holiday (either direction), capped at `cap`."""
    margin = pd.Timedelta(days=cap)
    holidays = USFederalHolidayCalendar().holidays(dates.min() - margin, dates.max() + margin)
    unique = pd.DatetimeIndex(dates.unique())
    distance = np.abs(unique.values[:, None] - holidays.values[None, :]).min(axis=1) / np.timedelta64(1, "D")
    return dates.map(pd.Series(np.minimum(distance, cap), index=unique)).astype("float32")


def add_time_features(df):
    """3a: scheduled hours, overnight flag, holiday proximity (in place)."""
    df["DEP_HOUR"] = (df["CRS_DEP_TIME_MINUTES"] // 60).astype("float32")
    df["ARR_HOUR"] = (df["CRS_ARR_TIME_MINUTES"] // 60).astype("float32")
    df["OVERNIGHT"] = (df["CRS_ARR_TIME_MINUTES"] < df["CRS_DEP_TIME_MINUTES"]).astype("int8")
    df["DAYS_TO_HOLIDAY"] = days_to_holiday(flight_dates(df))


def add_route(splits):
    """3b: ORIGIN-DEST as one category; routes not seen in training become NaN. Returns the categories."""
    for part in splits.values():
        part["ROUTE"] = part["ORIGIN"].astype(str) + "-" + part["DEST"].astype(str)
    routes = pd.Index(splits["train"]["ROUTE"].unique()).sort_values()
    for part in splits.values():
        part["ROUTE"] = pd.Categorical(part["ROUTE"], categories=routes)
    return routes


def _codes(series):
    """Integer codes shared by all splits (categories come from training; NaN -> -1)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.cat.codes.to_numpy().astype(np.int64)
    return series.fillna(-1).to_numpy().astype(np.int64)


def _key(df, cols):
    """One integer per combination of `cols` (e.g. ORIGIN x DEP_HOUR), consistent across splits."""
    key = np.zeros(len(df), dtype=np.int64)
    for c in cols:
        key = key * 100_000 + (_codes(df[c]) + 1)
    return key


RECENT_GROUPS = {"ALL": None, "ORIGIN": "ORIGIN", "DEST": "DEST", "CARRIER": "OP_UNIQUE_CARRIER"}


def add_recent_delay_features(splits, windows=(1, 7), min_flights=None, label_fraction=1.0, lag=0,
                              prefix="RECENT_DELAY", seed=RANDOM_STATE):
    """Recent delays: share of flights delayed (>= 15 min) over the previous `w` days, per group.

    Only days strictly before the flight's date are used (window = [d - w - lag, d - 1 - lag]),
    so a flight never sees outcomes of its own day. In production the same numbers come from
    the labels /labels stores. Rates over fewer than `min_flights[w]` flights are NaN.

    Realism options:
      label_fraction: only this random share of flights counts as labelled (in production we
                      only get labels for the flights the leaderboard asked us about).
      lag:            extra days before labels are usable (lag=1 -> labels only up to D-2).
    Returns the new column names (`{prefix}_{group}_{w}D`).
    """
    min_flights = min_flights or {1: 5, 7: 20}
    names = list(splits)
    offsets = np.cumsum([0] + [len(splits[n]) for n in names])
    dates = pd.concat([flight_dates(splits[n]) for n in names], ignore_index=True)
    day = (dates - dates.min()).dt.days.to_numpy()
    n_days = int(day.max()) + 1
    delayed = np.concatenate([(splits[n]["y"].to_numpy() > 0) for n in names]).astype(np.float64)
    if label_fraction >= 1.0:
        labelled = np.ones(len(day))
    else:
        labelled = (np.random.default_rng(seed).random(len(day)) < label_fraction).astype(np.float64)

    features = {}
    for label, col in RECENT_GROUPS.items():
        if col is None:
            key, n_keys = np.zeros(len(day), dtype=np.int64), 1
        else:
            key = np.concatenate([_codes(splits[n][col]) for n in names])
            key[key < 0] = key.max() + 1  # unseen categories pooled into one group
            n_keys = int(key.max()) + 1
        flat = day * n_keys + key
        flights = np.bincount(flat, weights=labelled, minlength=n_days * n_keys).reshape(n_days, n_keys)
        late = np.bincount(flat, weights=labelled * delayed, minlength=n_days * n_keys).reshape(n_days, n_keys)
        # Prefix sums with a zero row in front: cum[d] = total over days < d.
        cum_flights = np.vstack([np.zeros((1, n_keys)), flights.cumsum(axis=0)])
        cum_late = np.vstack([np.zeros((1, n_keys)), late.cumsum(axis=0)])
        today = np.arange(n_days)
        end = np.clip(today - lag, 0, None)
        for w in windows:
            start = np.clip(today - w - lag, 0, None)
            n = cum_flights[end] - cum_flights[start]
            rate = np.where(n >= min_flights[w], (cum_late[end] - cum_late[start]) / np.maximum(n, 1), np.nan)
            features[f"{prefix}_{label}_{w}D"] = rate[day, key].astype("float32")

    for i, n in enumerate(names):
        for name, values in features.items():
            splits[n][name] = values[offsets[i]:offsets[i + 1]]
    return list(features)


HIST_DELAY_KEYS = {
    "CARRIER": ["OP_UNIQUE_CARRIER"], "ORIGIN": ["ORIGIN"], "DEST": ["DEST"], "ROUTE": ["ROUTE"],
    "ORIGIN_HOUR": ["ORIGIN", "DEP_HOUR"], "DEST_HOUR": ["DEST", "ARR_HOUR"],
    "CARRIER_ORIGIN": ["OP_UNIQUE_CARRIER", "ORIGIN"],
}
HIST_SEVERE_KEYS = {"CARRIER": ["OP_UNIQUE_CARRIER"], "ORIGIN": ["ORIGIN"], "ROUTE": ["ROUTE"]}


def _smoothed(s, n, prior, smoothing):
    """(sum + m * prior) / (count + m); falls back to the prior when there is no data at all."""
    denom = n + smoothing
    return np.where(denom > 0, (s + smoothing * prior) / np.where(denom > 0, denom, 1), prior).astype("float32")


def _target_rates(splits, cols, target, smoothing, fold):
    """Smoothed rate of `target` per key: out-of-fold on train, full-train stats elsewhere."""
    train = splits["train"]
    prior = float(target.mean())
    frame = pd.DataFrame({"k": _key(train, cols), "f": fold, "t": target})
    total = frame.groupby("k")["t"].agg(["sum", "count"])
    per_fold = frame.groupby(["k", "f"])["t"].agg(["sum", "count"])
    s_tot = total["sum"].reindex(frame["k"]).to_numpy()
    n_tot = total["count"].reindex(frame["k"]).to_numpy()
    idx = pd.MultiIndex.from_arrays([frame["k"], frame["f"]])
    s_fold = per_fold["sum"].reindex(idx).to_numpy()
    n_fold = per_fold["count"].reindex(idx).to_numpy()
    out = {"train": _smoothed(s_tot - s_fold, n_tot - n_fold, prior, smoothing)}
    for name, part in splits.items():
        if name == "train":
            continue
        k = pd.Index(_key(part, cols))
        s = total["sum"].reindex(k).fillna(0).to_numpy()
        n = total["count"].reindex(k).fillna(0).to_numpy()
        out[name] = _smoothed(s, n, prior, smoothing)  # unseen key -> prior
    return out


def add_historical_rates(splits, smoothing=50, n_folds=5):
    """3c: historical delay / severe-delay rates per group, from training months only.

    Training rows get out-of-fold rates (folds by date, so a day's flights never inform
    themselves). Needs DEP_HOUR/ARR_HOUR (add_time_features) and ROUTE (add_route).
    """
    train = splits["train"]
    fold = (flight_dates(train).dt.dayofyear % n_folds).to_numpy()
    targets = {"DELAY": (train["y"].to_numpy() > 0).astype(np.float64),
               "SEVERE": (train["y"].to_numpy() == 2).astype(np.float64)}
    new = []
    for target_name, keys in (("DELAY", HIST_DELAY_KEYS), ("SEVERE", HIST_SEVERE_KEYS)):
        for label, cols in keys.items():
            name = f"HIST_{target_name}_{label}"
            for split_name, values in _target_rates(splits, cols, targets[target_name], smoothing, fold).items():
                splits[split_name][name] = values
            new.append(name)
    return new


def add_typical_traffic(splits):
    """3d: average scheduled departures per (origin, hour) and arrivals per (dest, hour) per day, from training."""
    train = splits["train"]
    n_days = flight_dates(train).nunique()
    new = []
    for label, cols in {"ORIGIN_HOUR": ["ORIGIN", "DEP_HOUR"], "DEST_HOUR": ["DEST", "ARR_HOUR"]}.items():
        per_day = pd.Series(_key(train, cols)).value_counts() / n_days
        name = f"TRAFFIC_{label}"
        for part in splits.values():
            part[name] = pd.Series(_key(part, cols)).map(per_day).fillna(0).astype("float32").to_numpy()
        new.append(name)
    return new


def split_summary(splits):
    """Rows and class mix per split, as a table."""
    rows = {}
    for name, part in splits.items():
        mix = np.bincount(part["y"], minlength=len(CLASS_NAMES)) / len(part)
        rows[name] = {"rows": len(part), **{c: round(f, 3) for c, f in zip(CLASS_NAMES, mix)}}
    return pd.DataFrame(rows).T


def balance_indices(y, ratio=1.0, seed=RANDOM_STATE):
    """Random undersampling, same as train_model.balance_indices: at most ratio * minority rows per class."""
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    cap = int(counts.min() * ratio)
    rng = np.random.default_rng(seed)
    keep = [rng.choice(np.flatnonzero(y == c), size=min(n, cap), replace=False)
            for c, n in zip(classes, counts)]
    return rng.permutation(np.concatenate(keep))


def evaluate(y_true, proba):
    """Scores for "predict the most probable class"."""
    return evaluate_predictions(y_true, np.argmax(proba, axis=1))


def evaluate_predictions(y_true, y_pred):
    """macro-F1 (the training metric), accuracy, per-class F1 and the predicted class mix."""
    y_pred = np.asarray(y_pred)
    labels = list(range(len(CLASS_NAMES)))
    per_class = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    predicted_mix = np.bincount(y_pred, minlength=len(CLASS_NAMES)) / len(y_pred)
    return {
        "f1_macro": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        **{f"f1_{c}": f for c, f in zip(CLASS_NAMES, per_class)},
        **{f"predicted_frac_{c}": f for c, f in zip(CLASS_NAMES, predicted_mix)},
    }


def confusion_table(y_true, proba=None, y_pred=None):
    """Confusion matrix normalised by true class (each row = recall per predicted class).

    Pass `proba` for the most-probable-class rule, or `y_pred` for any other rule.
    """
    if y_pred is None:
        y_pred = np.argmax(proba, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))), normalize="true")
    return pd.DataFrame(cm.round(3), index=[f"true {c}" for c in CLASS_NAMES],
                        columns=[f"pred {c}" for c in CLASS_NAMES])


def predict_with_thresholds(proba, t_moderate, t_severe):
    """severe if P(severe) >= t_severe, else moderate if P(moderate) >= t_moderate, else on_time."""
    pred = np.where(proba[:, 1] >= t_moderate, 1, 0)
    return np.where(proba[:, 2] >= t_severe, 2, pred).astype(np.int8)


def _macro_f1(y_true, y_pred, n=len(CLASS_NAMES)):
    # Same value as sklearn's f1_score(average="macro"), but fast enough for a grid search.
    cm = np.bincount(y_true * n + y_pred, minlength=n * n).reshape(n, n)
    tp = np.diag(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(n), where=denom > 0)))


def tune_thresholds(y_true, proba):
    """Grid search for the two thresholds maximising macro-F1: coarse (0.02 steps), then fine (0.005)."""
    y = np.asarray(y_true, dtype=np.int64)

    def search(grid_m, grid_s):
        best = (-1.0, None, None)
        for tm in grid_m:
            base = np.where(proba[:, 1] >= tm, 1, 0)
            for ts in grid_s:
                score = _macro_f1(y, np.where(proba[:, 2] >= ts, 2, base))
                if score > best[0]:
                    best = (score, float(tm), float(ts))
        return best

    coarse = np.arange(0.02, 0.81, 0.02)
    _, tm, ts = search(coarse, coarse)
    fine_m = np.clip(np.arange(tm - 0.02, tm + 0.0201, 0.005), 0.005, 0.995)
    fine_s = np.clip(np.arange(ts - 0.02, ts + 0.0201, 0.005), 0.005, 0.995)
    score, tm, ts = search(fine_m, fine_s)
    return round(tm, 3), round(ts, 3), score


def log_run(name, params, metrics, tags=None):
    """One MLflow run per experiment: what was tried (params) and how it scored (metrics)."""
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"split": "train=2022-01..09, valid=2022-10..12", **(tags or {})})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def show(name, metrics):
    print(f"{name}: macro-F1 {metrics['f1_macro']:.4f} | accuracy {metrics['accuracy']:.4f}\n"
          "  F1 per class:    " + "  ".join(f"{c} {metrics[f'f1_{c}']:.3f}" for c in CLASS_NAMES) + "\n"
          "  predicted share: " + "  ".join(f"{c} {metrics[f'predicted_frac_{c}']:.3f}" for c in CLASS_NAMES))


def results_table(experiment="exploration"):
    """Latest run of each name so far, oldest first, with the metrics that matter.

    Re-running a cell logs a new run; older ones stay in MLflow but are left out here.
    """
    runs = mlflow.search_runs(experiment_names=[experiment], order_by=["start_time ASC"])
    runs = runs.drop_duplicates("tags.mlflow.runName", keep="last")
    cols = ["f1_macro", "accuracy", *[f"f1_{c}" for c in CLASS_NAMES], *[f"predicted_frac_{c}" for c in CLASS_NAMES]]
    table = runs[["tags.mlflow.runName", *[f"metrics.{c}" for c in cols]]]
    table.columns = ["run", *cols]
    return table.set_index("run").round(4)
