"""MLflow pyfunc wrapper: raw BTS columns in, one label string per flight out.

Self-contained on purpose (numpy/pandas only, no pyarrow/eda imports): it is
loaded by the serving image, which does not ship the preprocessing code.
Logged with code_paths=[this file] so MLflow can unpickle it there.
"""
import mlflow.pyfunc
import numpy as np
import pandas as pd

CLASS_NAMES = ["on_time", "moderate_delay", "severe_delay"]
CATEGORICAL_COLS = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "PREV_LEG_ORIGIN"]
TIME_FEATURES = ["DEP_HOUR", "ARR_HOUR", "IS_WEEKEND", "DAY_OF_YEAR", "WEEK_OF_YEAR",
                 "IS_REDEYE", "ARR_NEXT_DAY", "BLOCK_PER_MILE", "SCHED_SPEED_MPH"]
ROTATION_FEATURES = ["LEG_NUM_DAY", "LEGS_TODAY", "SCHED_TURNAROUND_MIN", "CUM_ELAPSED_TIME",
                     "CUM_DISTANCE", "PREV_LEG_ELAPSED_TIME", "PREV_LEG_ORIGIN", "REPOSITIONED"]
MODEL_FEATURES = ["MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST",
                  "CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"] + TIME_FEATURES + ROTATION_FEATURES


def hhmm_to_minutes(values):
    """Same rule as preprocessing.data_preprocessing.hhmm_to_minutes (a test keeps them equal)."""
    values = pd.to_numeric(values, errors="coerce")
    values = values.mask(values.eq(2400), 0)
    hours, minutes = values.floordiv(100), values.mod(100)
    valid = hours.between(0, 23) & minutes.between(0, 59)
    return (hours * 60 + minutes).where(valid).astype("float32")


def add_time_features(out, raw):
    """Same time/calendar/schedule features as preprocessing, from raw BTS fields."""
    df = out.copy()
    dates = pd.to_datetime(raw["FL_DATE"], errors="coerce") if "FL_DATE" in raw else pd.Series(pd.NaT, index=raw.index)
    dow = pd.to_numeric(raw["DAY_OF_WEEK"], errors="coerce") if "DAY_OF_WEEK" in raw else pd.Series(np.nan, index=raw.index)
    df["DEP_HOUR"] = (df["CRS_DEP_TIME_MINUTES"] // 60).astype("float32")
    df["ARR_HOUR"] = (df["CRS_ARR_TIME_MINUTES"] // 60).astype("float32")
    weekend = dow.isin([6, 7]).astype("float32")
    weekend[dow.isna()] = np.nan
    df["IS_WEEKEND"] = weekend
    df["DAY_OF_YEAR"] = dates.dt.dayofyear.to_numpy(dtype="float32", na_value=np.nan)
    df["WEEK_OF_YEAR"] = dates.dt.isocalendar().week.to_numpy(dtype="float32", na_value=np.nan)
    redeye = (df["DEP_HOUR"] < 6).astype("float32")
    redeye[df["DEP_HOUR"].isna()] = np.nan
    df["IS_REDEYE"] = redeye
    nextday = (df["CRS_ARR_TIME_MINUTES"] < df["CRS_DEP_TIME_MINUTES"]).astype("float32")
    nextday[df["CRS_ARR_TIME_MINUTES"].isna() | df["CRS_DEP_TIME_MINUTES"].isna()] = np.nan
    df["ARR_NEXT_DAY"] = nextday
    elapsed, dist = df["CRS_ELAPSED_TIME"], df["DISTANCE"]
    df["BLOCK_PER_MILE"] = (elapsed / dist).replace([np.inf, -np.inf], np.nan).astype("float32")
    df["SCHED_SPEED_MPH"] = (dist / (elapsed / 60.0)).replace([np.inf, -np.inf], np.nan).astype("float32")
    return df


def add_rotation_features(out, raw):
    """Best-effort aircraft rotation from the records in this request (grouped by tail + date)."""
    df = out.copy()
    tail = raw["TAIL_NUM"].astype("object") if "TAIL_NUM" in raw else pd.Series(np.nan, index=raw.index)
    date = raw["FL_DATE"].astype("object") if "FL_DATE" in raw else pd.Series(np.nan, index=raw.index)
    origin = raw["ORIGIN"].astype("object") if "ORIGIN" in raw else pd.Series(np.nan, index=raw.index)
    dest = raw["DEST"].astype("object") if "DEST" in raw else pd.Series(np.nan, index=raw.index)
    df["_tail"] = tail.where(tail.notna(), pd.Series([f"__row_{i}" for i in range(len(df))], index=df.index))
    df["_date"] = date.where(date.notna(), "__nodate")
    df["_origin"], df["_dest"] = origin, dest

    df = df.sort_values(["_tail", "_date", "CRS_DEP_TIME_MINUTES"], kind="stable", na_position="last")
    g = df.groupby(["_tail", "_date"], sort=False)
    prev_arr = g["CRS_ARR_TIME_MINUTES"].shift(1)
    prev_elapsed = g["CRS_ELAPSED_TIME"].shift(1)
    prev_origin = g["_origin"].shift(1)
    prev_dest = g["_dest"].shift(1)

    df["LEG_NUM_DAY"] = (g.cumcount() + 1).astype("int16")
    df["LEGS_TODAY"] = g["CRS_DEP_TIME_MINUTES"].transform("size").astype("int16")
    df["SCHED_TURNAROUND_MIN"] = (df["CRS_DEP_TIME_MINUTES"] - prev_arr).astype("float32")
    df["CUM_ELAPSED_TIME"] = (g["CRS_ELAPSED_TIME"].cumsum() - df["CRS_ELAPSED_TIME"]).astype("float32")
    df["CUM_DISTANCE"] = (g["DISTANCE"].cumsum() - df["DISTANCE"]).astype("float32")
    df["PREV_LEG_ELAPSED_TIME"] = prev_elapsed.astype("float32")
    df["PREV_LEG_ORIGIN"] = prev_origin
    rep = (prev_dest != df["_origin"]).astype("float32")
    rep[prev_dest.isna()] = np.nan
    df["REPOSITIONED"] = rep

    return df.drop(columns=["_tail", "_date", "_origin", "_dest"]).sort_index()


def to_model_frame(raw, categories):
    """Raw BTS frame -> the exact feature frame the model was trained on.

    Missing columns / bad values become NaN; unseen categories become NaN.
    """
    def col(name):
        return raw[name] if name in raw else pd.Series(np.nan, index=raw.index)

    out = pd.DataFrame(index=raw.index)
    for c in ("MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "CRS_ELAPSED_TIME", "DISTANCE"):
        out[c] = pd.to_numeric(col(c), errors="coerce")
    out["CRS_DEP_TIME_MINUTES"] = hhmm_to_minutes(col("CRS_DEP_TIME"))
    out["CRS_ARR_TIME_MINUTES"] = hhmm_to_minutes(col("CRS_ARR_TIME"))

    out = add_time_features(out, raw)
    out = add_rotation_features(out, raw)

    for c in CATEGORICAL_COLS:
        source = out[c] if c in out.columns else col(c)
        out[c] = pd.Categorical(source.astype("object"), categories=categories[c])
    return out[MODEL_FEATURES]


class FlightDelayModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model, categories):
        self.model = model  # fitted LGBMClassifier; class ids follow CLASS_NAMES
        self.categories = categories  # {categorical col: categories seen in training}

    def predict(self, context, model_input, params=None):
        frame = to_model_frame(pd.DataFrame(model_input), self.categories)
        ids = np.argmax(self.model.predict_proba(frame), axis=1)
        return [CLASS_NAMES[i] for i in ids]
