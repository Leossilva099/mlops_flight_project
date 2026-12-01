"""MLflow pyfunc wrapper: raw BTS columns in, one label string per flight out.

Self-contained on purpose (numpy/pandas only, no pyarrow/eda imports): it is
loaded by the serving image, which does not ship the preprocessing code.
Logged with code_paths=[this file] so MLflow can unpickle it there.
"""
import mlflow.pyfunc
import numpy as np
import pandas as pd

CLASS_NAMES = ["on_time", "moderate_delay", "severe_delay"]
# Rotation features are disabled in the model: the leaderboard sends sparse samples, so the
# tail-day groups are incomplete at serving and these features degenerate to NaN/1.
USE_ROTATION_FEATURES = False
CATEGORICAL_COLS = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"] + (["PREV_LEG_ORIGIN", "PREV_LEG_DEST"] if USE_ROTATION_FEATURES else [])
TIME_FEATURES = ["HOUR_SIN", "HOUR_COS", "DOW_SIN", "DOW_COS", "MONTH_SIN", "MONTH_COS",
                 "DOY_SIN", "DOY_COS", "IS_WEEKEND", "EVENING_BANK", "JULY4_WINDOW",
                 "THANKSGIVING_WINDOW", "CHRISTMAS_WINDOW"]
LOOKUP_FEATURES = ["ORIGIN_DEP_HOUR_VOL", "DEST_ARR_HOUR_VOL", "SCHED_PADDING_MIN"]
TE_FEATURES = ["TE_ROUTE_MOD", "TE_ROUTE_SEV", "TE_ORIGIN_HOUR_MOD", "TE_ORIGIN_HOUR_SEV"]
ROTATION_FEATURES = ["LEG_NUM_DAY", "LEGS_TODAY", "SCHED_TURNAROUND_MIN", "CUM_ELAPSED_TIME",
                     "CUM_DISTANCE", "PREV_LEG_ELAPSED_TIME", "PREV_LEG_ORIGIN", "PREV_LEG_DEST",
                     "PREV_LEG_DISTANCE", "REPOSITIONED"]
MODEL_FEATURES = ["MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST",
                  "CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"] + TIME_FEATURES + LOOKUP_FEATURES + TE_FEATURES + (ROTATION_FEATURES if USE_ROTATION_FEATURES else [])


def hhmm_to_minutes(values):
    """Same rule as preprocessing.data_preprocessing.hhmm_to_minutes (a test keeps them equal)."""
    values = pd.to_numeric(values, errors="coerce")
    values = values.mask(values.eq(2400), 0)
    hours, minutes = values.floordiv(100), values.mod(100)
    valid = hours.between(0, 23) & minutes.between(0, 59)
    return (hours * 60 + minutes).where(valid).astype("float32")


def add_time_features(out, raw):
    df = out.copy()
    dates = pd.to_datetime(raw["FL_DATE"], errors="coerce") if "FL_DATE" in raw else pd.Series(pd.NaT, index=raw.index)
    hour = df["CRS_DEP_TIME_MINUTES"] / 60.0
    df["HOUR_SIN"] = np.sin(2 * np.pi * hour / 24.0).astype("float32")
    df["HOUR_COS"] = np.cos(2 * np.pi * hour / 24.0).astype("float32")
    dow = df["DAY_OF_WEEK"].astype("float32") - 1.0
    df["DOW_SIN"] = np.sin(2 * np.pi * dow / 7.0).astype("float32")
    df["DOW_COS"] = np.cos(2 * np.pi * dow / 7.0).astype("float32")
    month = df["MONTH"].astype("float32") - 1.0
    df["MONTH_SIN"] = np.sin(2 * np.pi * month / 12.0).astype("float32")
    df["MONTH_COS"] = np.cos(2 * np.pi * month / 12.0).astype("float32")
    doy = dates.dt.dayofyear.to_numpy(dtype="float32", na_value=np.nan) - 1.0
    df["DOY_SIN"] = np.sin(2 * np.pi * doy / 365.25).astype("float32")
    df["DOY_COS"] = np.cos(2 * np.pi * doy / 365.25).astype("float32")
    weekend = df["DAY_OF_WEEK"].isin([6, 7]).astype("float32")
    weekend[df["DAY_OF_WEEK"].isna()] = np.nan
    df["IS_WEEKEND"] = weekend
    df["EVENING_BANK"] = ((hour >= 19) & (hour < 22)).astype("float32")
    md = (dates.dt.month * 100 + dates.dt.day).to_numpy(dtype="float32", na_value=np.nan)
    df["JULY4_WINDOW"] = ((md >= 701) & (md <= 707)).astype("float32")
    df["THANKSGIVING_WINDOW"] = ((md >= 1122) & (md <= 1128)).astype("float32")
    df["CHRISTMAS_WINDOW"] = ((md >= 1220) & (md <= 1231)).astype("float32")
    return df


def add_te_features(out, raw, te):
    """Out-of-fold target-encoding rates, frozen from 2022; applied per row."""
    df = out
    if not te:
        for c in TE_FEATURES:
            df[c] = np.nan
        return df
    dep = df["CRS_DEP_TIME_MINUTES"].to_numpy()
    origin = raw["ORIGIN"].astype(str).to_numpy() if "ORIGIN" in raw else np.array([""] * len(df), dtype=object)
    dest = raw["DEST"].astype(str).to_numpy() if "DEST" in raw else np.array([""] * len(df), dtype=object)
    route, route_prior = te["route"], te["route_prior"]
    oh, oh_prior = te["oh"], te["oh_prior"]
    rmod, rsev, omod, osev = [], [], [], []
    for i in range(len(df)):
        rk = f"{origin[i]}|{dest[i]}"
        h = dep[i] / 60.0
        ok = None if np.isnan(h) else f"{origin[i]}|{int(h)}"
        rv = route.get(rk, route_prior)
        ov = oh.get(ok, oh_prior) if ok is not None else oh_prior
        rmod.append(rv[0]); rsev.append(rv[1]); omod.append(ov[0]); osev.append(ov[1])
    df["TE_ROUTE_MOD"] = np.asarray(rmod, dtype="float32")
    df["TE_ROUTE_SEV"] = np.asarray(rsev, dtype="float32")
    df["TE_ORIGIN_HOUR_MOD"] = np.asarray(omod, dtype="float32")
    df["TE_ORIGIN_HOUR_SEV"] = np.asarray(osev, dtype="float32")
    return df


def add_lookup_features(out, raw, lookups):
    """Schedule-only lookups (2022) applied per row; identical maths to preprocessing."""
    df = out
    if not lookups:
        for c in LOOKUP_FEATURES:
            df[c] = np.nan
        return df
    dep = df["CRS_DEP_TIME_MINUTES"].to_numpy()
    arr = df["CRS_ARR_TIME_MINUTES"].to_numpy()
    elapsed = df["CRS_ELAPSED_TIME"].to_numpy()
    origin = raw["ORIGIN"].astype(str).to_numpy() if "ORIGIN" in raw else np.array([""] * len(df), dtype=object)
    dest = raw["DEST"].astype(str).to_numpy() if "DEST" in raw else np.array([""] * len(df), dtype=object)
    dow = pd.to_numeric(raw["DAY_OF_WEEK"], errors="coerce").to_numpy() if "DAY_OF_WEEK" in raw else np.full(len(df), np.nan)
    month = pd.to_numeric(raw["MONTH"], errors="coerce").to_numpy() if "MONTH" in raw else np.full(len(df), np.nan)
    vd, va = lookups["vol_dep"], lookups["vol_arr"]
    em, er, eg = lookups["elapsed_month"], lookups["elapsed_route"], lookups["elapsed_global"]
    gd, ga = lookups["vol_dep_global"], lookups["vol_arr_global"]

    depv, arrv, padv = [], [], []
    for i in range(len(df)):
        hd, ha = dep[i] / 60.0, arr[i] / 60.0
        depv.append(gd if (np.isnan(hd) or np.isnan(dow[i])) else vd.get(f"{origin[i]}|{int(dow[i])}|{int(hd)}", gd))
        arrv.append(ga if (np.isnan(ha) or np.isnan(dow[i])) else va.get(f"{dest[i]}|{int(dow[i])}|{int(ha)}", ga))
        base = em.get(f"{origin[i]}|{dest[i]}|{int(month[i])}") if not np.isnan(month[i]) else None
        if base is None:
            base = er.get(f"{origin[i]}|{dest[i]}", eg)
        e = elapsed[i]
        padv.append(np.nan if np.isnan(e) else e - base)

    df["ORIGIN_DEP_HOUR_VOL"] = np.asarray(depv, dtype="float32")
    df["DEST_ARR_HOUR_VOL"] = np.asarray(arrv, dtype="float32")
    df["SCHED_PADDING_MIN"] = np.asarray(padv, dtype="float32")
    return df


def add_rotation_features(out, raw):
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
    prev_distance = g["DISTANCE"].shift(1)

    df["LEG_NUM_DAY"] = (g.cumcount() + 1).astype("int16")
    df["LEGS_TODAY"] = g["CRS_DEP_TIME_MINUTES"].transform("size").astype("int16")
    df["SCHED_TURNAROUND_MIN"] = (df["CRS_DEP_TIME_MINUTES"] - prev_arr).astype("float32")
    df["CUM_ELAPSED_TIME"] = (g["CRS_ELAPSED_TIME"].cumsum() - df["CRS_ELAPSED_TIME"]).astype("float32")
    df["CUM_DISTANCE"] = (g["DISTANCE"].cumsum() - df["DISTANCE"]).astype("float32")
    df["PREV_LEG_ELAPSED_TIME"] = prev_elapsed.astype("float32")
    df["PREV_LEG_ORIGIN"] = prev_origin
    df["PREV_LEG_DEST"] = prev_dest
    df["PREV_LEG_DISTANCE"] = prev_distance.astype("float32")
    rep = (prev_dest != df["_origin"]).astype("float32")
    rep[prev_dest.isna()] = np.nan
    df["REPOSITIONED"] = rep

    return df.drop(columns=["_tail", "_date", "_origin", "_dest"]).sort_index()


def to_model_frame(raw, categories, lookups=None, te=None):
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
    out = add_lookup_features(out, raw, lookups)
    out = add_te_features(out, raw, te)
    if USE_ROTATION_FEATURES:
        out = add_rotation_features(out, raw)

    for c in CATEGORICAL_COLS:
        source = out[c] if c in out.columns else col(c)
        out[c] = pd.Categorical(source.astype("object"), categories=categories[c])
    return out[MODEL_FEATURES]


class FlightDelayModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model, categories, lookups=None, te=None):
        self.model = model  # fitted LGBMClassifier; class ids follow CLASS_NAMES
        self.categories = categories  # {categorical col: categories seen in training}
        self.lookups = lookups or {}  # schedule-only reference tables computed from 2022
        self.te = te or {}  # out-of-fold target-encoding tables frozen from 2022

    def predict(self, context, model_input, params=None):
        frame = to_model_frame(pd.DataFrame(model_input), self.categories, self.lookups, self.te)
        ids = np.argmax(self.model.predict_proba(frame), axis=1)
        return [CLASS_NAMES[i] for i in ids]
