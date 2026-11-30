import mlflow.pyfunc
import numpy as np
import pandas as pd

CLASS_NAMES = ["on_time", "moderate_delay", "severe_delay"]
CATEGORICAL_COLS = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "ROUTE",
    "CARRIER_ORIGIN",
    "CARRIER_DEST",
    "PREV_LEG_ORIGIN",
    "PREV_LEG_DEST",
]
TIME_FEATURES = [
    "HOUR_SIN",
    "HOUR_COS",
    "DOW_SIN",
    "DOW_COS",
    "MONTH_SIN",
    "MONTH_COS",
    "DOY_SIN",
    "DOY_COS",
    "IS_WEEKEND",
    "EVENING_BANK",
    "JULY4_WINDOW",
    "THANKSGIVING_WINDOW",
    "CHRISTMAS_WINDOW",
]
SCHEDULE_FEATURES = [
    "IMPLIED_SPEED_MPH",
    "IS_OVERNIGHT",
    "NET_TZ_SHIFT_MIN",
    "ROUTE",
    "CARRIER_ORIGIN",
    "CARRIER_DEST",
]
CONGESTION_FEATURES = [
    "ORIGIN_DEP_HOUR_VOL",
    "DEST_ARR_HOUR_VOL",
    "ORIGIN_TOTAL_HOUR_OPS",
    "CARRIER_ORIGIN_HOUR_VOL",
]
ROTATION_FEATURES = [
    "LEG_NUM_DAY",
    "LEGS_TODAY",
    "SCHED_TURNAROUND_MIN",
    "TIGHT_TURNAROUND",
    "CUM_ELAPSED_TIME",
    "CUM_DISTANCE",
    "PREV_LEG_ELAPSED_TIME",
    "PREV_LEG_ORIGIN",
    "PREV_LEG_DEST",
    "PREV_LEG_DISTANCE",
    "REPOSITIONED",
]
MODEL_FEATURES = [
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME_MINUTES",
    "CRS_ARR_TIME_MINUTES",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
] + TIME_FEATURES + SCHEDULE_FEATURES + CONGESTION_FEATURES + ROTATION_FEATURES


def hhmm_to_minutes(values):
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


def add_schedule_features(out, raw):
    df = out.copy()
    elapsed = df["CRS_ELAPSED_TIME"].astype("float32")
    dist = df["DISTANCE"].astype("float32")
    dep = df["CRS_DEP_TIME_MINUTES"].astype("float32")
    arr = df["CRS_ARR_TIME_MINUTES"].astype("float32")

    df["IMPLIED_SPEED_MPH"] = np.where(elapsed > 0, dist / (elapsed / 60.0), np.nan).astype("float32")
    overnight = (arr < dep).astype("float32")
    overnight[arr.isna() | dep.isna()] = np.nan
    df["IS_OVERNIGHT"] = overnight
    df["NET_TZ_SHIFT_MIN"] = ((((arr - dep) - elapsed + 720.0) % 1440.0) - 720.0).astype("float32")

    origin_s = raw["ORIGIN"].astype("string") if "ORIGIN" in raw else pd.Series(pd.NA, index=raw.index, dtype="string")
    dest_s = raw["DEST"].astype("string") if "DEST" in raw else pd.Series(pd.NA, index=raw.index, dtype="string")
    carrier_s = (
        raw["OP_UNIQUE_CARRIER"].astype("string")
        if "OP_UNIQUE_CARRIER" in raw
        else pd.Series(pd.NA, index=raw.index, dtype="string")
    )

    df["ROUTE"] = (origin_s + "_" + dest_s).astype("object").where(origin_s.notna() & dest_s.notna(), np.nan)
    df["CARRIER_ORIGIN"] = (carrier_s + "_" + origin_s).astype("object").where(carrier_s.notna() & origin_s.notna(), np.nan)
    df["CARRIER_DEST"] = (carrier_s + "_" + dest_s).astype("object").where(carrier_s.notna() & dest_s.notna(), np.nan)
    return df


def add_congestion_features(out, raw):
    df = out.copy()
    df["_origin"] = raw["ORIGIN"].astype("object") if "ORIGIN" in raw else pd.Series(np.nan, index=raw.index)
    df["_dest"] = raw["DEST"].astype("object") if "DEST" in raw else pd.Series(np.nan, index=raw.index)
    df["_carrier"] = raw["OP_UNIQUE_CARRIER"].astype("object") if "OP_UNIQUE_CARRIER" in raw else pd.Series(np.nan, index=raw.index)
    df["_date"] = pd.to_datetime(raw["FL_DATE"], errors="coerce") if "FL_DATE" in raw else pd.Series(pd.NaT, index=raw.index)
    df["_dep_h"] = df["CRS_DEP_TIME_MINUTES"].floordiv(60).astype("float32")
    df["_arr_h"] = df["CRS_ARR_TIME_MINUTES"].floordiv(60).astype("float32")

    df["ORIGIN_DEP_HOUR_VOL"] = (
        df.groupby(["_origin", "_date", "_dep_h"], sort=False)["CRS_DEP_TIME_MINUTES"]
        .transform("size")
        .astype("float32")
    )
    df["DEST_ARR_HOUR_VOL"] = (
        df.groupby(["_dest", "_date", "_arr_h"], sort=False)["CRS_ARR_TIME_MINUTES"]
        .transform("size")
        .astype("float32")
    )
    df["CARRIER_ORIGIN_HOUR_VOL"] = (
        df.groupby(["_carrier", "_origin", "_date", "_dep_h"], sort=False)["CRS_DEP_TIME_MINUTES"]
        .transform("size")
        .astype("float32")
    )

    arr_vol = (
        df.groupby(["_dest", "_date", "_arr_h"], sort=False)
        .size()
        .rename("_origin_arr_vol")
    )
    arr_vol.index.names = ["_origin", "_date", "_dep_h"]
    origin_arr_vol = (
        df[["_origin", "_date", "_dep_h"]]
        .merge(arr_vol, on=["_origin", "_date", "_dep_h"], how="left", sort=False)["_origin_arr_vol"]
        .fillna(0.0)
        .to_numpy(dtype="float32")
    )
    total_ops = df["ORIGIN_DEP_HOUR_VOL"].to_numpy(dtype="float32") + origin_arr_vol
    df["ORIGIN_TOTAL_HOUR_OPS"] = total_ops.astype("float32")

    return df.drop(columns=["_origin", "_dest", "_carrier", "_date", "_dep_h", "_arr_h"])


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
    tight = (df["SCHED_TURNAROUND_MIN"] < 45.0).astype("float32")
    tight[df["SCHED_TURNAROUND_MIN"].isna()] = np.nan
    df["TIGHT_TURNAROUND"] = tight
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


def to_model_frame(raw, categories):
    def col(name):
        return raw[name] if name in raw else pd.Series(np.nan, index=raw.index)

    out = pd.DataFrame(index=raw.index)
    for c in ("MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "CRS_ELAPSED_TIME", "DISTANCE"):
        out[c] = pd.to_numeric(col(c), errors="coerce")
    out["CRS_DEP_TIME_MINUTES"] = hhmm_to_minutes(col("CRS_DEP_TIME"))
    out["CRS_ARR_TIME_MINUTES"] = hhmm_to_minutes(col("CRS_ARR_TIME"))

    out = add_time_features(out, raw)
    out = add_schedule_features(out, raw)
    out = add_congestion_features(out, raw)
    out = add_rotation_features(out, raw)

    for c in CATEGORICAL_COLS:
        source = out[c] if c in out.columns else col(c)
        out[c] = pd.Categorical(source.astype("object"), categories=categories[c])
    return out[MODEL_FEATURES]


class FlightDelayModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model, categories):
        self.model = model
        self.categories = categories

    def predict(self, context, model_input, params=None):
        frame = to_model_frame(pd.DataFrame(model_input), self.categories)
        ids = np.argmax(self.model.predict_proba(frame), axis=1)
        return [CLASS_NAMES[i] for i in ids]