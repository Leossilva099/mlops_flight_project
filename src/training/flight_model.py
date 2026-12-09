import mlflow.pyfunc
import numpy as np
import pandas as pd

try:
    from recency import RECENCY_FEATURES, add_recency_features
    from rotation import LOOKBACK_DAYS, ROTATION_FEATURES, add_rotation_features
except ImportError:
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "preprocessing"))
    from recency import RECENCY_FEATURES, add_recency_features
    from rotation import LOOKBACK_DAYS, ROTATION_FEATURES, add_rotation_features

CLASS_NAMES = ["on_time", "moderate_delay", "severe_delay"]
CATEGORICAL_COLS = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "PREV_LEG_ORIGIN"]
TIME_FEATURES = ["HOUR_SIN", "HOUR_COS", "DOW_SIN", "DOW_COS", "MONTH_SIN", "MONTH_COS",
                 "DOY_SIN", "DOY_COS", "THANKSGIVING_WINDOW", "CHRISTMAS_WINDOW"]
LOOKUP_FEATURES = ["DEST_ARR_HOUR_VOL", "SCHED_PADDING_MIN"]
TE_FEATURES = ["TE_ROUTE_MOD", "TE_ROUTE_SEV", "TE_ORIGIN_HOUR_MOD", "TE_ORIGIN_HOUR_SEV"]
MODEL_FEATURES = ["MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST",
                  "CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"] + TIME_FEATURES + LOOKUP_FEATURES + TE_FEATURES + ROTATION_FEATURES + RECENCY_FEATURES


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
    md = (dates.dt.month * 100 + dates.dt.day).to_numpy(dtype="float32", na_value=np.nan)
    df["THANKSGIVING_WINDOW"] = ((md >= 1122) & (md <= 1128)).astype("float32")
    df["CHRISTMAS_WINDOW"] = ((md >= 1220) & (md <= 1231)).astype("float32")
    return df


def add_te_features(out, raw, te):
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
    va = lookups["vol_arr"]
    em, er, eg = lookups["elapsed_month"], lookups["elapsed_route"], lookups["elapsed_global"]
    ga = lookups["vol_arr_global"]

    arrv, padv = [], []
    for i in range(len(df)):
        ha = arr[i] / 60.0
        arrv.append(ga if (np.isnan(ha) or np.isnan(dow[i])) else va.get(f"{dest[i]}|{int(dow[i])}|{int(ha)}", ga))
        base = em.get(f"{origin[i]}|{dest[i]}|{int(month[i])}") if not np.isnan(month[i]) else None
        if base is None:
            base = er.get(f"{origin[i]}|{dest[i]}", eg)
        e = elapsed[i]
        padv.append(np.nan if np.isnan(e) else e - base)

    df["DEST_ARR_HOUR_VOL"] = np.asarray(arrv, dtype="float32")
    df["SCHED_PADDING_MIN"] = np.asarray(padv, dtype="float32")
    return df


def to_model_frame(raw, categories, lookups=None, te=None):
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
    context_features = ROTATION_FEATURES + RECENCY_FEATURES
    rotation_features = [c for c in ROTATION_FEATURES if c in MODEL_FEATURES]
    recency_features = [c for c in RECENCY_FEATURES if c in MODEL_FEATURES]
    need_rotation = not all(c in raw.columns for c in rotation_features)
    need_recency = not all(c in raw.columns for c in recency_features)
    if need_rotation or need_recency:
        work = out.copy()
        for name in ("TAIL_NUM", "FL_DATE", "ORIGIN", "DEST", "OP_UNIQUE_CARRIER"):
            work[name] = col(name)
        if need_rotation:
            work = add_rotation_features(work)
        if need_recency:
            work = add_recency_features(work, None)
        for c in context_features:
            out[c] = work[c] if c in work.columns else (raw[c] if c in raw.columns else np.nan)
    else:
        for c in context_features:
            out[c] = raw[c] if c in raw.columns else np.nan

    for c in CATEGORICAL_COLS:
        source = out[c] if c in out.columns else col(c)
        out[c] = pd.Categorical(source.astype("object"), categories=categories[c])
    return out[MODEL_FEATURES]


class FlightDelayModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model, categories, lookups=None, te=None, features=None):
        self.model = model
        self.categories = categories
        self.lookups = lookups or {}
        self.te = te or {}
        self.features = list(features) if features else list(MODEL_FEATURES)

    def predict(self, context, model_input, params=None):
        frame = to_model_frame(pd.DataFrame(model_input), self.categories, self.lookups, self.te)
        ids = np.argmax(self.model.predict_proba(frame[self.features]), axis=1)
        return [CLASS_NAMES[i] for i in ids]
