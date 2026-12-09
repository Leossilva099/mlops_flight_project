import os

import numpy as np
import pandas as pd

LOOKBACK_DAYS = int(os.getenv("ROTATION_LOOKBACK_DAYS", "3"))

ROTATION_FEATURES = [
    "LEG_NUM_DAY",
    "LEGS_TODAY",
    "SCHED_TURNAROUND_MIN",
    "CUM_ELAPSED_TIME",
    "CUM_DISTANCE",
    "PREV_LEG_ELAPSED_TIME",
    "PREV_LEG_ORIGIN",
    "PREV_LEG_DISTANCE",
    "REPOSITIONED",
]
PREV_LEG_ORIGIN = "PREV_LEG_ORIGIN"

FLIGHT_COLUMNS = ["TAIL_NUM", "FL_DATE", "ORIGIN", "DEST", "CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"]


def hhmm_to_minutes(values):
    values = pd.to_numeric(values, errors="coerce")
    values = values.mask(values.eq(2400), 0)
    hours, minutes = values.floordiv(100), values.mod(100)
    valid = hours.between(0, 23) & minutes.between(0, 59)
    return (hours * 60 + minutes).where(valid).astype("float32")


def with_scheduled_minutes(frame):
    for raw, minutes in (("CRS_DEP_TIME", "CRS_DEP_TIME_MINUTES"), ("CRS_ARR_TIME", "CRS_ARR_TIME_MINUTES")):
        derived = hhmm_to_minutes(frame[raw]) if raw in frame.columns else pd.Series(np.nan, index=frame.index)
        if minutes not in frame.columns:
            frame[minutes] = derived
        else:
            frame[minutes] = frame[minutes].where(frame[minutes].notna(), derived)
    return frame


def add_rotation_features(frame, history=None):
    derived = [c for c in ("CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES") if c not in frame.columns]
    current = with_scheduled_minutes(frame.copy())
    current["_pos"] = np.arange(len(current))
    block = rotation_block(context(current, history))
    block = block[block["_current"].eq(1)].set_index("_pos")
    for column in ROTATION_FEATURES:
        current[column] = block[column].reindex(current["_pos"]).to_numpy()
    return current.drop(columns=["_pos"] + derived)


def context(frame, history):
    frames = [frame.assign(_current=1)]
    if history is not None and len(history):
        hist = with_scheduled_minutes(history.copy())
        hist = hist[hist["TAIL_NUM"].notna() & hist["FL_DATE"].notna()].assign(_current=0)
        frames.append(hist)
    context = pd.concat(frames, ignore_index=True, sort=False)
    for column in FLIGHT_COLUMNS:
        if column not in context.columns:
            context[column] = np.nan

    dates = pd.to_datetime(context["FL_DATE"], errors="coerce")
    day = dates.dt.strftime("%Y-%m-%d")
    tail = context["TAIL_NUM"].astype("object")
    unique = pd.Series([f"__row_{i}" for i in range(len(context))], index=context.index)
    context["_tail"] = tail.where(tail.notna(), unique)
    context["_day"] = day.where(day.notna(), unique)
    context["_dt"] = dates.where(dates.notna(), pd.NaT)

    context = context.sort_values(["_tail", "_day", "CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES"],
                                  kind="stable", na_position="last")
    key = ["_tail", "_day", "CRS_DEP_TIME_MINUTES", "ORIGIN", "DEST"]
    return context.drop_duplicates(subset=key, keep="first")


def rotation_block(context):
    out = context.copy()
    by_tail = out.groupby("_tail", sort=False)
    prev_day = by_tail["_day"].shift(1)
    prev_dt = by_tail["_dt"].shift(1)
    prev_arr = by_tail["CRS_ARR_TIME_MINUTES"].shift(1)
    prev_elapsed = by_tail["CRS_ELAPSED_TIME"].shift(1)
    prev_origin = by_tail["ORIGIN"].shift(1)
    prev_dest = by_tail["DEST"].shift(1)
    prev_distance = by_tail["DISTANCE"].shift(1)

    gap = (out["_dt"] - prev_dt).dt.days
    linked = prev_day.notna() & gap.le(LOOKBACK_DAYS)
    same_day = gap.eq(0)
    scheduled = np.where(same_day, out["CRS_DEP_TIME_MINUTES"] - prev_arr,
                         out["CRS_DEP_TIME_MINUTES"] + 1440 * gap - prev_arr)

    by_day = out.groupby(["_tail", "_day"], sort=False)
    out["LEG_NUM_DAY"] = (by_day.cumcount() + 1).astype("int16")
    out["LEGS_TODAY"] = by_day["CRS_DEP_TIME_MINUTES"].transform("size").astype("int16")
    out["SCHED_TURNAROUND_MIN"] = pd.Series(scheduled, index=out.index).where(linked).astype("float32")
    out["CUM_ELAPSED_TIME"] = (by_day["CRS_ELAPSED_TIME"].cumsum() - out["CRS_ELAPSED_TIME"]).astype("float32")
    out["CUM_DISTANCE"] = (by_day["DISTANCE"].cumsum() - out["DISTANCE"]).astype("float32")
    out["PREV_LEG_ELAPSED_TIME"] = prev_elapsed.where(linked).astype("float32")
    out["PREV_LEG_ORIGIN"] = prev_origin.where(linked)
    out["PREV_LEG_DISTANCE"] = prev_distance.where(linked).astype("float32")
    repositioned = (prev_dest.astype("object") != out["ORIGIN"].astype("object")).astype("float32")
    out["REPOSITIONED"] = repositioned.where(linked)
    return out
