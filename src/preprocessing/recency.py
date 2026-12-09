import os

import numpy as np
import pandas as pd

try:
    from .rotation import with_scheduled_minutes
except ImportError:
    from rotation import with_scheduled_minutes

WINDOW_DAYS = int(os.getenv("RECENCY_WINDOW_DAYS", "7"))
SHORT_DAYS = 3
DELAY_THRESHOLD = 15.0

RECENCY_FEATURES = [
    "H_TAIL_ARR_MEAN_3D",
    "H_TAIL_DELAY_RATE_7D",
    "H_TAIL_LAST_LEG_ARR_DELAY",
    "H_TAIL_TURN_MEAN_7D",
    "H_TURN_VS_TAIL_MEAN",
    "H_ORIGIN_HOUR_ARR_MEAN_7D",
    "H_DEST_HOUR_ARR_MEAN_7D",
    "H_ORIGIN_DAY_ARR_MEAN_7D",
    "H_ROUTE_HOUR_ARR_MEAN_7D",
    "H_CARRIER_HOUR_ARR_MEAN_7D",
    "H_CARRIER_ROUTE_ARR_MEAN_7D",
    "H_ORIGIN_HOUR_SHARE_7D",
]


def add_recency_features(frame, history):
    derived = [c for c in ("CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES") if c not in frame.columns]
    current = with_scheduled_minutes(frame.copy())
    current["_pos"] = np.arange(len(current))
    for column in RECENCY_FEATURES:
        current[column] = np.nan
    needed = {"TAIL_NUM", "ORIGIN", "DEST", "OP_UNIQUE_CARRIER", "CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES"}
    if not needed.issubset(current.columns) or history is None or not len(history) or "ARR_DELAY" not in history.columns:
        return current.drop(columns=["_pos"] + derived)

    hist = with_scheduled_minutes(history.copy())
    hist["_day"] = pd.to_datetime(hist["FL_DATE"], errors="coerce")
    hist["_dep_hour"] = np.floor(pd.to_numeric(hist["CRS_DEP_TIME_MINUTES"], errors="coerce") / 60.0)
    hist["_arr_hour"] = np.floor(pd.to_numeric(hist["CRS_ARR_TIME_MINUTES"], errors="coerce") / 60.0)
    hist["ARR_DELAY"] = pd.to_numeric(hist["ARR_DELAY"], errors="coerce")
    hist = hist[hist["_day"].notna() & hist["ARR_DELAY"].notna()]
    if hist.empty:
        return current.drop(columns=["_pos"] + derived)

    current_days = pd.to_datetime(current["FL_DATE"], errors="coerce")
    cur_keys = {
        "tail": join_key(current["TAIL_NUM"]),
        "origin_hour": join_key(current["ORIGIN"], current["CRS_DEP_TIME_MINUTES"] / 60.0),
        "dest_hour": join_key(current["DEST"], current["CRS_ARR_TIME_MINUTES"] / 60.0),
        "origin": join_key(current["ORIGIN"]),
        "route_hour": join_key(current["ORIGIN"], current["DEST"], current["CRS_DEP_TIME_MINUTES"] / 60.0),
        "carrier_hour": join_key(current["OP_UNIQUE_CARRIER"], current["ORIGIN"], current["CRS_DEP_TIME_MINUTES"] / 60.0),
        "carrier_route": join_key(current["OP_UNIQUE_CARRIER"], current["ORIGIN"], current["DEST"]),
    }
    hist_keys = {
        "origin_hour": join_key(hist["ORIGIN"], hist["_dep_hour"]),
        "dest_hour": join_key(hist["DEST"], hist["_arr_hour"]),
        "origin": join_key(hist["ORIGIN"]),
        "route_hour": join_key(hist["ORIGIN"], hist["DEST"], hist["_dep_hour"]),
        "carrier_hour": join_key(hist["OP_UNIQUE_CARRIER"], hist["ORIGIN"], hist["_dep_hour"]),
        "carrier_route": join_key(hist["OP_UNIQUE_CARRIER"], hist["ORIGIN"], hist["DEST"]),
    }

    for day in sorted(current_days.dropna().unique()):
        target = current_days.eq(day)
        window = hist[(hist["_day"] >= day - pd.Timedelta(days=WINDOW_DAYS)) & (hist["_day"] < day)]
        short = window[window["_day"] >= day - pd.Timedelta(days=SHORT_DAYS)]
        if window.empty:
            continue
        index = window.index
        ordered = window.sort_values(["TAIL_NUM", "_day", "CRS_DEP_TIME_MINUTES"], kind="stable")
        last_leg = ordered.groupby("TAIL_NUM", sort=False).tail(1)
        turn = ordered["CRS_DEP_TIME_MINUTES"] - ordered.groupby(["TAIL_NUM", "_day"], sort=False)["CRS_ARR_TIME_MINUTES"].shift(1)
        tail_turn = turn.groupby(ordered["TAIL_NUM"]).mean()
        airport_day = window.groupby("ORIGIN").size() / window.groupby("ORIGIN")["_day"].nunique()
        hour_day = (window.groupby(hist_keys["origin_hour"].loc[index]).size() /
                    window.groupby(hist_keys["origin_hour"].loc[index])["_day"].nunique())

        tables = [
            ("H_TAIL_ARR_MEAN_3D", mean(short, "TAIL_NUM"), "tail"),
            ("H_TAIL_DELAY_RATE_7D", rate(window, "TAIL_NUM"), "tail"),
            ("H_TAIL_LAST_LEG_ARR_DELAY", mean(last_leg, "TAIL_NUM"), "tail"),
            ("H_TAIL_TURN_MEAN_7D", tail_turn, "tail"),
            ("H_ORIGIN_HOUR_ARR_MEAN_7D", mean(window, hist_keys["origin_hour"].loc[index]), "origin_hour"),
            ("H_DEST_HOUR_ARR_MEAN_7D", mean(window, hist_keys["dest_hour"].loc[index]), "dest_hour"),
            ("H_ORIGIN_DAY_ARR_MEAN_7D", mean(window, hist_keys["origin"].loc[index]), "origin"),
            ("H_ROUTE_HOUR_ARR_MEAN_7D", mean(window, hist_keys["route_hour"].loc[index]), "route_hour"),
            ("H_CARRIER_HOUR_ARR_MEAN_7D", mean(window, hist_keys["carrier_hour"].loc[index]), "carrier_hour"),
            ("H_CARRIER_ROUTE_ARR_MEAN_7D", mean(window, hist_keys["carrier_route"].loc[index]), "carrier_route"),
            ("H_ORIGIN_HOUR_SHARE_7D", hour_day / hour_day.index.map(lambda k: airport_day.get(str(k).split("|")[0], np.nan)), "origin_hour"),
        ]
        for column, table, field in tables:
            values = cur_keys[field][target].map(table).to_numpy()
            if column == "H_TAIL_TURN_MEAN_7D" and "SCHED_TURNAROUND_MIN" in current.columns:
                current.loc[target, "H_TURN_VS_TAIL_MEAN"] = current.loc[target, "SCHED_TURNAROUND_MIN"].to_numpy() - values
            current.loc[target, column] = values
    return current.drop(columns=["_pos"] + derived)


def mean(frame, keys):
    grouper = frame[keys] if isinstance(keys, str) else keys
    return frame["ARR_DELAY"].groupby(grouper).mean()


def rate(frame, keys):
    grouper = frame[keys] if isinstance(keys, str) else keys
    return frame["ARR_DELAY"].ge(DELAY_THRESHOLD).groupby(grouper).mean()


def join_key(*parts):
    pieces = []
    for part in parts:
        if pd.api.types.is_numeric_dtype(part):
            pieces.append(np.floor(part.astype("float64")).astype("Int64").astype(str))
        else:
            pieces.append(part.astype("object").astype(str))
    valid = pd.Series(True, index=parts[0].index)
    for piece in pieces:
        valid &= piece.notna() & piece.ne("<NA>")
    key = pd.Series(np.nan, index=parts[0].index, dtype="object")
    key[valid] = pieces[0][valid]
    for piece in pieces[1:]:
        key[valid] = key[valid] + "|" + piece[valid]
    return key
