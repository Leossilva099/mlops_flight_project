from pathlib import Path
import gc
import json
import os
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from eda.data_utils import KEEP, TARGET, convert_csv_to_parquet, get_parquet_columns, load_flights


LABEL = "ARR_DELAY_SEVERITY"
CLASSES = ["on_time", "moderate_delay", "severe_delay"]
ROTATION_FEATURES = [
    "LEG_NUM_DAY",
    "LEGS_TODAY",
    "SCHED_TURNAROUND_MIN",
    "CUM_ELAPSED_TIME",
    "CUM_DISTANCE",
    "PREV_LEG_ELAPSED_TIME",
    "PREV_LEG_ORIGIN",
    "PREV_LEG_DEST",
    "PREV_LEG_DISTANCE",
    "REPOSITIONED",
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
# Rotation features depend on other flights of the same tail in the request; the leaderboard
# sends sparse samples, so they are unreliable at serving. Keep the code, disable by default.
USE_ROTATION_FEATURES = False
# Schedule-only lookups computed from 2022: available for any single flight at serving.
LOOKUP_FEATURES = ["ORIGIN_DEP_HOUR_VOL", "DEST_ARR_HOUR_VOL", "SCHED_PADDING_MIN"]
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
] + TIME_FEATURES + LOOKUP_FEATURES + (ROTATION_FEATURES if USE_ROTATION_FEATURES else [])

OUTPUT_COLUMNS = MODEL_FEATURES + ["YEAR", LABEL]
CSV_PATH = PROJECT_ROOT / "data" / "data.csv"
PARQUET_PATH = PROJECT_ROOT / "data" / "data.parquet"
TRAIN_PATH = PROJECT_ROOT / "data" / "train_flights.parquet"
LOOKUPS_PATH = PROJECT_ROOT / "data" / "lookups.json"


def hhmm_to_minutes(values):
    values = pd.to_numeric(values, errors="coerce")
    values = values.mask(values.eq(2400), 0)
    hours = values.floordiv(100)
    minutes = values.mod(100)
    valid = hours.between(0, 23) & minutes.between(0, 59)
    return (hours * 60 + minutes).where(valid).astype("float32")


def build_lookups(parquet_path, min_route=10, min_month=30):
    """Schedule-only reference tables from 2022 (no target, so no leakage).

    vol_dep/vol_arr: mean flights per (airport, day-of-week, hour) per date.
    elapsed_route/elapsed_month: mean scheduled block time per route / route+month.
    """
    reader = pq.ParquetFile(parquet_path)
    cols = ["FL_DATE", "MONTH", "DAY_OF_WEEK", "ORIGIN", "DEST", "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME"]
    dep_counts, arr_counts, month_sum, route_sum = {}, {}, {}, {}
    gsum, gcount = 0.0, 0
    dates_by_dow = {}

    for batch in reader.iter_batches(batch_size=200_000, columns=cols):
        b = batch.to_pandas()
        b = b[b["FL_DATE"].dt.year == 2022]
        if b.empty:
            continue
        b = b.assign(
            dep_h=(hhmm_to_minutes(b["CRS_DEP_TIME"]) // 60),
            arr_h=(hhmm_to_minutes(b["CRS_ARR_TIME"]) // 60),
        )
        b = b[b["dep_h"].notna() & b["arr_h"].notna() & b["CRS_ELAPSED_TIME"].notna()]
        for (o, dow, h), v in b.groupby(["ORIGIN", "DAY_OF_WEEK", "dep_h"]).size().items():
            dep_counts[(o, int(dow), int(h))] = dep_counts.get((o, int(dow), int(h)), 0) + int(v)
        for (d, dow, h), v in b.groupby(["DEST", "DAY_OF_WEEK", "arr_h"]).size().items():
            arr_counts[(d, int(dow), int(h))] = arr_counts.get((d, int(dow), int(h)), 0) + int(v)
        for (o, d, m), row in b.groupby(["ORIGIN", "DEST", "MONTH"])["CRS_ELAPSED_TIME"].agg(["sum", "count"]).iterrows():
            s, c = float(row["sum"]), int(row["count"])
            prev = month_sum.get((o, d, int(m)), (0.0, 0))
            month_sum[(o, d, int(m))] = (prev[0] + s, prev[1] + c)
        for (o, d), row in b.groupby(["ORIGIN", "DEST"])["CRS_ELAPSED_TIME"].agg(["sum", "count"]).iterrows():
            s, c = float(row["sum"]), int(row["count"])
            prev = route_sum.get((o, d), (0.0, 0))
            route_sum[(o, d)] = (prev[0] + s, prev[1] + c)
        gsum += float(b["CRS_ELAPSED_TIME"].sum())
        gcount += int(len(b))
        for dow, date in b[["DAY_OF_WEEK", "FL_DATE"]].drop_duplicates().itertuples(index=False):
            dates_by_dow.setdefault(int(dow), set()).add(date)

    n_dates = {dow: len(dates) for dow, dates in dates_by_dow.items()}
    total_dates = sum(n_dates.values()) or 1

    def key(*parts):
        return "|".join(str(p) for p in parts)

    return {
        "vol_dep": {key(o, dow, h): c / n_dates.get(dow, 1) for (o, dow, h), c in dep_counts.items()},
        "vol_arr": {key(d, dow, h): c / n_dates.get(dow, 1) for (d, dow, h), c in arr_counts.items()},
        "vol_dep_global": sum(dep_counts.values()) / (total_dates * 24),
        "vol_arr_global": sum(arr_counts.values()) / (total_dates * 24),
        "elapsed_month": {key(o, d, m): s / c for (o, d, m), (s, c) in month_sum.items() if c >= min_month},
        "elapsed_route": {key(o, d): s / c for (o, d), (s, c) in route_sum.items() if c >= min_route},
        "elapsed_global": (gsum / gcount) if gcount else 0.0,
    }


def apply_lookup_features(df, lookups):
    """Map schedule-only lookups onto a frame; used identically by training and serving."""
    dep_h = (df["CRS_DEP_TIME_MINUTES"].to_numpy() // 60)
    arr_h = (df["CRS_ARR_TIME_MINUTES"].to_numpy() // 60)
    origin = df["ORIGIN"].astype(str).to_numpy()
    dest = df["DEST"].astype(str).to_numpy()
    dow = df["DAY_OF_WEEK"].to_numpy()
    month = df["MONTH"].to_numpy()
    elapsed = df["CRS_ELAPSED_TIME"].to_numpy()
    vol_dep, vol_arr = lookups["vol_dep"], lookups["vol_arr"]
    em, er, eg = lookups["elapsed_month"], lookups["elapsed_route"], lookups["elapsed_global"]

    dep_vals, arr_vals, pad_vals = [], [], []
    for i in range(len(df)):
        hd, ha = dep_h[i], arr_h[i]
        d = dow[i]
        if np.isnan(hd) or np.isnan(d):
            dep_vals.append(lookups["vol_dep_global"])
        else:
            dep_vals.append(vol_dep.get(f"{origin[i]}|{int(d)}|{int(hd)}", lookups["vol_dep_global"]))
        if np.isnan(ha) or np.isnan(d):
            arr_vals.append(lookups["vol_arr_global"])
        else:
            arr_vals.append(vol_arr.get(f"{dest[i]}|{int(d)}|{int(ha)}", lookups["vol_arr_global"]))
        m = month[i]
        base = em.get(f"{origin[i]}|{dest[i]}|{int(m)}") if not np.isnan(m) else None
        if base is None:
            base = er.get(f"{origin[i]}|{dest[i]}", eg)
        e = elapsed[i]
        pad_vals.append(np.nan if np.isnan(e) else e - base)

    df["ORIGIN_DEP_HOUR_VOL"] = np.asarray(dep_vals, dtype="float32")
    df["DEST_ARR_HOUR_VOL"] = np.asarray(arr_vals, dtype="float32")
    df["SCHED_PADDING_MIN"] = np.asarray(pad_vals, dtype="float32")
    return df


def add_time_features(flights):
    df = flights
    hour = df["CRS_DEP_TIME_MINUTES"] / 60.0
    df["HOUR_SIN"] = np.sin(2 * np.pi * hour / 24.0).astype("float32")
    df["HOUR_COS"] = np.cos(2 * np.pi * hour / 24.0).astype("float32")
    dow = df["DAY_OF_WEEK"].astype("float32") - 1.0
    df["DOW_SIN"] = np.sin(2 * np.pi * dow / 7.0).astype("float32")
    df["DOW_COS"] = np.cos(2 * np.pi * dow / 7.0).astype("float32")
    month = df["MONTH"].astype("float32") - 1.0
    df["MONTH_SIN"] = np.sin(2 * np.pi * month / 12.0).astype("float32")
    df["MONTH_COS"] = np.cos(2 * np.pi * month / 12.0).astype("float32")
    doy = df["FL_DATE"].dt.dayofyear.astype("float32") - 1.0
    df["DOY_SIN"] = np.sin(2 * np.pi * doy / 365.25).astype("float32")
    df["DOY_COS"] = np.cos(2 * np.pi * doy / 365.25).astype("float32")
    df["IS_WEEKEND"] = df["DAY_OF_WEEK"].isin([6, 7]).astype("float32")
    df["EVENING_BANK"] = ((hour >= 19) & (hour < 22)).astype("float32")
    md = df["FL_DATE"].dt.month * 100 + df["FL_DATE"].dt.day
    df["JULY4_WINDOW"] = ((md >= 701) & (md <= 707)).astype("float32")
    df["THANKSGIVING_WINDOW"] = ((md >= 1122) & (md <= 1128)).astype("float32")
    df["CHRISTMAS_WINDOW"] = ((md >= 1220) & (md <= 1231)).astype("float32")
    return df


def add_rotation_features(flights):
    df = flights.copy()
    raw_tail = df["TAIL_NUM"] if "TAIL_NUM" in df else pd.Series(np.nan, index=df.index)
    df = df.sort_values(["TAIL_NUM", "FL_DATE", "CRS_DEP_TIME_MINUTES"], kind="stable", na_position="last") if "TAIL_NUM" in df else df.sort_values(["FL_DATE", "CRS_DEP_TIME_MINUTES"], kind="stable", na_position="last")
    tail = raw_tail.reindex(df.index).astype("object")
    tail = tail.where(tail.notna(), pd.Series([f"__row_{i}" for i in range(len(tail))], index=df.index))
    date = df["FL_DATE"].astype("object").where(df["FL_DATE"].notna(), "__nodate")
    df["_tail"], df["_date"] = tail, date

    g = df.groupby(["_tail", "_date"], sort=False)
    prev_arr = g["CRS_ARR_TIME_MINUTES"].shift(1)
    prev_elapsed = g["CRS_ELAPSED_TIME"].shift(1)
    prev_origin = g["ORIGIN"].shift(1)
    prev_dest = g["DEST"].shift(1)
    prev_distance = g["DISTANCE"].shift(1)

    df["LEG_NUM_DAY"] = (g.cumcount() + 1).astype("int16")
    df["LEGS_TODAY"] = g["CRS_DEP_TIME_MINUTES"].transform("size").astype("int16")
    df["SCHED_TURNAROUND_MIN"] = (df["CRS_DEP_TIME_MINUTES"] - prev_arr).astype("float32")
    df["CUM_ELAPSED_TIME"] = (g["CRS_ELAPSED_TIME"].cumsum() - df["CRS_ELAPSED_TIME"]).astype("float32")
    df["CUM_DISTANCE"] = (g["DISTANCE"].cumsum() - df["DISTANCE"]).astype("float32")
    df["PREV_LEG_ELAPSED_TIME"] = prev_elapsed.astype("float32")
    df["PREV_LEG_ORIGIN"] = prev_origin.astype("category")
    df["PREV_LEG_DEST"] = prev_dest.astype("category")
    df["PREV_LEG_DISTANCE"] = prev_distance.astype("float32")
    rep = (prev_dest.astype("object") != df["ORIGIN"].astype("object")).astype("float32")
    rep[prev_dest.isna()] = float("nan")
    df["REPOSITIONED"] = rep

    return df.drop(columns=["_tail", "_date"]).sort_index()


def build_training_data(flights, verbose=True, lookups=None):
    def report(message):
        if verbose:
            print(message)

    initial_rows = len(flights)
    flights = flights.drop_duplicates()
    report(f"Removed duplicate rows: {initial_rows - len(flights):,}")

    before = len(flights)
    flights = flights[flights[TARGET].notna()]
    report(f"Removed rows without target: {before - len(flights):,}")

    before = len(flights)
    flights = flights[flights["FL_DATE"].between("2022-01-01", "2023-12-31")]
    report(f"Removed rows outside 2022-2023: {before - len(flights):,}")

    before = len(flights)
    flights = flights[flights["CRS_ELAPSED_TIME"].gt(0)]
    report(f"Removed rows with invalid duration: {before - len(flights):,}")

    flights["YEAR"] = flights["FL_DATE"].dt.year.astype("int16")
    flights["CRS_DEP_TIME_MINUTES"] = hhmm_to_minutes(flights["CRS_DEP_TIME"])
    flights["CRS_ARR_TIME_MINUTES"] = hhmm_to_minutes(flights["CRS_ARR_TIME"])
    before = len(flights)
    flights = flights[
        flights["CRS_DEP_TIME_MINUTES"].notna()
        & flights["CRS_ARR_TIME_MINUTES"].notna()
    ]
    report(f"Removed rows with invalid scheduled times: {before - len(flights):,}")

    before = len(flights)
    flights = add_time_features(flights)
    if lookups:
        flights = apply_lookup_features(flights, lookups)
    else:
        for c in LOOKUP_FEATURES:
            flights[c] = np.nan
    if USE_ROTATION_FEATURES:
        flights = add_rotation_features(flights)
    report(f"Built time{' + lookup' if lookups else ''}{' + rotation' if USE_ROTATION_FEATURES else ''} features on {len(flights):,} rows")

    flights[LABEL] = pd.cut(
        flights[TARGET],
        bins=[-float("inf"), 15, 60, float("inf")],
        labels=CLASSES,
        right=False,
    )
    flights[LABEL] = flights[LABEL].cat.reorder_categories(CLASSES, ordered=True)

    required_outputs = [c for c in OUTPUT_COLUMNS if c not in ROTATION_FEATURES and c not in LOOKUP_FEATURES]
    missing_features = flights[required_outputs].isna().any(axis=1)
    report(f"Removed rows with missing output values: {missing_features.sum():,}")
    flights = flights.loc[~missing_features]

    return flights[OUTPUT_COLUMNS].copy()


def process_data(csv_path=CSV_PATH, parquet_path=None, output_path=TRAIN_PATH, chunk_days=30):
    parquet_path = parquet_path or PARQUET_PATH
    if not Path(parquet_path).exists() or not set(KEEP).issubset(get_parquet_columns(parquet_path)):
        convert_csv_to_parquet(csv_path, parquet_path)

    dates = pd.read_parquet(parquet_path, columns=["FL_DATE"])["FL_DATE"].dt.normalize()
    unique_dates = sorted(pd.unique(dates))
    del dates
    gc.collect()

    lookups = build_lookups(parquet_path)
    Path(LOOKUPS_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(LOOKUPS_PATH).write_text(json.dumps(lookups))
    print(f"  lookups written to {LOOKUPS_PATH} ({len(lookups['vol_dep'])} dep keys)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).unlink(missing_ok=True)
    writer, writer_schema = None, None
    total = len(unique_dates)
    try:
        for start in range(0, total, chunk_days):
            batch = unique_dates[start:start + chunk_days]
            lo, hi = pd.Timestamp(batch[0]), pd.Timestamp(batch[-1]) + pd.Timedelta(days=1)
            table = pq.read_table(parquet_path, filters=[("FL_DATE", ">=", lo), ("FL_DATE", "<", hi)])
            chunk = table.to_pandas()
            del table

            processed = build_training_data(chunk, verbose=False, lookups=lookups)
            del chunk
            gc.collect()
            if processed.empty:
                del processed
                continue

            
            for column in processed.columns:
                if str(processed[column].dtype) == "category":
                    processed[column] = processed[column].astype("object")

            arrow = pa.Table.from_pandas(processed, preserve_index=False)
            del processed
            if writer is None:
                writer_schema = arrow.schema
                writer = pq.ParquetWriter(output_path, writer_schema, compression="snappy")
            elif arrow.schema != writer_schema:
                arrow = arrow.cast(writer_schema, safe=False)
            writer.write_table(arrow)
            del arrow
            gc.collect()
            print(f"  [{min(start + chunk_days, total):>3}/{total}] days processed")
    finally:
        if writer is not None:
            writer.close()

    return output_path


def main():
    chunk_days = int(os.getenv("PREPROCESS_CHUNK_DAYS", "30"))
    output = process_data(chunk_days=chunk_days)
    print(f"Processed data written to {output}")


if __name__ == "__main__":
    main()
