from pathlib import Path
import gc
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
    "TIGHT_TURNAROUND",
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
OUTPUT_COLUMNS = MODEL_FEATURES + ["YEAR", LABEL]
CSV_PATH = PROJECT_ROOT / "data" / "data.csv"
PARQUET_PATH = PROJECT_ROOT / "data" / "data.parquet"
TRAIN_PATH = PROJECT_ROOT / "data" / "train_flights.parquet"


def hhmm_to_minutes(values):
    values = pd.to_numeric(values, errors="coerce")
    values = values.mask(values.eq(2400), 0)
    hours = values.floordiv(100)
    minutes = values.mod(100)
    valid = hours.between(0, 23) & minutes.between(0, 59)
    return (hours * 60 + minutes).where(valid).astype("float32")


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


def add_schedule_features(flights):
    df = flights
    elapsed = df["CRS_ELAPSED_TIME"].astype("float32")
    dist = df["DISTANCE"].astype("float32")
    dep = df["CRS_DEP_TIME_MINUTES"].astype("float32")
    arr = df["CRS_ARR_TIME_MINUTES"].astype("float32")

    df["IMPLIED_SPEED_MPH"] = np.where(elapsed > 0, dist / (elapsed / 60.0), np.nan).astype("float32")
    df["IS_OVERNIGHT"] = (arr < dep).astype("float32")
    df["NET_TZ_SHIFT_MIN"] = ((((arr - dep) - elapsed + 720.0) % 1440.0) - 720.0).astype("float32")

    origin_s = df["ORIGIN"].astype("string")
    dest_s = df["DEST"].astype("string")
    carrier_s = df["OP_UNIQUE_CARRIER"].astype("string")
    df["ROUTE"] = (origin_s + "_" + dest_s).astype("category")
    df["CARRIER_ORIGIN"] = (carrier_s + "_" + origin_s).astype("category")
    df["CARRIER_DEST"] = (carrier_s + "_" + dest_s).astype("category")
    return df


def add_congestion_features(flights):
    df = flights
    df["_dep_h"] = df["CRS_DEP_TIME_MINUTES"].floordiv(60).astype("float32")
    df["_arr_h"] = df["CRS_ARR_TIME_MINUTES"].floordiv(60).astype("float32")

    df["ORIGIN_DEP_HOUR_VOL"] = (
        df.groupby(["ORIGIN", "FL_DATE", "_dep_h"], sort=False, observed=True)["CRS_DEP_TIME_MINUTES"]
        .transform("size")
        .astype("float32")
    )
    df["DEST_ARR_HOUR_VOL"] = (
        df.groupby(["DEST", "FL_DATE", "_arr_h"], sort=False, observed=True)["CRS_ARR_TIME_MINUTES"]
        .transform("size")
        .astype("float32")
    )
    df["CARRIER_ORIGIN_HOUR_VOL"] = (
        df.groupby(["OP_UNIQUE_CARRIER", "ORIGIN", "FL_DATE", "_dep_h"], sort=False, observed=True)["CRS_DEP_TIME_MINUTES"]
        .transform("size")
        .astype("float32")
    )

    arr_vol = (
        df.groupby(["DEST", "FL_DATE", "_arr_h"], sort=False, observed=True)
        .size()
        .rename("_origin_arr_vol")
    )
    arr_vol.index.names = ["ORIGIN", "FL_DATE", "_dep_h"]
    origin_arr_vol = (
        df[["ORIGIN", "FL_DATE", "_dep_h"]]
        .merge(arr_vol, on=["ORIGIN", "FL_DATE", "_dep_h"], how="left", sort=False)["_origin_arr_vol"]
        .fillna(0.0)
        .to_numpy(dtype="float32")
    )
    df["ORIGIN_TOTAL_HOUR_OPS"] = (df["ORIGIN_DEP_HOUR_VOL"].to_numpy(dtype="float32") + origin_arr_vol).astype("float32")

    return df.drop(columns=["_dep_h", "_arr_h"])


def add_rotation_features(flights):
    df = flights.copy()
    raw_tail = df["TAIL_NUM"] if "TAIL_NUM" in df else pd.Series(np.nan, index=df.index)
    df = (
        df.sort_values(["TAIL_NUM", "FL_DATE", "CRS_DEP_TIME_MINUTES"], kind="stable", na_position="last")
        if "TAIL_NUM" in df
        else df.sort_values(["FL_DATE", "CRS_DEP_TIME_MINUTES"], kind="stable", na_position="last")
    )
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
    tight = (df["SCHED_TURNAROUND_MIN"] < 45.0).astype("float32")
    tight[df["SCHED_TURNAROUND_MIN"].isna()] = np.nan
    df["TIGHT_TURNAROUND"] = tight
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


def build_training_data(flights, verbose=True):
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

    flights = add_time_features(flights)
    flights = add_schedule_features(flights)
    flights = add_congestion_features(flights)
    flights = add_rotation_features(flights)
    report(f"Built time, schedule, congestion, and rotation features on {len(flights):,} rows")

    flights[LABEL] = pd.cut(
        flights[TARGET],
        bins=[-float("inf"), 15, 60, float("inf")],
        labels=CLASSES,
        right=False,
    )
    flights[LABEL] = flights[LABEL].cat.reorder_categories(CLASSES, ordered=True)

    required_outputs = [c for c in OUTPUT_COLUMNS if c not in ROTATION_FEATURES]
    missing_features = flights[required_outputs].isna().any(axis=1)
    report(f"Removed rows with missing output values: {missing_features.sum():,}")
    flights = flights.loc[~missing_features]

    return flights[OUTPUT_COLUMNS].copy()


def process_data(csv_path=CSV_PATH, parquet_path=None, output_path=TRAIN_PATH, chunk_days=30):
    """Build train_flights.parquet block by block (whole days), so peak RAM stays bounded.

    Each block contains complete FL_DATEs, which is what rotation (tail-day groups) and
    congestion (airport-date-hour counts) require to stay correct across blocks.
    """
    parquet_path = parquet_path or PARQUET_PATH
    if not Path(parquet_path).exists() or not set(KEEP).issubset(get_parquet_columns(parquet_path)):
        convert_csv_to_parquet(csv_path, parquet_path)

    dates = pd.read_parquet(parquet_path, columns=["FL_DATE"])["FL_DATE"].dt.normalize()
    unique_dates = sorted(pd.unique(dates))
    del dates
    gc.collect()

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

            processed = build_training_data(chunk, verbose=False)
            del chunk
            gc.collect()
            if processed.empty:
                del processed
                continue

            # Write categoricals as plain strings; training re-casts CATEGORICAL_COLS. This keeps
            # every block's schema identical so one ParquetWriter can append them all.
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