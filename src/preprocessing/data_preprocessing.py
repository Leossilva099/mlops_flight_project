from pathlib import Path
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
    "REPOSITIONED",
]
TIME_FEATURES = [
    "DEP_HOUR",
    "ARR_HOUR",
    "IS_WEEKEND",
    "DAY_OF_YEAR",
    "WEEK_OF_YEAR",
    "IS_REDEYE",
    "ARR_NEXT_DAY",
    "BLOCK_PER_MILE",
    "SCHED_SPEED_MPH",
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
] + TIME_FEATURES + ROTATION_FEATURES
# YEAR is kept only so training can split 2022 (train) / 2023 (test); it is not a model feature.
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
    """Time-of-day / calendar / schedule-intensity features, all from fields the API receives."""
    df = flights
    df["DEP_HOUR"] = (df["CRS_DEP_TIME_MINUTES"] // 60).astype("float32")
    df["ARR_HOUR"] = (df["CRS_ARR_TIME_MINUTES"] // 60).astype("float32")
    df["IS_WEEKEND"] = df["DAY_OF_WEEK"].isin([6, 7]).astype("float32")
    df["DAY_OF_YEAR"] = df["FL_DATE"].dt.dayofyear.astype("float32")
    df["WEEK_OF_YEAR"] = df["FL_DATE"].dt.isocalendar().week.to_numpy(dtype="float32", na_value=np.nan)
    df["IS_REDEYE"] = (df["DEP_HOUR"] < 6).astype("float32")
    df["ARR_NEXT_DAY"] = (df["CRS_ARR_TIME_MINUTES"] < df["CRS_DEP_TIME_MINUTES"]).astype("float32")
    elapsed, dist = df["CRS_ELAPSED_TIME"], df["DISTANCE"]
    df["BLOCK_PER_MILE"] = (elapsed / dist).replace([np.inf, -np.inf], np.nan).astype("float32")
    df["SCHED_SPEED_MPH"] = (dist / (elapsed / 60.0)).replace([np.inf, -np.inf], np.nan).astype("float32")
    return df


def add_rotation_features(flights):
    """Reconstruct each aircraft's day from TAIL_NUM + FL_DATE + scheduled departure."""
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

    df["LEG_NUM_DAY"] = (g.cumcount() + 1).astype("int16")
    df["LEGS_TODAY"] = g["CRS_DEP_TIME_MINUTES"].transform("size").astype("int16")
    df["SCHED_TURNAROUND_MIN"] = (df["CRS_DEP_TIME_MINUTES"] - prev_arr).astype("float32")
    df["CUM_ELAPSED_TIME"] = (g["CRS_ELAPSED_TIME"].cumsum() - df["CRS_ELAPSED_TIME"]).astype("float32")
    df["CUM_DISTANCE"] = (g["DISTANCE"].cumsum() - df["DISTANCE"]).astype("float32")
    df["PREV_LEG_ELAPSED_TIME"] = prev_elapsed.astype("float32")
    df["PREV_LEG_ORIGIN"] = prev_origin.astype("category")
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

    before = len(flights)
    flights = add_time_features(flights)
    flights = add_rotation_features(flights)
    report(f"Built time + aircraft rotation features on {len(flights):,} rows")

    flights[LABEL] = pd.cut(
        flights[TARGET],
        bins=[-float("inf"), 15, 60, float("inf")],
        labels=CLASSES,
        right=False,
    )
    flights[LABEL] = flights[LABEL].cat.reorder_categories(CLASSES, ordered=True)

    # Rotation features are legitimately NaN on the first leg of a day, so only the
    # base outputs must be complete; LightGBM handles the rotation NaNs.
    required_outputs = [c for c in OUTPUT_COLUMNS if c not in ROTATION_FEATURES]
    missing_features = flights[required_outputs].isna().any(axis=1)
    report(f"Removed rows with missing output values: {missing_features.sum():,}")
    flights = flights.loc[~missing_features]

    return flights[OUTPUT_COLUMNS].copy()


def process_data(csv_path=CSV_PATH, parquet_path=None, output_path=TRAIN_PATH):
    parquet_path = parquet_path or PARQUET_PATH

    # Rebuild the raw parquet if it predates a KEEP change (e.g. TAIL_NUM was added).
    if not Path(parquet_path).exists() or not set(KEEP).issubset(get_parquet_columns(parquet_path)):
        convert_csv_to_parquet(csv_path, parquet_path)

    processed = build_training_data(load_flights(parquet_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(processed, preserve_index=False),
        output_path,
        compression="snappy",
    )
    return output_path


def main():
    output = process_data()
    print(f"Processed data written to {output}")


if __name__ == "__main__":
    main()
