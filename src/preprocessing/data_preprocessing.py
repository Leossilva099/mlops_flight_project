from pathlib import Path
import sys
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from eda.data_utils import TARGET, convert_csv_to_parquet, load_flights


LABEL = "ARR_DELAY_SEVERITY"
CLASSES = ["on_time", "moderate_delay", "severe_delay"]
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
]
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

    flights[LABEL] = pd.cut(
        flights[TARGET],
        bins=[-float("inf"), 15, 60, float("inf")],
        labels=CLASSES,
        right=False,
    )
    flights[LABEL] = flights[LABEL].cat.reorder_categories(CLASSES, ordered=True)

    missing_features = flights[OUTPUT_COLUMNS].isna().any(axis=1)
    report(f"Removed rows with missing output values: {missing_features.sum():,}")
    flights = flights.loc[~missing_features]

    return flights[OUTPUT_COLUMNS].copy()


def process_data(csv_path=CSV_PATH, parquet_path=None, output_path=TRAIN_PATH):
    parquet_path = parquet_path or PARQUET_PATH

    if not parquet_path.exists():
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
