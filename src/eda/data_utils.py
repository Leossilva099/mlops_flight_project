import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

KEEP = [
    "FL_DATE",
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "OP_UNIQUE_CARRIER",
    "TAIL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "DEP_TIME_BLK",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
    "ARR_DELAY",
]

CATEGORICAL = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "DEP_TIME_BLK"]
TARGET = "ARR_DELAY"


def _prepare_flights(df, categorical=True):
    if "FL_DATE" in df:
        df["FL_DATE"] = pd.to_datetime(df["FL_DATE"], errors="coerce")

    for column in ("MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK"):
        if column in df:
            df[column] = df[column].astype("int8")
    for column in ("CRS_DEP_TIME", "CRS_ARR_TIME"):
        if column in df:
            df[column] = df[column].astype("int16")
    for column in ("CRS_ELAPSED_TIME", "DISTANCE", "ARR_DELAY"):
        if column in df:
            df[column] = df[column].astype("float32")
    if categorical:
        for column in CATEGORICAL:
            if column in df and not pd.api.types.is_categorical_dtype(df[column]):
                df[column] = df[column].astype("category")

    return df


def convert_csv_to_parquet(csv_path, parquet_path, chunksize=100_000):
    csv_path = str(csv_path)
    parquet_path = str(parquet_path)

    required_columns = set(KEEP)
    available_columns = set(pd.read_csv(csv_path, nrows=0).columns)
    missing_columns = required_columns.difference(available_columns)
    if missing_columns:
        raise ValueError(f"Columns not found in CSV file: {sorted(missing_columns)}")

    Path(parquet_path).parent.mkdir(parents=True, exist_ok=True)
    first_chunk = True
    writer = None

    try:
        for chunk in pd.read_csv(csv_path, usecols=KEEP, chunksize=chunksize):
            missing_columns = required_columns.difference(chunk.columns)
            if missing_columns:
                raise ValueError(f"Columns not found in CSV file: {sorted(missing_columns)}")

            chunk = _prepare_flights(chunk, categorical=False)

            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if first_chunk:
                writer = pq.ParquetWriter(parquet_path, table.schema, compression="snappy")
                first_chunk = False
            writer.write_table(table)
    except Exception:
        if writer is not None:
            Path(parquet_path).unlink(missing_ok=True)
        raise
    finally:
        if writer is not None:
            writer.close()

    if first_chunk:
        raise ValueError("CSV file is empty")

    return parquet_path


def get_parquet_columns(path):
    path = str(path)
    return list(pq.ParquetFile(path).schema.names)


def load_flights(path):
    path = str(path)
    selected_columns = list(KEEP)

    schema_columns = set(get_parquet_columns(path))
    missing_columns = [column for column in selected_columns if column not in schema_columns]
    if missing_columns:
        raise ValueError(f"Columns not found in parquet file: {missing_columns}")

    cat_cols = [column for column in CATEGORICAL if column in selected_columns]
    table = pq.read_table(path, columns=selected_columns, read_dictionary=cat_cols)
    df = table.to_pandas(self_destruct=True)
    del table

    return _prepare_flights(df)
