import pandas as pd
import pyarrow.parquet as pq

KEEP = [
    "FL_DATE",
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "OP_UNIQUE_CARRIER",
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
    for column in CATEGORICAL:
        if column in df and not pd.api.types.is_categorical_dtype(df[column]):
            df[column] = df[column].astype("category")

    return df

