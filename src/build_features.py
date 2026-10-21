"""
Build data/features.csv from data/combined.csv.

Steps:
  1. Read only the columns we need (usable + label source + row filters).
  2. Drop cancelled / diverted flights and rows without a valid arrival delay.
  3. Keep the usable columns + ARR_DELAY (label source, NOT a feature).
  4. Rename to the BTS UPPER_SNAKE_CASE names the evaluation API will send.
"""

import pandas as pd

INPUT_PATH = "data/combined.csv"
OUTPUT_PATH = "data/features.csv"
CHUNK_SIZE = 1_000_000  # process in chunks so ~13M rows fit in memory

# ---------------------------------------------------------------------------
# 1. Column classification
# ---------------------------------------------------------------------------

# Known before scheduled departure -> allowed as model inputs
USABLE = [
    # Date
    "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate",
    # Airline / flight / aircraft
    "Reporting_Airline", "DOT_ID_Reporting_Airline", "IATA_CODE_Reporting_Airline",
    "Tail_Number", "Flight_Number_Reporting_Airline",
    # Origin
    "OriginAirportID", "OriginAirportSeqID", "OriginCityMarketID", "Origin",
    "OriginCityName", "OriginState", "OriginStateFips", "OriginStateName", "OriginWac",
    # Destination
    "DestAirportID", "DestAirportSeqID", "DestCityMarketID", "Dest",
    "DestCityName", "DestState", "DestStateFips", "DestStateName", "DestWac",
    # Schedule
    "CRSDepTime", "DepTimeBlk", "CRSArrTime", "ArrTimeBlk", "CRSElapsedTime",
    # Distance
    "Distance", "DistanceGroup",
]

# Source of the target; kept in the output but must never be used as a feature
LABEL_SOURCE = ["ArrDelay"]

# Used only to filter rows, then discarded
FILTER_ONLY = ["Cancelled", "Diverted", "CancellationCode"]

# Only known after departure -> data leakage, never used
LEAKAGE = [
    # Departure outcome
    "DepTime", "DepDelay", "DepDelayMinutes", "DepDel15", "DepartureDelayGroups",
    # Taxi / wheels
    "TaxiOut", "WheelsOff", "WheelsOn", "TaxiIn",
    # Arrival outcome (derived from the target)
    "ArrTime", "ArrDelayMinutes", "ArrDel15", "ArrivalDelayGroups",
    # Actual durations
    "ActualElapsedTime", "AirTime",
    # Delay causes
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
    # Gate return / ground time
    "FirstDepTime", "TotalAddGTime", "LongestAddGTime",
    # Diversion summary
    "DivAirportLandings", "DivReachedDest", "DivActualElapsedTime",
    "DivArrDelay", "DivDistance",
] + [  # Diversion details Div1..Div5
    f"Div{i}{suffix}"
    for i in range(1, 6)
    for suffix in ["Airport", "AirportID", "AirportSeqID", "WheelsOn",
                   "TotalGTime", "LongestGTime", "WheelsOff", "TailNum"]
]

# No information
USELESS = ["Flights"]  # always 1

# ---------------------------------------------------------------------------
# 2. Rename map: prezipped BTS names -> field-selection BTS names (API names)
# ---------------------------------------------------------------------------
RENAME_MAP = {
    "Year": "YEAR",
    "Quarter": "QUARTER",
    "Month": "MONTH",
    "DayofMonth": "DAY_OF_MONTH",
    "DayOfWeek": "DAY_OF_WEEK",
    "FlightDate": "FL_DATE",
    "Reporting_Airline": "OP_UNIQUE_CARRIER",
    "DOT_ID_Reporting_Airline": "OP_CARRIER_AIRLINE_ID",
    "IATA_CODE_Reporting_Airline": "OP_CARRIER",
    "Tail_Number": "TAIL_NUM",
    "Flight_Number_Reporting_Airline": "OP_CARRIER_FL_NUM",
    "OriginAirportID": "ORIGIN_AIRPORT_ID",
    "OriginAirportSeqID": "ORIGIN_AIRPORT_SEQ_ID",
    "OriginCityMarketID": "ORIGIN_CITY_MARKET_ID",
    "Origin": "ORIGIN",
    "OriginCityName": "ORIGIN_CITY_NAME",
    "OriginState": "ORIGIN_STATE_ABR",
    "OriginStateFips": "ORIGIN_STATE_FIPS",
    "OriginStateName": "ORIGIN_STATE_NM",
    "OriginWac": "ORIGIN_WAC",
    "DestAirportID": "DEST_AIRPORT_ID",
    "DestAirportSeqID": "DEST_AIRPORT_SEQ_ID",
    "DestCityMarketID": "DEST_CITY_MARKET_ID",
    "Dest": "DEST",
    "DestCityName": "DEST_CITY_NAME",
    "DestState": "DEST_STATE_ABR",
    "DestStateFips": "DEST_STATE_FIPS",
    "DestStateName": "DEST_STATE_NM",
    "DestWac": "DEST_WAC",
    "CRSDepTime": "CRS_DEP_TIME",
    "DepTimeBlk": "DEP_TIME_BLK",
    "CRSArrTime": "CRS_ARR_TIME",
    "ArrTimeBlk": "ARR_TIME_BLK",
    "CRSElapsedTime": "CRS_ELAPSED_TIME",
    "Distance": "DISTANCE",
    "DistanceGroup": "DISTANCE_GROUP",
    "ArrDelay": "ARR_DELAY",
}

# Identifiers/codes read as strings so they are never treated as numbers
STRING_COLS = [
    "FlightDate", "Reporting_Airline", "IATA_CODE_Reporting_Airline", "Tail_Number",
    "Origin", "OriginCityName", "OriginState", "OriginStateName",
    "Dest", "DestCityName", "DestState", "DestStateName",
    "DepTimeBlk", "ArrTimeBlk", "CancellationCode",
]


def check_columns(columns):
    """Fail loudly if the file contains a column we have not classified."""
    known = set(USABLE + LABEL_SOURCE + FILTER_ONLY + LEAKAGE + USELESS)
    # Prezipped BTS CSVs end with a trailing comma -> an empty "Unnamed: N" column
    unknown = [c for c in columns if c not in known and not c.startswith("Unnamed")]
    if unknown:
        raise ValueError(f"Unclassified columns: {unknown}")
    missing = [c for c in USABLE + LABEL_SOURCE + FILTER_ONLY if c not in columns]
    if missing:
        raise ValueError(f"Expected columns not found: {missing}")


def main():
    header = pd.read_csv(INPUT_PATH, nrows=0).columns.tolist()
    check_columns(header)

    read_cols = USABLE + LABEL_SOURCE + FILTER_ONLY
    dtypes = {c: "string" for c in STRING_COLS}

    rows_in, rows_out = 0, 0
    first_chunk = True
    for chunk in pd.read_csv(INPUT_PATH, usecols=read_cols, dtype=dtypes,
                             chunksize=CHUNK_SIZE):
        rows_in += len(chunk)

        # Official rule: not cancelled, not diverted, valid arrival delay
        mask = (
            (chunk["Cancelled"] == 0)
            & (chunk["Diverted"] == 0)
            & chunk["ArrDelay"].notna()
        )
        chunk = chunk.loc[mask, USABLE + LABEL_SOURCE].rename(columns=RENAME_MAP)

        chunk.to_csv(OUTPUT_PATH, mode="w" if first_chunk else "a",
                     header=first_chunk, index=False)
        first_chunk = False
        rows_out += len(chunk)

    print(f"Rows read:    {rows_in:,}")
    print(f"Rows kept:    {rows_out:,} ({rows_out / rows_in:.1%})")
    print(f"Columns kept: {len(USABLE) + len(LABEL_SOURCE)} -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
