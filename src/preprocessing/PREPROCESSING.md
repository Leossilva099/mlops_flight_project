# Preprocessing decisions

The preprocessing step prepares the flight data for predicting arrival-delay
severity.

## What happens

1. The raw CSV is converted to Parquet if the Parquet file does not exist.
2. Only the useful flight columns are loaded.
3. Exact duplicate rows are removed.
4. Rows without a valid `ARR_DELAY` are removed.
5. Only flights from 2022 and 2023 are kept.
6. Rows with `CRS_ELAPSED_TIME <= 0` are removed.
7. Scheduled times are converted from `HHMM` to minutes after midnight.
8. The delay-severity label is created:
   - below 15 minutes: `on_time`
   - 15 to below 60 minutes: `moderate_delay`
   - 60 minutes or more: `severe_delay`

## Feature decisions

- `FL_DATE` is not included in the processed output. It is an identifier-like
  field and should not be used by the model.
- `DEP_TIME_BLK` is removed because it duplicates the information in the more
  precise scheduled departure time.
- `MONTH` and `DAY_OF_WEEK` are kept because the EDA found seasonal and weekly
  differences in delays.
- `DAY_OF_MONTH` is kept as a possible holiday or calendar effect.
- `CRS_ELAPSED_TIME` and `DISTANCE` are both kept because they describe related
  but different aspects of a flight.
- Carrier, origin, and destination values are kept unchanged as categorical
  features.

`YEAR` (from `FL_DATE`) is written to the output only so training can split
2022 (train) / 2023 (test); it is not a model feature.

`ARR_DELAY` is used only to create the target and is not included as a model
feature.

## Output

The processed file is:

```text
data/train_flights.parquet
```

It contains the selected model features, `YEAR` and `ARR_DELAY_SEVERITY`.
