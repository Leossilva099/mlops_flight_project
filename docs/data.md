# Data, preprocessing and features

## Purpose

This document covers:
- which flights are used and how they are cleaned
- which features are built, and from what
- how the same feature code is reused at inference time without leaking information

## Inputs and outputs

| | File | Notes |
|---|---|---|
| Input | `data/data.csv` | BTS On-Time Performance, 2022–2023. Cancelled and diverted flights and rows without arrival delay are already removed. DVC-tracked (see [Origin](DATA_VERSIONING.md#origin-of-datacsv)). |
| Intermediate | `data/data.parquet` | The `KEEP` columns (`src/eda/data_utils.py`), with compact dtypes |
| Output | `data/train_flights.parquet` | 43 features + `YEAR` + label (45 columns, about 578 MB) |
| Output | `data/lookups.json` | Arrival-volume and scheduled-duration tables built from 2022 only |
| Output | `src/monitoring/reference.json` | 2022 input distributions for drift detection (DVC stage `reference`) |

The full column list is in [columns_description.md](columns_description.md). The pipeline is the
DVC stage `preprocess` in `dvc.yaml`, which runs `src/preprocessing/data_preprocessing.py`.

## Target

`ARR_DELAY_SEVERITY` is derived from `ARR_DELAY` (minutes) with left-closed bins
(`pd.cut(..., right=False)`):

| Class | Rule | Share (EDA, 2022–2023) |
|---|---|---|
| `on_time` | < 15 | 79.2 % |
| `moderate_delay` | 15 to < 60 | 13.9 % |
| `severe_delay` | ≥ 60 | 6.9 % |

The classes are strongly imbalanced. This drives the choice of metric (macro-F1) and the class
weighting described in [training.md](training.md).

## EDA summary

Full notes are in [src/eda/EDA_FINDINGS.md](../src/eda/EDA_FINDINGS.md); the notebook is `src/eda/eda.ipynb`.

- 13,275,415 flights, January 2022 to December 2023. No missing values and 4 exact duplicates.
- Seasonality: June and July are the worst months (about 25 % delayed), October and November the
  best (about 15 %). Fridays are delayed more often (22.6 %).
- Time of day: 07:00 departures are delayed about 12 % of the time, 19:00–21:00 departures about
  28 %. Delays build up through the day.
- Airlines range from 14.7 % delayed (9E) to 31.1 % (B6). Origin airports also differ strongly.
- `CRS_ELAPSED_TIME` contains impossible negative values.

These findings justify most feature groups below:
- cyclic time features, for the seasonal and time-of-day patterns
- carrier and airport categoricals, for the airline and airport differences
- rotation and recency features, for delays building up through the day

## Preprocessing steps

The steps are implemented in `build_training_data()`. `process_data()` runs it in 30-day chunks so that memory stays bounded.

1. CSV → Parquet: keep only the `KEEP` columns, with categorical and small integer dtypes.
2. Build `lookups.json` from **2022 only**.
3. Drop exact duplicates.
4. Keep only `FL_DATE` in 2022–2023.
5. Drop rows with `CRS_ELAPSED_TIME <= 0` (the anomaly found in the EDA).
6. Convert `CRS_DEP_TIME` / `CRS_ARR_TIME` (hhmm) to minutes after midnight, and drop invalid times.
7. Add the time, lookup, rotation and recency features. Each chunk is read with a lead-in of
   `max(LOOKBACK_DAYS, RECENCY_WINDOW_DAYS)` days, so the features at the start of a chunk can see
   the days before it.
8. Derive the label, then drop rows without a target or with a required feature missing.

## Features (43 in the parquet, 47 in the model)

| Group | Features | Built by |
|---|---|---|
| Base (10) | MONTH, DAY_OF_MONTH, DAY_OF_WEEK, OP_UNIQUE_CARRIER, ORIGIN, DEST, CRS_DEP_TIME_MINUTES, CRS_ARR_TIME_MINUTES, CRS_ELAPSED_TIME, DISTANCE | `data_preprocessing.py` |
| Time (10) | sine and cosine of the hour, day of week, month and day of year; THANKSGIVING_WINDOW, CHRISTMAS_WINDOW | `add_time_features` |
| Lookup (2) | DEST_ARR_HOUR_VOL (scheduled arrivals at the destination for that weekday and hour), SCHED_PADDING_MIN (scheduled duration minus the usual duration of the route) | `build_lookups` / `apply_lookup_features` |
| Rotation (9) | LEG_NUM_DAY, LEGS_TODAY, SCHED_TURNAROUND_MIN, CUM_ELAPSED_TIME, CUM_DISTANCE, PREV_LEG_ELAPSED_TIME, PREV_LEG_ORIGIN, PREV_LEG_DISTANCE, REPOSITIONED | `src/preprocessing/rotation.py` |
| Recency (12) | Realized arrival delays from **earlier days**, per aircraft, origin-hour, destination-hour, route and carrier (e.g. H_TAIL_ARR_MEAN_3D, H_ORIGIN_HOUR_ARR_MEAN_7D) | `src/preprocessing/recency.py` |
| Target encoding (4) | TE_ROUTE_MOD/SEV, TE_ORIGIN_HOUR_MOD/SEV, added at train time | `train_model.py` (see [training.md](training.md)) |

The features removed after the gain analysis are listed in
[src/preprocessing/PREPROCESSING.md](../src/preprocessing/PREPROCESSING.md).

## Leakage control (only information known before departure)

- **No post-departure columns.** Actual times, taxi times and delay causes were removed when
  `data.csv` was built. `KEEP` holds only schedule fields, plus the target `ARR_DELAY`.
- **Rotation features** use only the **scheduled** times of the same aircraft's (`TAIL_NUM`) other
  legs, looking back `ROTATION_LOOKBACK_DAYS` (default 3).
- **Recency features** use only flights from **strictly earlier days**: the window in `recency.py`
  is `hist["_day"] < day`. No realized delay from the same day is ever used.
- **Lookup tables** are built from 2022 only, so the 2023 test year does not shape them.
- **Target encoding** is out-of-fold; see [training.md](training.md#target-encoding-out-of-fold).

## Train/serve consistency

The feature code exists once, in `src/preprocessing/rotation.py` and `recency.py`, and is used in three places:
- **Preprocessing:** `build_training_data`.
- **The model wrapper:** `flight_model.to_model_frame`. The two files are shipped inside the model with
  `mlflow.pyfunc.log_model(code_paths=...)`.
- **The API:** the serving image copies both files. At inference time the history comes from the
  prediction store instead of the CSV; see [serving.md](serving.md#live-context-features).

`test_train.py::test_hhmm_matches_preprocessing` checks that training and preprocessing convert
times the same way.

## Configuration

| Env var | Default | Effect |
|---|---|---|
| `PREPROCESS_CHUNK_DAYS` | 30 | Days processed per chunk (trades memory for speed) |
| `ROTATION_LOOKBACK_DAYS` | 3 | How far back an aircraft's previous leg may be |
| `RECENCY_WINDOW_DAYS` | 7 | Window of the `_7D` recency features |

## Run / verify

```bash
uv run --group data dvc pull
```

```bash
uv run --group data dvc repro
```

`dvc repro` reruns a stage only when its inputs changed. Workflow 2 fails if `dvc status` is not
clean, which happens when code changed without running `dvc repro`. Versioning details are in
[DATA_VERSIONING.md](DATA_VERSIONING.md).

## Limitations

- **Recency features in production depend on labels arriving.** At inference time they are
  computed from the realized delays sent through `POST /labels`. While labels are delayed, these
  features are NaN for the most recent days; LightGBM treats them as missing values.
- **`data.csv` is not built by this pipeline.** It was pre-filtered by the script on the `bosscat`
  branch (see [DATA_VERSIONING.md](DATA_VERSIONING.md#origin-of-datacsv)). The raw 6.1 GB
  download is not in DVC.
