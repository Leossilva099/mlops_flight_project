# Preprocessing

Raw CSV → Parquet → filter 2022-2023, drop duplicates, invalid delays/times.

Feature engineering lives here and is shared with serving: `rotation.py` (aircraft itinerary),
`recency.py` (realized delays of earlier days). `build_training_data()` calls them in that order;
`flight_model.to_model_frame()` calls the same functions from the same files. Only features the
model uses are computed.

**43 features written to the parquet** (the model adds 4 target-encoded columns at train time):

- 10 base: MONTH, DAY_OF_MONTH, DAY_OF_WEEK, OP_UNIQUE_CARRIER, ORIGIN, DEST, CRS_DEP_TIME_MINUTES, CRS_ARR_TIME_MINUTES, CRS_ELAPSED_TIME, DISTANCE
- 10 time: HOUR_SIN/COS, DOW_SIN/COS, MONTH_SIN/COS, DOY_SIN/COS, THANKSGIVING_WINDOW, CHRISTMAS_WINDOW
- 2 lookup: DEST_ARR_HOUR_VOL, SCHED_PADDING_MIN
- 9 rotation: LEG_NUM_DAY, LEGS_TODAY, SCHED_TURNAROUND_MIN, CUM_ELAPSED_TIME, CUM_DISTANCE, PREV_LEG_ELAPSED_TIME, PREV_LEG_ORIGIN, PREV_LEG_DISTANCE, REPOSITIONED
- 12 recency: H_TAIL_ARR_MEAN_3D, H_TAIL_DELAY_RATE_7D, H_TAIL_LAST_LEG_ARR_DELAY, H_TAIL_TURN_MEAN_7D, H_TURN_VS_TAIL_MEAN, H_ORIGIN_HOUR_ARR_MEAN_7D, H_DEST_HOUR_ARR_MEAN_7D, H_ORIGIN_DAY_ARR_MEAN_7D, H_ROUTE_HOUR_ARR_MEAN_7D, H_CARRIER_HOUR_ARR_MEAN_7D, H_CARRIER_ROUTE_ARR_MEAN_7D, H_ORIGIN_HOUR_SHARE_7D

Removed after gain analysis — no longer computed anywhere: ORIGIN_DEP_HOUR_VOL (and `vol_dep`
from lookups.json), IS_WEEKEND, EVENING_BANK, JULY4_WINDOW, DAYS_SINCE_PREV_LEG, H_TAIL_ARR_MAX_3D,
H_TAIL_FIRST_LEG_ARR_MEAN_7D, H_TAIL_ROUTE_ARR_MEAN_7D, H_ROUTE_ARR_MEAN_7D, H_ROUTE_FREQ_7D.

Target: ARR_DELAY_SEVERITY (on_time <15, moderate_delay 15-60, severe_delay ≥60 min).
Output: data/train_flights.parquet with 43 features + YEAR + label (45 columns, ~578 MB).
