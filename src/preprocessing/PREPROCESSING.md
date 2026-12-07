# Preprocessing

Raw CSV → Parquet → filter 2022-2023, drop duplicates, invalid delays/times.

**27 model features:**

- 10 base: MONTH, DAY_OF_MONTH, DAY_OF_WEEK, OP_UNIQUE_CARRIER, ORIGIN, DEST, CRS_DEP_TIME_MINUTES, CRS_ARR_TIME_MINUTES, CRS_ELAPSED_TIME, DISTANCE
- 14 cyclic time: HOUR_SIN/COS, DOW_SIN/COS, MONTH_SIN/COS, DOY_SIN/COS, IS_WEEKEND, EVENING_BANK, JULY4_WINDOW, THANKSGIVING_WINDOW, CHRISTMAS_WINDOW
- 3 lookup: ORIGIN_DEP_HOUR_VOL, DEST_ARR_HOUR_VOL, SCHED_PADDING_MIN

Target: ARR_DELAY_SEVERITY (on_time <15, moderate_delay 15-60, severe_delay ≥60 min).
Output: data/train_flights.parquet with features + YEAR + label.