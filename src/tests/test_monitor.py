"""Unit tests for the live monitor, on small synthetic prediction stores."""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from monitoring import monitor
from serving.store import PredictionStore


def flight(date, carrier="AA", origin="JFK", dest="LAX", dep=1430, elapsed=180.0, distance=1000.0):
    return {"FL_DATE": date, "OP_UNIQUE_CARRIER": carrier, "ORIGIN": origin, "DEST": dest,
            "CRS_DEP_TIME": dep, "CRS_ELAPSED_TIME": elapsed, "DISTANCE": distance}


def reference(dep_minutes=None):
    rng = np.random.default_rng(0)
    values = {
        "CRS_DEP_TIME_MINUTES": dep_minutes if dep_minutes is not None else rng.uniform(360, 1320, 5000),
        "CRS_ELAPSED_TIME": rng.uniform(60, 300, 5000),
        "DISTANCE": rng.uniform(200, 2500, 5000),
    }
    ref = {"numeric": {}, "categorical": {
        "OP_UNIQUE_CARRIER": {"AA": 0.5, "DL": 0.5},
        "ORIGIN": {"JFK": 0.5, "LAX": 0.5},
        "DEST": {"JFK": 0.5, "LAX": 0.5},
    }}
    for col, v in values.items():
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
        ref["numeric"][col] = {"edges": edges.tolist(), "shares": monitor.bin_shares(v, edges).tolist(),
                               "sample": v.tolist()}
    return ref


def store_day(store, date, predictions, labels, request_id, mode="live", version="7", **flight_kwargs):
    instances = [flight(date, **flight_kwargs) for _ in predictions]
    store.save_predictions(request_id, mode, instances, list(predictions), version)
    if labels is not None:
        store.save_labels({"request_id": request_id, "mode": mode, "labels": list(labels)})


# --- Building blocks ------------------------------------------------------------------

def test_hhmm_to_minutes():
    assert monitor.hhmm_to_minutes(pd.Series([856, 5, 2400, 1460, None])).tolist()[:3] == [536, 5, 0]
    assert monitor.hhmm_to_minutes(pd.Series([1460])).isna().all()  # 60 minutes is not a valid time


def test_psi_is_quiet_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(1)
    ref_values = rng.normal(100, 10, 20_000)
    edges = np.unique(np.quantile(ref_values, np.linspace(0, 1, 11)))
    ref = {"edges": edges, "shares": monitor.bin_shares(ref_values, edges)}
    assert monitor.numeric_psi(ref, rng.normal(100, 10, 5000)) < 0.02
    assert monitor.numeric_psi(ref, rng.normal(115, 10, 5000)) > 0.25


def test_bin_shares_clip_values_outside_the_reference_range():
    shares = monitor.bin_shares([-100, 5, 1000], np.array([0.0, 10.0, 20.0]))
    assert shares.tolist() == pytest.approx([2 / 3, 1 / 3])


def test_categorical_psi():
    ref = {"AA": 0.5, "DL": 0.5}
    assert monitor.categorical_psi(ref, ["AA", "DL"] * 50) < 0.01
    assert monitor.categorical_psi(ref, ["AA"] * 90 + ["ZZ"] * 10) > 0.25


# --- Reports on a prediction store ------------------------------------------------------

@pytest.fixture
def db(tmp_path):
    return tmp_path / "serving.db"


def test_daily_report_counts_live_rows_only(db):
    store = PredictionStore(str(db))
    store_day(store, "2024-02-01", ["on_time"] * 8 + ["severe_delay"] * 2,
              ["on_time"] * 7 + ["moderate_delay"] + ["severe_delay"] * 2, "r1")
    store_day(store, "2024-02-01", ["severe_delay"] * 50, ["on_time"] * 50, "s1", mode="sandbox")
    daily = monitor.daily_report(monitor.load_live(db), reference())
    row = daily.loc["2024-02-01"]
    assert row["flights"] == 10 and row["labelled_share"] == 1.0
    assert row["accuracy"] == pytest.approx(0.9)        # 7 on_time + 2 severe right, 1 moderate missed
    # on_time 14/15, moderate 0 (missed), severe 1: macro-F1 = (14/15 + 0 + 1) / 3
    assert row["macro_f1"] == pytest.approx((14 / 15 + 1) / 3)
    assert row["predicted_delay_share"] == pytest.approx(0.2)
    assert row["model_versions"] == "7"


def test_load_live_works_without_the_model_version_column(db):
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY, request_id TEXT, mode TEXT, position INTEGER,"
                 " predicted_at TEXT, fl_date TEXT, carrier TEXT, origin TEXT, dest TEXT, instance TEXT,"
                 " prediction TEXT, label TEXT, outcome TEXT, labeled_at TEXT)")
    conn.execute("INSERT INTO predictions VALUES (1, 'r', 'live', 0, '2026-12-01T00:00:00', '2024-02-01', 'AA',"
                 " 'JFK', 'LAX', '{\"CRS_DEP_TIME\": 856}', 'on_time', 'on_time', NULL, '2026-12-01T05:00:00')")
    conn.commit()
    conn.close()
    live = monitor.load_live(db)
    assert live["model_version"].isna().all()
    assert live.loc[0, "CRS_DEP_TIME_MINUTES"] == 536


def test_performance_alarm_needs_two_bad_days_in_a_row(db):
    store = PredictionStore(str(db))
    good, bad = (["on_time"] * 10, ["on_time"] * 10), (["severe_delay"] * 10, ["on_time"] * 10)
    for i, (preds, labels) in enumerate([good, bad, good, bad, bad, bad]):
        store_day(store, f"2024-02-0{i + 1}", preds, labels, f"r{i}")
    found = monitor.alarms(monitor.daily_report(monitor.load_live(db), reference()))
    errors = found[found["alarm"] == "performance"]
    assert errors["fl_date"].tolist() == ["2024-02-05"]  # second bad day in a row, fired once


def test_macro_f1():
    assert monitor.macro_f1(["on_time", "moderate_delay", "severe_delay"],
                            ["on_time", "moderate_delay", "severe_delay"]) == 1.0
    assert monitor.macro_f1(["on_time"] * 4, ["on_time"] * 4) == pytest.approx(1 / 3)
    # on_time: tp 1, fp 1, fn 0 -> 2/3; severe: tp 1, fp 0, fn 1 -> 2/3; moderate never seen -> 0
    assert monitor.macro_f1(["on_time", "on_time", "severe_delay"],
                            ["on_time", "severe_delay", "severe_delay"]) == pytest.approx(4 / 9)
    assert np.isnan(monitor.macro_f1([], []))


def test_performance_alarm_on_a_drop_below_the_recent_level(db):
    # Every day beats always-on_time, but the last two fall well below the earlier days.
    good = (["on_time"] * 6 + ["moderate_delay"] * 2 + ["severe_delay"] * 2,
            ["on_time"] * 6 + ["moderate_delay"] * 2 + ["severe_delay"] * 2)   # macro-F1 1.0
    worse = (["on_time"] * 6 + ["moderate_delay"] * 2 + ["on_time"] * 2,
             ["on_time"] * 6 + ["moderate_delay"] * 2 + ["severe_delay"] * 2)  # severe missed: 0.62
    store = PredictionStore(str(db))
    for i, (preds, labels) in enumerate([good, good, good, worse, worse]):
        store_day(store, f"2024-02-0{i + 1}", preds, labels, f"r{i}")
    daily = monitor.daily_report(monitor.load_live(db), reference())
    assert (daily["macro_f1"] > daily["macro_f1_always_on_time"]).all()
    errors = monitor.alarms(daily)
    errors = errors[errors["alarm"] == "performance"]
    assert errors["fl_date"].tolist() == ["2024-02-05"]
    assert "median" in errors.iloc[0]["detail"]


def test_unlabelled_days_do_not_trigger_the_performance_alarm(db):
    store = PredictionStore(str(db))
    store_day(store, "2024-02-01", ["severe_delay"] * 10, ["on_time"] * 10, "r1")
    store_day(store, "2024-02-02", ["severe_delay"] * 10, None, "r2")  # labels not arrived yet
    found = monitor.alarms(monitor.daily_report(monitor.load_live(db), reference()))
    assert "performance" not in found["alarm"].tolist()


def test_prediction_mix_alarm_on_a_sudden_jump(db):
    store = PredictionStore(str(db))
    for day in range(1, 6):
        store_day(store, f"2024-02-0{day}", ["on_time"] * 19 + ["severe_delay"], ["on_time"] * 20, f"r{day}")
    store_day(store, "2024-02-06", ["on_time"] * 12 + ["severe_delay"] * 8, ["on_time"] * 20, "r6")
    found = monitor.alarms(monitor.daily_report(monitor.load_live(db), reference()))
    assert found[found["alarm"] == "prediction mix"]["fl_date"].tolist() == ["2024-02-06"]


def test_day_in_progress_does_not_raise_drift_alarms(db):
    store = PredictionStore(str(db))
    store_day(store, "2024-02-01", ["on_time"] * 50, ["on_time"] * 50, "r1")
    # Newest day, no labels yet, only early-morning flights so far: looks like drift, isn't.
    store_day(store, "2024-02-02", ["on_time"] * 50, None, "r2", dep=600)
    def drift_dates():
        found = monitor.alarms(monitor.daily_report(monitor.load_live(db), reference()))
        return found[found["alarm"] == "input drift"]["fl_date"].tolist()

    assert "2024-02-02" not in drift_dates()
    # Once a newer date exists, 2 Feb counts as complete and is judged; 3 Feb is now in progress.
    store_day(store, "2024-02-03", ["on_time"] * 50, None, "r3")
    complete = monitor.daily_report(monitor.load_live(db), reference())["complete"]
    assert complete["2024-02-02"] and not complete["2024-02-03"]
    assert "2024-02-03" not in drift_dates()


def test_prediction_mix_alarm_fires_once_per_run(db):
    store = PredictionStore(str(db))
    for day in range(1, 6):
        store_day(store, f"2024-02-0{day}", ["on_time"] * 19 + ["severe_delay"], ["on_time"] * 20, f"r{day}")
    for day in range(6, 9):  # three high days in a row: one alarm, on the first of them
        store_day(store, f"2024-02-0{day}", ["on_time"] * 12 + ["severe_delay"] * 8, ["on_time"] * 20, f"r{day}")
    found = monitor.alarms(monitor.daily_report(monitor.load_live(db), reference()))
    assert found[found["alarm"] == "prediction mix"]["fl_date"].tolist() == ["2024-02-06"]


def test_a_new_model_that_changes_the_mix_raises_a_prediction_mix_alarm_once(db):
    store = PredictionStore(str(db))
    for day in range(1, 6):
        store_day(store, f"2024-02-0{day}", ["on_time"] * 19 + ["severe_delay"], ["on_time"] * 20, f"a{day}",
                  version="6")
    for day in range(6, 10):  # version 7 predicts many more delays, consistently
        store_day(store, f"2024-02-0{day}", ["on_time"] * 12 + ["severe_delay"] * 8, ["on_time"] * 20, f"b{day}",
                  version="7")
    found = monitor.alarms(monitor.daily_report(monitor.load_live(db), reference()))
    mix = found[found["alarm"] == "prediction mix"]
    assert mix["fl_date"].tolist() == ["2024-02-06"] and "model 7" in mix.iloc[0]["detail"]


def test_only_three_alarm_types(db):
    store = PredictionStore(str(db))
    for day in range(1, 9):  # bad predictions, shifted inputs, changing mix: everything goes wrong
        preds = ["severe_delay"] * 10 if day % 2 else ["on_time"] * 10
        store_day(store, f"2024-02-0{day}", preds, ["on_time"] * 10, f"r{day}", dep=2330)
    found = monitor.alarms(monitor.daily_report(monitor.load_live(db), reference()))
    assert set(found["alarm"]) <= {"performance", "input drift", "prediction mix"}


def test_subgroup_report_ranks_the_weakest_groups(db):
    store = PredictionStore(str(db))
    right = (["on_time"] * 6 + ["severe_delay"] * 4, ["on_time"] * 6 + ["severe_delay"] * 4)
    wrong = (["severe_delay"] * 10, ["on_time"] * 6 + ["severe_delay"] * 4)
    for day in range(1, 4):
        store_day(store, f"2024-02-0{day}", *right, f"aa{day}", carrier="AA")
        store_day(store, f"2024-02-0{day}", *wrong, f"g4{day}", carrier="G4")
    table = monitor.subgroup_report(monitor.load_live(db), "carrier", recent_days=3, min_flights=5)
    assert table.index[0] == "G4" and table.loc["G4", "gap"] < 0 < table.loc["AA", "gap"]
    assert table.loc["AA", "macro_f1"] == pytest.approx(2 / 3)  # on_time and severe right, moderate never seen


def test_input_drift_alarm_when_departure_times_shift(db):
    store = PredictionStore(str(db))
    store_day(store, "2024-02-01", ["on_time"] * 200, ["on_time"] * 200, "r1", dep=2330)  # all late at night
    found = monitor.alarms(monitor.daily_report(monitor.load_live(db), reference()))
    drift = found[found["alarm"] == "input drift"]
    assert len(drift) == 1 and "CRS_DEP_TIME_MINUTES" in drift.iloc[0]["detail"]


def test_load_live_days_keeps_the_last_flight_dates(db):
    store = PredictionStore(str(db))
    for day in range(1, 10):
        store_day(store, f"2024-02-0{day}", ["on_time"] * 2, ["on_time"] * 2, f"r{day}")
    live = monitor.load_live(db, days=3)
    assert sorted(live["fl_date"].unique()) == ["2024-02-07", "2024-02-08", "2024-02-09"]


def test_report_writes_alarms_json_with_subjects(db, tmp_path):
    store = PredictionStore(str(db))
    for day in range(1, 4):
        store_day(store, f"2024-02-0{day}", ["severe_delay"] * 10, ["on_time"] * 10, f"r{day}")
    ref_path, out = tmp_path / "reference.json", tmp_path / "alarms.json"
    ref = reference()
    for col in ref["numeric"].values():
        col["edges"], col["shares"], col["sample"] = list(col["edges"]), list(col["shares"]), list(col["sample"])
    ref_path.write_text(json.dumps(ref))
    monitor.main(["report", "--db", str(db), "--reference", str(ref_path), "--alarms-json", str(out)])
    alarms = json.loads(out.read_text())
    error = [a for a in alarms if a["alarm"] == "performance"]
    assert error and error[0]["subject"] == "2024-02-02"


def test_report_on_an_empty_store_writes_no_alarms(db, tmp_path):
    PredictionStore(str(db))
    out = tmp_path / "alarms.json"
    ref_path = tmp_path / "reference.json"
    ref_path.write_text(json.dumps({"numeric": {}, "categorical": {}}))
    monitor.main(["report", "--db", str(db), "--reference", str(ref_path), "--alarms-json", str(out)])
    assert json.loads(out.read_text()) == []


def parse_prometheus(text):
    """Minimal check of the text format: one HELP/TYPE per family, samples grouped under it."""
    families, current, samples = [], None, {}
    for line in text.strip().splitlines():
        if line.startswith("# HELP "):
            current = line.split()[2]
            assert current not in families, f"{current} declared twice"
            families.append(current)
        elif line.startswith("# TYPE "):
            assert line.split()[2] == current and line.split()[3] == "gauge"
        else:
            name, value = line.rsplit(" ", 1)
            assert name.split("{")[0] == current, f"{name} outside its family"
            samples[name] = float(value)
    return samples


def test_prometheus_metrics_format_and_content(db, tmp_path):
    store = PredictionStore(str(db))
    for day in range(1, 4):
        store_day(store, f"2024-02-0{day}", ["severe_delay"] * 10, ["on_time"] * 10, f"r{day}", carrier="G4")
    live = monitor.load_live(db)
    daily = monitor.daily_report(live, reference())
    subgroups = {"carrier": monitor.subgroup_report(live, "carrier", recent_days=2, min_flights=5)}
    found = monitor.alarms(daily)
    samples = parse_prometheus(monitor.prometheus_metrics(live, daily, monitor.version_report(live),
                                                          subgroups, found, now=1_700_000_000))
    assert samples["flight_monitor_run_timestamp_seconds"] == 1_700_000_000
    assert samples['flight_monitor_day_macro_f1{fl_date="2024-02-02"}'] == 0.0
    assert samples['flight_monitor_day_macro_f1_always_on_time{fl_date="2024-02-02"}'] == pytest.approx(1 / 3)
    assert samples["flight_monitor_latest_macro_f1"] == 0.0
    assert samples['flight_monitor_version_macro_f1{version="7"}'] == 0.0
    assert samples['flight_monitor_day_accuracy{fl_date="2024-02-02"}'] == 0.0
    assert samples['flight_monitor_version_accuracy{version="7"}'] == 0.0
    assert samples['flight_monitor_subgroup_gap{column="carrier",group="G4"}'] == 0.0  # the only group
    assert samples['flight_monitor_alarm{alarm="performance",subject="2024-02-02"}'] == 1
    assert samples["flight_monitor_alarms_active"] == len(found)


def test_prometheus_label_values_are_escaped():
    metrics = monitor.PrometheusMetrics()
    metrics.add("x", 1, "help", detail='say "hi"\\now\nnext')
    assert 'detail="say \\"hi\\"\\\\now\\nnext"' in metrics.text()
    metrics.add("y", float("nan"), "skipped")
    assert "flight_monitor_y" not in metrics.text()


def test_report_writes_metrics_file(db, tmp_path):
    store = PredictionStore(str(db))
    store_day(store, "2024-02-01", ["on_time"] * 10, ["on_time"] * 10, "r1")
    ref_path, out = tmp_path / "reference.json", tmp_path / "metrics.prom"
    ref = reference()
    for col in ref["numeric"].values():
        col["edges"], col["shares"], col["sample"] = list(col["edges"]), list(col["shares"]), list(col["sample"])
    ref_path.write_text(json.dumps(ref))
    monitor.main(["report", "--db", str(db), "--reference", str(ref_path), "--metrics-out", str(out)])
    samples = parse_prometheus(out.read_text())
    assert samples['flight_monitor_day_accuracy{fl_date="2024-02-01"}'] == 1.0


def test_version_report_separates_models(db):
    store = PredictionStore(str(db))
    store_day(store, "2024-02-01", ["severe_delay"] * 10, ["on_time"] * 10, "old", version=None)
    store_day(store, "2024-02-02", ["on_time"] * 10, ["on_time"] * 10, "new", version="7")
    versions = monitor.version_report(monitor.load_live(db))
    assert versions.loc["unknown", "accuracy"] == 0.0 and versions.loc["7", "accuracy"] == 1.0
