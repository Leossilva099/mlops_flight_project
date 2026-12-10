"""Live model monitoring: performance, input drift, prediction mix, and three alarms.

Reads the prediction store written by the serving API (live rows only: sandbox and
manual test traffic are ignored) and compares it with a reference built once from the
training data, so the training data itself is not needed where the monitor runs.

    # once, from the training data
    python src/monitoring/monitor.py build-reference --parquet data/train_flights.parquet \
        --out src/monitoring/reference.json
    # whenever needed, against the production database or an exported copy
    python src/monitoring/monitor.py report --db data/live.db --reference src/monitoring/reference.json

Drift follows the course notebook: PSI with 10 bins cut at the reference deciles, new
values clipped to the reference range, 0.0001 added to every share (< 0.1 stable,
0.1-0.25 moderate, > 0.25 large), plus a two-sample KS test for numeric inputs.
"""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

LABELS = ("on_time", "moderate_delay", "severe_delay")
TARGET = "ARR_DELAY_SEVERITY"

# Reference column -> how the same input is read from a stored request record.
NUMERIC = ["CRS_DEP_TIME_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"]
CATEGORICAL = {"OP_UNIQUE_CARRIER": "carrier", "ORIGIN": "origin", "DEST": "dest"}

PSI_EPS = 1e-4
PSI_BINS = 10
TOP_CATEGORIES = 30  # categorical PSI: the 30 largest reference categories + "other"
KS_SAMPLE = 5000     # reference values kept per numeric input for the KS test

# The three alarms. Main metric: macro-F1, the metric the models are selected on.
# Always predicting on_time scores about 0.30 macro-F1 (perfect on one class, 0 on two).
# 1. Performance: macro-F1 below always-on_time's, or more than F1_DROP_LIMIT below its
#    median over the previous days, on CONSECUTIVE_DAYS fully labelled days in a row.
CONSECUTIVE_DAYS = 2
F1_DROP_LIMIT = 0.05
# 2. Input drift: any input's PSI above PSI_LIMIT on a finished day.
PSI_LIMIT = 0.25
# 3. Prediction mix: the share of flights predicted as delayed moves more than
#    MIX_JUMP_LIMIT away from its median over the previous days.
MIX_JUMP_LIMIT = 0.10

HISTORY_DAYS = 7            # "previous days" = up to the last 7 ...
MIN_HISTORY = 3             # ... and at least 3 of them
LABELLED_COMPLETE = 0.95    # a day counts as labelled once 95% of its flights have a label
RECENT_DAYS = 7             # airlines and airports (dashboard only): the last 7 labelled days ...
MIN_GROUP_FLIGHTS = 1000    # ... for groups with at least 1000 labelled flights


# --- Small building blocks ------------------------------------------------------------

def hhmm_to_minutes(values):
    """Scheduled times as sent (hhmm, e.g. 1435) -> minutes after midnight; same rule as training."""
    values = pd.to_numeric(values, errors="coerce")
    values = values.mask(values.eq(2400), 0)
    hours, minutes = values.floordiv(100), values.mod(100)
    valid = hours.between(0, 23) & minutes.between(0, 59)
    return (hours * 60 + minutes).where(valid)


def bin_shares(values, edges):
    """Share of values per reference bin; values outside the reference range go to the edge bins."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.zeros(len(edges) - 1)
    counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
    return counts / len(values)


def psi(reference_shares, new_shares, eps=PSI_EPS):
    """Population Stability Index between two share vectors over the same bins."""
    p_ref = np.asarray(reference_shares, dtype=float) + eps
    p_new = np.asarray(new_shares, dtype=float) + eps
    return float(np.sum((p_new - p_ref) * np.log(p_new / p_ref)))


def numeric_psi(reference, values):
    edges = np.asarray(reference["edges"])
    return psi(reference["shares"], bin_shares(values, edges))


def categorical_psi(reference_shares, values):
    """PSI over the largest reference categories plus one "other" bucket (which includes unseen values)."""
    values = pd.Series(values).dropna().astype(str)
    if len(values) == 0:
        return float("nan")
    top = sorted(reference_shares, key=reference_shares.get, reverse=True)[:TOP_CATEGORIES]
    ref = [reference_shares[c] for c in top]
    observed = values.value_counts(normalize=True)
    new = [float(observed.get(c, 0.0)) for c in top]
    return psi(ref + [max(0.0, 1 - sum(ref))], new + [max(0.0, 1 - sum(new))])


# --- Reference --------------------------------------------------------------------------

def build_reference(parquet_path, year=2022, seed=42):
    """Distributions of the training data, saved as a small JSON file for the monitor."""
    df = pd.read_parquet(parquet_path, columns=NUMERIC + list(CATEGORICAL) + ["YEAR", TARGET])
    df = df[df["YEAR"] == year]
    rng = np.random.default_rng(seed)
    reference = {"source": str(parquet_path), "year": year, "rows": int(len(df)), "numeric": {}, "categorical": {}}
    for col in NUMERIC:
        values = df[col].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, PSI_BINS + 1)))
        reference["numeric"][col] = {
            "edges": edges.round(4).tolist(),
            "shares": bin_shares(values, edges).round(6).tolist(),
            "sample": rng.choice(values, size=min(KS_SAMPLE, len(values)), replace=False).round(2).tolist(),
        }
    for col in CATEGORICAL:
        shares = df[col].astype(str).value_counts(normalize=True)
        reference["categorical"][col] = {k: round(float(v), 6) for k, v in shares.items()}
    classes = df[TARGET].astype(str).value_counts(normalize=True)
    reference["class_shares"] = {label: round(float(classes.get(label, 0.0)), 6) for label in LABELS}
    return reference


# --- Live data --------------------------------------------------------------------------

def load_live(db_path, since=None, days=None):
    """Live predictions from the store (read-only), with the numeric inputs parsed from each request.

    `since` keeps flight dates on or after a date; `days` keeps only the last N flight dates
    (the scheduled run uses it to stay light on the production machine).
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
        version = "model_version" if "model_version" in columns else "NULL AS model_version"
        if days:
            flight_dates = conn.execute(
                "SELECT DISTINCT fl_date FROM predictions WHERE mode = 'live' AND fl_date IS NOT NULL "
                "ORDER BY fl_date DESC LIMIT ?", (days,)
            ).fetchall()
            if flight_dates:
                start = flight_dates[-1][0]
                since = max(since or start, start)
        # Only the three numeric inputs are read out of each stored request, by SQLite itself:
        # parsing whole records in Python would need over 1 GB for a few hundred thousand flights.
        live = pd.read_sql_query(
            "SELECT fl_date, carrier, origin, dest, prediction, label, predicted_at, labeled_at, "
            f"{version}, json_extract(instance, '$.CRS_DEP_TIME') AS raw_dep_time, "
            "json_extract(instance, '$.CRS_ELAPSED_TIME') AS raw_elapsed_time, "
            "json_extract(instance, '$.DISTANCE') AS raw_distance "
            "FROM predictions WHERE mode = 'live' AND fl_date IS NOT NULL"
            + (" AND fl_date >= ?" if since else ""),
            conn, params=(since,) if since else None,
        )
    finally:
        conn.close()
    live["CRS_DEP_TIME_MINUTES"] = hhmm_to_minutes(live.pop("raw_dep_time"))
    live["CRS_ELAPSED_TIME"] = pd.to_numeric(live.pop("raw_elapsed_time"), errors="coerce")
    live["DISTANCE"] = pd.to_numeric(live.pop("raw_distance"), errors="coerce")
    return live.reset_index(drop=True)


# --- Reports ----------------------------------------------------------------------------

def macro_f1(predicted, true):
    """Mean of the per-class F1 over the three labels (a class never predicted nor true counts 0)."""
    predicted, true = np.asarray(predicted, dtype=object), np.asarray(true, dtype=object)
    if not len(true):
        return np.nan
    scores = []
    for label in LABELS:
        tp = np.sum((predicted == label) & (true == label))
        wrong = np.sum((predicted == label) != (true == label))  # false positives + false negatives
        scores.append(2 * tp / (2 * tp + wrong) if tp else 0.0)
    return float(np.mean(scores))


def daily_report(live, reference):
    """One row per flight date: macro-F1 (and always-on_time's), accuracy, class mix, input drift."""
    rows = []
    for date, day in live.groupby("fl_date", sort=True):
        labelled = day[day["label"].notna()]
        correct = (labelled["prediction"] == labelled["label"]).mean() if len(labelled) else np.nan
        row = {
            "fl_date": date,
            "flights": len(day),
            "labelled_share": round(len(labelled) / len(day), 3),
            "macro_f1": macro_f1(labelled["prediction"], labelled["label"]),
            "macro_f1_always_on_time": macro_f1(["on_time"] * len(labelled), labelled["label"]),
            "accuracy": correct,  # kept next to macro-F1: it is the leaderboard's metric
            "predicted_delay_share": (day["prediction"] != "on_time").mean(),
            "true_delay_share": (labelled["label"] != "on_time").mean() if len(labelled) else np.nan,
        }
        for col in NUMERIC:
            row[f"psi_{col}"] = numeric_psi(reference["numeric"][col], day[col])
        for ref_col, store_col in CATEGORICAL.items():
            row[f"psi_{store_col}"] = categorical_psi(reference["categorical"][ref_col], day[store_col])
        versions = sorted(set(day["model_version"].dropna().astype(str)))
        row["model_versions"] = ",".join(versions) if versions else "unknown"
        row["predictions_done_at"] = day["predicted_at"].max()
        row["labels_done_at"] = labelled["labeled_at"].max() if len(labelled) else None
        rows.append(row)
    daily = pd.DataFrame(rows).set_index("fl_date")
    # The newest date may still be in progress: the leaderboard sends a day's flights in
    # batches (early flights first) and labels only once it has moved past that day. A day
    # counts as complete once labels arrive or a newer date exists.
    daily["complete"] = (daily["labelled_share"] >= LABELLED_COMPLETE) | (daily.index != daily.index.max())
    return daily


def ks_report(live, reference):
    """Two-sample KS test of each numeric input, all live rows against the reference sample."""
    rows = []
    for col in NUMERIC:
        result = ks_2samp(live[col].dropna(), reference["numeric"][col]["sample"])
        rows.append({"input": col, "ks_statistic": result.statistic, "p_value": result.pvalue,
                     "psi": numeric_psi(reference["numeric"][col], live[col])})
    return pd.DataFrame(rows).set_index("input")


def per_group(labelled, column):
    """Labelled flights, macro-F1 and accuracy for each value of `column`."""
    rows = {key: {"flights": len(part), "macro_f1": macro_f1(part["prediction"], part["label"]),
                  "accuracy": (part["prediction"] == part["label"]).mean()}
            for key, part in labelled.groupby(column)}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["flights", "macro_f1", "accuracy"])


def version_report(live):
    """Macro-F1 and accuracy of each model version on its labelled live flights."""
    labelled = live[live["label"].notna()]
    return per_group(labelled.assign(version=labelled["model_version"].fillna("unknown").astype(str)), "version")


def subgroup_report(live, column, recent_days=RECENT_DAYS, min_flights=MIN_GROUP_FLIGHTS):
    """Macro-F1 per airline or airport over the last labelled days, weakest first (dashboard only).

    `gap` = the group's macro-F1 minus the overall macro-F1 of the same days.
    """
    labelled = live[live["label"].notna()]
    if labelled.empty:
        return pd.DataFrame(columns=["flights", "macro_f1", "accuracy", "gap"])
    recent = labelled[labelled["fl_date"].isin(sorted(labelled["fl_date"].unique())[-recent_days:])]
    table = per_group(recent, column)
    table = table[table["flights"] >= min_flights]
    table["gap"] = table["macro_f1"] - macro_f1(recent["prediction"], recent["label"])
    return table.sort_values("gap")


def previous_median(values, i):
    """Median of the values before position i (up to HISTORY_DAYS of them), NaN if fewer than MIN_HISTORY."""
    history = values[max(0, i - HISTORY_DAYS):i]
    return float(np.median(history)) if len(history) >= MIN_HISTORY else np.nan


def alarms(daily):
    """The three alarms, with the date they concern and the moment they could have fired in real time.

    Each alarm fires once, on the first day of a run of bad days, and again only after a normal day.
    """
    found = []

    # 1. Performance, on fully labelled days only (a day without labels breaks the run).
    f1s, streak = [], 0
    for date, row in daily.iterrows():
        if row["labelled_share"] < LABELLED_COMPLETE:
            streak = 0
            continue
        normal = previous_median(f1s, len(f1s))
        f1s.append(row["macro_f1"])
        reasons = []
        if row["macro_f1"] < row["macro_f1_always_on_time"]:
            reasons.append(f"below always-on_time's {row['macro_f1_always_on_time']:.3f}")
        if row["macro_f1"] < normal - F1_DROP_LIMIT:
            reasons.append(f"below the median {normal:.3f} of previous days")
        streak = streak + 1 if reasons else 0
        if streak == CONSECUTIVE_DAYS:  # fires once, on the second bad day in a row
            found.append({"fl_date": date, "alarm": "performance",
                          "detail": f"macro-F1 {row['macro_f1']:.3f} {' and '.join(reasons)}, "
                                    f"{CONSECUTIVE_DAYS} days in a row (accuracy {row['accuracy']:.3f})",
                          "could_fire_at": row["labels_done_at"]})

    # 2 and 3 compare whole days: a day still in progress would look like drift.
    finished = daily[daily["complete"]]
    psi_cols = [c for c in daily.columns if c.startswith("psi_")]
    drifting = False
    for date, row in finished.iterrows():
        high = {c[4:]: round(row[c], 3) for c in psi_cols if row[c] > PSI_LIMIT}
        if high and not drifting:
            found.append({"fl_date": date, "alarm": "input drift", "detail": f"PSI > {PSI_LIMIT}: {high}",
                          "could_fire_at": row["predictions_done_at"]})
        drifting = bool(high)

    shares, deviating_before = finished["predicted_delay_share"].tolist(), False
    for i, (date, row) in enumerate(finished.iterrows()):
        normal = previous_median(shares, i)
        deviating = abs(shares[i] - normal) > MIX_JUMP_LIMIT  # False while there is no history (NaN)
        if deviating and not deviating_before:
            found.append({"fl_date": date, "alarm": "prediction mix",
                          "detail": f"predicted delay share {shares[i]:.3f} vs median {normal:.3f} of previous "
                                    f"days (model {row['model_versions']})",
                          "could_fire_at": row["predictions_done_at"]})
        deviating_before = deviating

    # `subject` identifies an alarm across runs (its flight date), so it is reported only once.
    table = pd.DataFrame(found, columns=["fl_date", "alarm", "detail", "could_fire_at"])
    table["subject"] = table["fl_date"]
    return table


# --- Prometheus metrics ------------------------------------------------------------------

class PrometheusMetrics:
    """Gauges in the Prometheus text format, grouped per metric as the format requires."""

    def __init__(self, prefix="flight_monitor_"):
        self.prefix, self.families = prefix, {}

    def add(self, name, value, help_text, **labels):
        if value is None or pd.isna(value):
            return
        name = self.prefix + name
        family = self.families.setdefault(name, (help_text, []))
        escaped = {k: str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
                   for k, v in labels.items()}
        label_text = "{" + ",".join(f'{k}="{v}"' for k, v in escaped.items()) + "}" if labels else ""
        family[1].append(f"{name}{label_text} {float(value)!r}")

    def text(self):
        lines = []
        for name, (help_text, samples) in self.families.items():
            lines += [f"# HELP {name} {help_text}", f"# TYPE {name} gauge", *samples]
        return "\n".join(lines) + "\n"


def prometheus_metrics(live, daily, versions, subgroups, found, now=None):
    """The monitoring results as Prometheus gauges, pushed to the Pushgateway after each run:
    per flight date, the latest day, per model version, the weakest groups, and the alarms."""
    m = PrometheusMetrics()
    m.add("run_timestamp_seconds", now if now is not None else pd.Timestamp.now(tz="UTC").timestamp(),
          "When the monitor last ran (Unix time)")
    m.add("live_flights", len(live), "Live flights in the monitored window")
    m.add("labelled_flights", int(live["label"].notna().sum()), "Live flights with a label in the window")

    for date, row in daily.iterrows():
        m.add("day_macro_f1", row["macro_f1"], "Macro-F1 per flight date", fl_date=date)
        m.add("day_macro_f1_always_on_time", row["macro_f1_always_on_time"],
              "Macro-F1 of always predicting on_time", fl_date=date)
        m.add("day_accuracy", row["accuracy"], "Accuracy per flight date", fl_date=date)
        m.add("day_true_delay_share", row["true_delay_share"], "Share of flights really delayed", fl_date=date)
        if row["complete"]:
            m.add("day_predicted_delay_share", row["predicted_delay_share"],
                  "Share of flights the model predicts as delayed", fl_date=date)

    labelled = daily[daily["labelled_share"] >= LABELLED_COMPLETE]
    if len(labelled):
        m.add("latest_macro_f1", labelled.iloc[-1]["macro_f1"], "Macro-F1 on the latest fully labelled flight date")
        m.add("latest_accuracy", labelled.iloc[-1]["accuracy"], "Accuracy on the latest fully labelled flight date")
    finished = daily[daily["complete"]]
    if len(finished):
        for col in [c for c in daily.columns if c.startswith("psi_")]:
            m.add("latest_psi", finished.iloc[-1][col], "PSI of an input on the latest finished flight date",
                  input=col[4:])

    for version, row in versions.iterrows():
        m.add("version_macro_f1", row["macro_f1"], "Macro-F1 per model version", version=version)
        m.add("version_accuracy", row["accuracy"], "Accuracy per model version", version=version)

    for column, table in subgroups.items():
        for group, row in table.head(10).iterrows():  # the 10 weakest groups per column
            m.add("subgroup_gap", row["gap"], "Macro-F1 minus the overall macro-F1, last labelled days",
                  column=column, group=group)

    m.add("alarms_active", len(found), "Alarms raised by the latest run")
    for _, row in found.iterrows():
        m.add("alarm", 1, "One series per alarm raised by the latest run",
              alarm=row["alarm"], subject=row["subject"])
    return m.text()


# --- Command line -----------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ref = sub.add_parser("build-reference", help="build the reference JSON from the training parquet")
    ref.add_argument("--parquet", required=True)
    ref.add_argument("--year", type=int, default=2022)
    ref.add_argument("--out", required=True)
    rep = sub.add_parser("report", help="monitor the live predictions in a prediction store")
    rep.add_argument("--db", required=True)
    rep.add_argument("--reference", required=True)
    rep.add_argument("--since", help="only flight dates on or after this (YYYY-MM-DD), e.g. to leave out "
                                     "days served by an earlier model")
    rep.add_argument("--days", type=int, help="only the last N flight dates")
    rep.add_argument("--out", help="folder for CSV/JSON outputs (printed only if omitted)")
    rep.add_argument("--alarms-json", help="write the alarms as JSON to this file (used by the scheduled run)")
    rep.add_argument("--metrics-out", help="write the results as Prometheus metrics to this file (for the Pushgateway)")
    args = parser.parse_args(argv)

    if args.command == "build-reference":
        reference = build_reference(args.parquet, args.year)
        Path(args.out).write_text(json.dumps(reference))
        print(f"reference from {reference['rows']:,} flights of {args.year} -> {args.out}")
        return

    reference = json.loads(Path(args.reference).read_text())
    live = load_live(args.db, args.since, args.days)
    if live.empty:
        print("no live predictions in the selected period")
        if args.alarms_json:
            Path(args.alarms_json).write_text("[]")
        if args.metrics_out:
            empty = PrometheusMetrics()
            empty.add("run_timestamp_seconds", pd.Timestamp.now(tz="UTC").timestamp(), "When the monitor last ran")
            empty.add("live_flights", 0, "Live flights in the monitored window")
            empty.add("labelled_flights", 0, "Live flights with a label in the window")
            empty.add("alarms_active", 0, "Alarms raised by the latest run")
            Path(args.metrics_out).write_text(empty.text())
        return
    daily = daily_report(live, reference)
    subgroups = {"carrier": subgroup_report(live, "carrier"), "origin": subgroup_report(live, "origin")}
    found = alarms(daily)
    versions, ks = version_report(live), ks_report(live, reference)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"{len(live):,} live flights, {live['label'].notna().sum():,} labelled, "
          f"flight dates {daily.index.min()} .. {daily.index.max()}\n")
    show = ["flights", "labelled_share", "macro_f1", "macro_f1_always_on_time", "accuracy",
            "predicted_delay_share", "true_delay_share", *[c for c in daily.columns if c.startswith("psi_")],
            "model_versions"]
    print("== Per flight date\n" + daily[show].round(3).to_string() + "\n")
    print("== Per model version\n" + versions.round(3).to_string() + "\n")
    print("== Inputs, all live data vs reference (KS and PSI)\n" + ks.round(4).to_string() + "\n")
    for column, table in subgroups.items():
        print(f"== Weakest {column}s, last {RECENT_DAYS} labelled days (gap = macro-F1 - overall macro-F1)\n"
              + table.head(8).round(3).to_string() + "\n")
    print("== Alarms\n" + (found.drop(columns="subject").to_string(index=False) if len(found) else "none"))
    if args.alarms_json:
        Path(args.alarms_json).write_text(found.to_json(orient="records"))
    if args.metrics_out:
        Path(args.metrics_out).write_text(prometheus_metrics(live, daily, versions, subgroups, found))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        daily.to_csv(out / "daily.csv")
        found.to_csv(out / "alarms.csv", index=False)
        versions.to_csv(out / "versions.csv")
        ks.to_csv(out / "inputs.csv")
        for column, table in subgroups.items():
            table.to_csv(out / f"subgroups_{column}.csv")
        print(f"\noutputs written to {out}/")


if __name__ == "__main__":
    main()
