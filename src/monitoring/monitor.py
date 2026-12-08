"""Live model monitoring: performance, subgroups, input drift and alarms.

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

# Alarm thresholds: starting values, to be tuned once more live data exists.
PSI_LIMIT = 0.25            # input alarm: any input's PSI above this on a day
BASELINE_GAP_LIMIT = 0.05   # error alarm: accuracy more than 5 points below always-on_time ...
CONSECUTIVE_DAYS = 2        # ... on this many fully labelled days in a row
LABELLED_COMPLETE = 0.95    # a day counts as labelled once 95% of its flights have a label
MIX_JUMP_LIMIT = 0.10       # prediction-mix alarm: predicted delay share moves this much ...
MIX_HISTORY_DAYS = 7        # ... away from its median over up to this many previous days
MIX_MIN_HISTORY = 3         #     of the same model version
UNSEEN_LIMIT = 0.05         # territory alarm: flights from/to airports never seen in training
MIN_GROUP_FLIGHTS = 500     # subgroups with fewer labelled flights are not judged
SUBGROUP_DROP_LIMIT = 0.10  # subgroup alarm: its accuracy gap worsens by more than this
WEAK_GAP_LIMIT = 0.15       # weak-subgroup alarm: accuracy this far below its always-on_time
MAX_WEAK_ALARMS = 10        # report at most the 10 weakest groups per column as alarms
RECENT_DAYS = 7             # subgroups: recent window compared with the days before it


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


def unseen_share(reference_shares, values):
    values = pd.Series(values).dropna().astype(str)
    return float((~values.isin(list(reference_shares))).mean()) if len(values) else float("nan")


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

def daily_report(live, reference):
    """One row per flight date: performance against always-on_time, class mix, input drift."""
    rows = []
    for date, day in live.groupby("fl_date", sort=True):
        labelled = day[day["label"].notna()]
        correct = (labelled["prediction"] == labelled["label"]).mean() if len(labelled) else np.nan
        baseline = (labelled["label"] == "on_time").mean() if len(labelled) else np.nan
        row = {
            "fl_date": date,
            "flights": len(day),
            "labelled_share": round(len(labelled) / len(day), 3),
            "accuracy": correct,
            "always_on_time": baseline,
            "gap": correct - baseline,
            "predicted_delay_share": (day["prediction"] != "on_time").mean(),
            "true_delay_share": (labelled["label"] != "on_time").mean() if len(labelled) else np.nan,
        }
        for col in NUMERIC:
            row[f"psi_{col}"] = numeric_psi(reference["numeric"][col], day[col])
        for ref_col, store_col in CATEGORICAL.items():
            row[f"psi_{store_col}"] = categorical_psi(reference["categorical"][ref_col], day[store_col])
        airports = set(reference["categorical"]["ORIGIN"]) | set(reference["categorical"]["DEST"])
        row["unseen_airport_share"] = float((~day["origin"].isin(airports) | ~day["dest"].isin(airports)).mean())
        versions = sorted(set(day["model_version"].dropna().astype(str)))
        row["model_versions"] = ",".join(versions) if versions else "unknown"
        row["main_version"] = day["model_version"].fillna("unknown").astype(str).mode().iloc[0]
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


def version_report(live):
    labelled = live[live["label"].notna()]
    versions = labelled["model_version"].fillna("unknown").astype(str)
    grouped = labelled.assign(version=versions, correct=labelled["prediction"] == labelled["label"],
                              on_time=labelled["label"] == "on_time").groupby("version")
    return pd.DataFrame({"flights": grouped.size(), "accuracy": grouped["correct"].mean(),
                         "always_on_time": grouped["on_time"].mean()})


def subgroup_report(live, column, recent_days=RECENT_DAYS, min_flights=MIN_GROUP_FLIGHTS):
    """Accuracy per group (airline, airport) in the recent window vs the days before it.

    `gap` = accuracy minus the group's own always-on_time accuracy, so groups with many
    delays are judged fairly. `degraded`: the gap got worse by more than SUBGROUP_DROP_LIMIT.
    `weak`: the group sits more than WEAK_GAP_LIMIT below its always-on_time right now.
    Pass `since` to report() to leave out days served by an earlier model.
    """
    labelled = live[live["label"].notna()].assign(
        correct=lambda d: d["prediction"] == d["label"], on_time=lambda d: d["label"] == "on_time")
    columns = ["flights_recent", "accuracy_recent", "gap_recent", "flights_before", "accuracy_before",
               "gap_before", "change", "degraded", "weak"]
    if labelled.empty:
        return pd.DataFrame(columns=columns)
    dates = sorted(labelled["fl_date"].unique())
    cutoff = dates[-recent_days] if len(dates) > recent_days else dates[0]

    def summarise(part, suffix):
        g = part.groupby(column)
        return pd.DataFrame({f"flights_{suffix}": g.size(), f"accuracy_{suffix}": g["correct"].mean(),
                             f"gap_{suffix}": g["correct"].mean() - g["on_time"].mean()})

    table = summarise(labelled[labelled["fl_date"] >= cutoff], "recent").join(
        summarise(labelled[labelled["fl_date"] < cutoff], "before"), how="left")
    table = table[table["flights_recent"] >= min_flights]
    table["change"] = table["gap_recent"] - table["gap_before"]
    enough_before = table["flights_before"].fillna(0) >= min_flights
    table["degraded"] = enough_before & (table["change"] < -SUBGROUP_DROP_LIMIT)
    table["weak"] = table["gap_recent"] < -WEAK_GAP_LIMIT
    return table.sort_values("gap_recent")


def alarms(daily, subgroups=None):
    """Alarms with the date they concern and the moment they could have fired in real time."""
    found = []

    streak = 0
    for date, row in daily.iterrows():
        if row["labelled_share"] < LABELLED_COMPLETE:
            streak = 0
            continue
        streak = streak + 1 if row["gap"] < -BASELINE_GAP_LIMIT else 0
        if streak == CONSECUTIVE_DAYS:  # fires once, on the second bad day in a row
            found.append({"fl_date": date, "alarm": "error",
                          "detail": f"accuracy {row['accuracy']:.3f} vs always-on_time {row['always_on_time']:.3f}, "
                                    f"{CONSECUTIVE_DAYS} days in a row",
                          "could_fire_at": row["labels_done_at"]})
        if streak > CONSECUTIVE_DAYS:
            streak = CONSECUTIVE_DAYS  # keep the alarm on without repeating it every day

    # The alarms below compare whole days: a day still in progress would look like drift.
    finished = daily[daily["complete"]]
    psi_cols = [c for c in daily.columns if c.startswith("psi_")]
    for date, row in finished.iterrows():
        high = {c[4:]: round(row[c], 3) for c in psi_cols if row[c] > PSI_LIMIT}
        if high:
            found.append({"fl_date": date, "alarm": "input drift", "detail": f"PSI > {PSI_LIMIT}: {high}",
                          "could_fire_at": row["predictions_done_at"]})
        if row["unseen_airport_share"] > UNSEEN_LIMIT:
            found.append({"fl_date": date, "alarm": "unseen airports",
                          "detail": f"{row['unseen_airport_share']:.1%} of flights", "could_fire_at": row["predictions_done_at"]})

    # Prediction mix: compared only with earlier days of the same model version (a new
    # model is reported once as a "model change" instead), and fired once per run of
    # deviating days, re-armed after a normal day.
    shares, versions = finished["predicted_delay_share"], finished["main_version"]
    running = False
    for i, (date, share) in enumerate(shares.items()):
        history = shares.iloc[:i][versions.iloc[:i] == versions.iloc[i]].tail(MIX_HISTORY_DAYS)
        deviating = len(history) >= MIX_MIN_HISTORY and abs(share - history.median()) > MIX_JUMP_LIMIT
        if deviating and not running:
            found.append({"fl_date": date, "alarm": "prediction mix",
                          "detail": f"predicted delay share {share:.3f} vs median {history.median():.3f} "
                                    f"of previous days (model {versions.iloc[i]})",
                          "could_fire_at": finished.loc[date, "predictions_done_at"]})
        running = deviating
        if i > 0 and versions.iloc[i] != versions.iloc[i - 1]:
            found.append({"fl_date": date, "alarm": "model change",
                          "detail": f"model {versions.iloc[i - 1]} -> {versions.iloc[i]}: predicted delay share "
                                    f"{shares.iloc[i - 1]:.3f} -> {share:.3f}",
                          "could_fire_at": finished.loc[date, "predictions_done_at"]})

    for column, table in (subgroups or {}).items():
        for group, row in table[table["degraded"]].iterrows():
            found.append({"fl_date": "recent window", "alarm": f"subgroup degraded ({column})", "subject": group,
                          "detail": f"{group}: gap {row['gap_before']:+.3f} -> {row['gap_recent']:+.3f}",
                          "could_fire_at": None})
        # A group already reported as degraded is not reported as weak too.
        for group, row in table[table["weak"] & ~table["degraded"]].head(MAX_WEAK_ALARMS).iterrows():
            found.append({"fl_date": "recent window", "alarm": f"subgroup weak ({column})", "subject": group,
                          "detail": f"{group}: accuracy {row['accuracy_recent']:.3f}, "
                                    f"{-row['gap_recent']:.1%} below always-on_time "
                                    f"({int(row['flights_recent'])} flights)",
                          "could_fire_at": None})

    # `subject` identifies an alarm across runs (a flight date, or the airline/airport),
    # so the same alarm is not reported twice.
    table = pd.DataFrame(found, columns=["fl_date", "alarm", "subject", "detail", "could_fire_at"])
    table["subject"] = table["subject"].fillna(table["fl_date"])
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
    """The monitoring results as Prometheus gauges, pushed to the Pushgateway after each run.

    Per flight date (label fl_date), the latest finished day as plain series (easy to plot
    over time), per model version, the weakest groups, and the alarms currently raised.
    """
    m = PrometheusMetrics()
    m.add("run_timestamp_seconds", now if now is not None else pd.Timestamp.now(tz="UTC").timestamp(),
          "When the monitor last ran (Unix time)")
    m.add("live_flights", len(live), "Live flights in the monitored window")
    m.add("labelled_flights", int(live["label"].notna().sum()), "Live flights with a label in the window")

    for date, row in daily.iterrows():
        m.add("day_flights", row["flights"], "Live flights per flight date", fl_date=date)
        m.add("day_accuracy", row["accuracy"], "Accuracy per flight date", fl_date=date)
        m.add("day_always_on_time", row["always_on_time"], "Accuracy of always predicting on_time", fl_date=date)
        m.add("day_gap", row["gap"], "Accuracy minus always-on_time accuracy", fl_date=date)
        m.add("day_true_delay_share", row["true_delay_share"], "Share of flights really delayed", fl_date=date)
        if row["complete"]:
            m.add("day_predicted_delay_share", row["predicted_delay_share"],
                  "Share of flights the model predicts as delayed", fl_date=date)
            for col in [c for c in daily.columns if c.startswith("psi_")]:
                m.add("day_psi", row[col], "PSI of an input against the training reference",
                      fl_date=date, input=col[4:])

    labelled = daily[daily["labelled_share"] >= LABELLED_COMPLETE]
    if len(labelled):
        last = labelled.iloc[-1]
        m.add("latest_accuracy", last["accuracy"], "Accuracy on the latest fully labelled flight date")
        m.add("latest_always_on_time", last["always_on_time"], "Always-on_time accuracy on that date")
        m.add("latest_gap", last["gap"], "Accuracy minus always-on_time on that date")
        m.add("latest_true_delay_share", last["true_delay_share"], "Share really delayed on that date")
        m.add("latest_labelled_date_info", 1, "The latest fully labelled flight date", fl_date=labelled.index[-1])
    finished = daily[daily["complete"]]
    if len(finished):
        last = finished.iloc[-1]
        m.add("latest_predicted_delay_share", last["predicted_delay_share"],
              "Share predicted delayed on the latest finished flight date")
        for col in [c for c in daily.columns if c.startswith("psi_")]:
            m.add("latest_psi", last[col], "PSI of an input on the latest finished flight date", input=col[4:])
        m.add("latest_unseen_airport_share", last["unseen_airport_share"],
              "Flights from/to airports unseen in training, latest finished date")

    for version, row in versions.iterrows():
        m.add("version_accuracy", row["accuracy"], "Accuracy per model version", version=version)
        m.add("version_always_on_time", row["always_on_time"], "Always-on_time accuracy per version", version=version)
        m.add("version_flights", row["flights"], "Labelled flights per model version", version=version)

    for column, table in subgroups.items():
        for group, row in table.head(10).iterrows():  # the 10 weakest groups per column
            m.add("subgroup_gap", row["gap_recent"], "Accuracy minus always-on_time, recent window",
                  column=column, group=group)
            m.add("subgroup_accuracy", row["accuracy_recent"], "Accuracy, recent window", column=column, group=group)
            m.add("subgroup_flights", row["flights_recent"], "Labelled flights, recent window",
                  column=column, group=group)

    m.add("alarms_active", len(found), "Alarms raised by the latest run")
    for alarm, count in found["alarm"].value_counts().items():
        m.add("alarms_by_type", count, "Alarms raised by the latest run, per type", alarm=alarm)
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
    found = alarms(daily, subgroups)
    versions, ks = version_report(live), ks_report(live, reference)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"{len(live):,} live flights, {live['label'].notna().sum():,} labelled, "
          f"flight dates {daily.index.min()} .. {daily.index.max()}\n")
    show = ["flights", "labelled_share", "accuracy", "always_on_time", "gap", "predicted_delay_share",
            "true_delay_share", *[c for c in daily.columns if c.startswith("psi_")], "unseen_airport_share",
            "model_versions"]
    print("== Per flight date\n" + daily[show].round(3).to_string() + "\n")
    print("== Per model version\n" + versions.round(3).to_string() + "\n")
    print("== Inputs, all live data vs reference (KS and PSI)\n" + ks.round(4).to_string() + "\n")
    for column, table in subgroups.items():
        print(f"== Worst {column}s, last {RECENT_DAYS} labelled days (gap = accuracy - always-on_time)\n"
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
