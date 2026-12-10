import argparse
import json
import os
import random
import sqlite3
import sys

import pandas as pd

LABELS = ("on_time", "moderate_delay", "severe_delay")
CHUNK = 10_000

challenger_alias = os.getenv('CHALLENGER_ALIAS', 'staging')
champion_alias = os.getenv('CHAMPION_ALIAS', 'production')

model_name = os.getenv('MLFLOW_MODEL_NAME')
if not model_name:
    raise EnvironmentError("Missing required env var: MLFLOW_MODEL_NAME")


def macro_f1(predicted, true):
    f1s = []
    for c in LABELS:
        tp = sum(p == c and t == c for p, t in zip(predicted, true))
        fp = sum(p == c and t != c for p, t in zip(predicted, true))
        fn = sum(p != c and t == c for p, t in zip(predicted, true))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def accuracy(predicted, true):
    return sum(p == t for p, t in zip(predicted, true)) / len(true)


def load_labelled(db_path, days, max_flights, seed=42):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        dates = [r[0] for r in conn.execute(
            "SELECT DISTINCT fl_date FROM predictions WHERE mode = 'live' AND label IS NOT NULL "
            "AND fl_date IS NOT NULL ORDER BY fl_date DESC LIMIT ?", (days,))]
        if not dates:
            return [], [], None
        start = dates[-1]
        ids = [r[0] for r in conn.execute(
            "SELECT id FROM predictions WHERE mode = 'live' AND label IS NOT NULL AND fl_date >= ? "
            "ORDER BY id", (start,))]
        if len(ids) > max_flights:
            ids = sorted(random.Random(seed).sample(ids, max_flights))
        records, labels = [], []
        for i in range(0, len(ids), 900):
            part = ids[i:i + 900]
            rows = conn.execute(
                f"SELECT instance, label FROM predictions WHERE id IN ({','.join('?' * len(part))}) ORDER BY id",
                part)
            for instance, label in rows:
                records.append(json.loads(instance))
                labels.append(label)
        return records, labels, (start, dates[0])
    finally:
        conn.close()


def records_to_frame():
    for module in ("serving.app", "app"):
        try:
            mod = __import__(module, fromlist=["_records_to_frame"])
            print(f"Input conversion: {module}._records_to_frame (same as the API)")
            return mod._records_to_frame
        except Exception:
            continue
    print("Input conversion: pandas.DataFrame (API helper not importable)")
    return lambda records: pd.DataFrame([r if isinstance(r, dict) else {} for r in records])


def predict(model, records, to_frame):
    out = []
    for i in range(0, len(records), CHUNK):
        result = model.predict(to_frame(records[i:i + CHUNK]))
        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        out.extend(str(v) for v in list(result))
    return out


def decide(challenger_f1, champion_f1):
    return challenger_f1 >= champion_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="/data/serving.db")
    parser.add_argument("--days", type=int, default=14, help="last N labelled flight dates")
    parser.add_argument("--max-flights", type=int, default=50_000, help="random sample cap (memory/CPU on VM2)")
    parser.add_argument("--min-flights", type=int, default=1_000, help="below this, not enough data to judge")
    args = parser.parse_args()

    import mlflow.pyfunc
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    try:
        challenger = client.get_model_version_by_alias(model_name, challenger_alias)
    except MlflowException:
        raise RuntimeError(f"No model tagged '{challenger_alias}' found for {model_name}")
    try:
        champion = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException:
        print(f"No model tagged '{champion_alias}' yet: '{challenger_alias}' passes the gate")
        return
    print(f"Challenger: {model_name} version {challenger.version} ('{challenger_alias}')")
    print(f"Champion:   {model_name} version {champion.version} ('{champion_alias}')")
    if challenger.version == champion.version:
        print("Same model version on both aliases: nothing to compare, passes the gate")
        return

    records, labels, window = load_labelled(args.db, args.days, args.max_flights)
    if len(records) < args.min_flights:
        print(f"Only {len(records)} labelled live flights (< {args.min_flights}): not enough to judge, passes the gate (the WF2 offline gate still applies)")
        return
    print(f"Replaying {len(records):,} labelled live flights, flight dates {window[0]} .. {window[1]}")

    to_frame = records_to_frame()
    scores = {}
    for alias, version in ((challenger_alias, challenger), (champion_alias, champion)):
        model = mlflow.pyfunc.load_model(f"models:/{model_name}@{alias}")
        predicted = predict(model, records, to_frame)
        scores[alias] = (macro_f1(predicted, labels), accuracy(predicted, labels))
        print(f"  {alias:<11} v{version.version}: macro-F1 {scores[alias][0]:.4f}  accuracy {scores[alias][1]:.4f}")

    c_f1, p_f1 = scores[challenger_alias][0], scores[champion_alias][0]
    if not decide(c_f1, p_f1):
        print(f"'{challenger_alias}' macro-F1 {c_f1:.4f} < '{champion_alias}' {p_f1:.4f} "
              f"on the same live flights: not promoted, production keeps version {champion.version}")
        sys.exit(1)
    print(f"'{challenger_alias}' macro-F1 {c_f1:.4f} >= '{champion_alias}' {p_f1:.4f} "
          "on the same live flights: passes the gate")


if __name__ == "__main__":
    main()