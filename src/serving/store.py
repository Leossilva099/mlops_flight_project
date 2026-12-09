import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY,
    request_id    TEXT,
    mode          TEXT,
    position      INTEGER NOT NULL,
    predicted_at  TEXT NOT NULL,
    fl_date       TEXT,
    carrier       TEXT,
    origin        TEXT,
    dest          TEXT,
    instance      TEXT NOT NULL,
    prediction    TEXT NOT NULL,
    label         TEXT,
    outcome       TEXT,
    labeled_at    TEXT,
    model_version TEXT
);
CREATE INDEX IF NOT EXISTS predictions_request ON predictions (request_id, position);
CREATE INDEX IF NOT EXISTS predictions_mode_date ON predictions (mode, fl_date);

CREATE TABLE IF NOT EXISTS label_deliveries (
    id            INTEGER PRIMARY KEY,
    request_id    TEXT,
    mode          TEXT,
    received_at   TEXT NOT NULL,
    matched       INTEGER NOT NULL,
    payload       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS flight_schedule (
    mode          TEXT NOT NULL,
    fl_date       TEXT NOT NULL,
    tail          TEXT NOT NULL,
    carrier       TEXT,
    origin        TEXT,
    dest          TEXT,
    crs_dep       REAL,
    crs_arr       REAL,
    elapsed       REAL,
    distance      REAL,
    arr_delay     REAL
);
CREATE INDEX IF NOT EXISTS flight_schedule_lookup ON flight_schedule (mode, fl_date, tail);
CREATE UNIQUE INDEX IF NOT EXISTS flight_schedule_key ON flight_schedule (mode, fl_date, tail, crs_dep, origin, dest);
"""


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def text(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (str, int, float)):
        return str(value)
    return None


def dump_json(value: Any) -> str:
    return json.dumps(value, default=str)


def num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number


def schedule_row(mode: str, record: dict[str, Any]) -> tuple | None:
    tail, fl_date = text(record.get("TAIL_NUM")), text(record.get("FL_DATE"))
    if tail is None or fl_date is None:
        return None
    return (mode, fl_date, tail, text(record.get("OP_UNIQUE_CARRIER")),
            text(record.get("ORIGIN")), text(record.get("DEST")),
            num(record.get("CRS_DEP_TIME")), num(record.get("CRS_ARR_TIME")),
            num(record.get("CRS_ELAPSED_TIME")), num(record.get("DISTANCE")), None)


class PredictionStore:
    def __init__(self, path: str):
        self.path = path
        with self.transaction() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
            if "model_version" not in columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN model_version TEXT")
            schedule_columns = {row[1] for row in conn.execute("PRAGMA table_info(flight_schedule)")}
            if "carrier" not in schedule_columns:
                conn.execute("ALTER TABLE flight_schedule ADD COLUMN carrier TEXT")
            if "arr_delay" not in schedule_columns:
                conn.execute("ALTER TABLE flight_schedule ADD COLUMN arr_delay REAL")
            self.backfill_schedule(conn)

    @staticmethod
    def backfill_schedule(conn) -> None:
        try:
            if conn.execute("SELECT 1 FROM flight_schedule LIMIT 1").fetchone() is not None:
                return
            conn.execute(
                "INSERT OR IGNORE INTO flight_schedule (mode, fl_date, tail, carrier, origin, dest, crs_dep, crs_arr, elapsed, distance, arr_delay)"
                " SELECT COALESCE(mode, ''), fl_date, json_extract(instance, '$.TAIL_NUM'), carrier, origin, dest,"
                " json_extract(instance, '$.CRS_DEP_TIME'), json_extract(instance, '$.CRS_ARR_TIME'),"
                " json_extract(instance, '$.CRS_ELAPSED_TIME'), json_extract(instance, '$.DISTANCE'),"
                " json_extract(outcome, '$.ARR_DELAY')"
                " FROM predictions WHERE fl_date IS NOT NULL AND json_valid(instance)"
                " AND json_extract(instance, '$.TAIL_NUM') IS NOT NULL"
            )
        except Exception:
            pass

    def flight_history(self, tails, start_date: str, end_date: str, mode: Any = None):
        import pandas as pd

        columns = ["FL_DATE", "TAIL_NUM", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST",
                   "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME", "DISTANCE", "ARR_DELAY"]
        mode_key = text(mode) or ""
        wanted = [str(t) for t in dict.fromkeys(tails or []) if t is not None and str(t) != ""]
        if tails is not None and not wanted:
            return pd.DataFrame(columns=columns)
        rows = []
        with self.transaction() as conn:
            for start in range(0, max(len(wanted), 1), 800):
                chunk = wanted[start:start + 800]
                marks = ", ".join("?" * len(chunk))
                where = f" AND tail IN ({marks})" if chunk else ""
                rows.extend(conn.execute(
                    "SELECT fl_date, tail, carrier, origin, dest, crs_dep, crs_arr, elapsed, distance, arr_delay FROM flight_schedule"
                    f" WHERE mode = ? AND fl_date >= ? AND fl_date <= ?{where}",
                    [mode_key, start_date, end_date, *chunk],
                ).fetchall())
        return pd.DataFrame(rows, columns=columns)

    @contextmanager
    def transaction(self):
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def save_predictions(self, request_id: Any, mode: Any, instances: list[Any], labels: list[str],
                         model_version: str | None = None) -> None:
        now = timestamp()
        rows, schedule = [], []
        mode_key = text(mode) or ""
        for position, (instance, label) in enumerate(zip(instances, labels)):
            record = instance if isinstance(instance, dict) else {}
            rows.append((
                text(request_id), text(mode), position, now,
                text(record.get("FL_DATE")), text(record.get("OP_UNIQUE_CARRIER")),
                text(record.get("ORIGIN")), text(record.get("DEST")),
                dump_json(instance), label, model_version,
            ))
            entry = schedule_row(mode_key, record)
            if entry is not None:
                schedule.append(entry)
        with self.transaction() as conn:
            conn.executemany(
                "INSERT INTO predictions (request_id, mode, position, predicted_at, fl_date, carrier,"
                " origin, dest, instance, prediction, model_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            if schedule:
                conn.executemany(
                    "INSERT OR IGNORE INTO flight_schedule (mode, fl_date, tail, carrier, origin, dest, crs_dep, crs_arr, elapsed, distance, arr_delay)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    schedule,
                )

    def save_labels(self, payload: dict[str, Any]) -> int:
        request_id = text(payload.get("request_id"))
        labels = payload.get("labels") if isinstance(payload.get("labels"), list) else []
        outcomes = payload.get("outcomes") if isinstance(payload.get("outcomes"), list) else []
        now = timestamp()
        matched = 0
        with self.transaction() as conn:
            for position, label in enumerate(labels):
                outcome = outcomes[position] if position < len(outcomes) else None
                updated = conn.execute(
                    "UPDATE predictions SET label = ?, outcome = ?, labeled_at = ?"
                    " WHERE request_id = ? AND position = ?",
                    (text(label), None if outcome is None else dump_json(outcome), now, request_id, position),
                ).rowcount
                matched += updated > 0
            conn.execute(
                "INSERT INTO label_deliveries (request_id, mode, received_at, matched, payload)"
                " VALUES (?, ?, ?, ?, ?)",
                (request_id, text(payload.get("mode")), now, matched, dump_json(payload)),
            )
            schedule = []
            for mode, instance, outcome in conn.execute(
                "SELECT mode, instance, outcome FROM predictions WHERE request_id = ? AND outcome IS NOT NULL",
                (request_id,),
            ).fetchall():
                try:
                    record = json.loads(instance)
                    result = json.loads(outcome)
                except (TypeError, ValueError):
                    continue
                arr_delay = num(result.get("ARR_DELAY")) if isinstance(result, dict) else None
                tail, fl_date = text(record.get("TAIL_NUM")), text(record.get("FL_DATE"))
                if arr_delay is None or tail is None or fl_date is None:
                    continue
                schedule.append((arr_delay, text(mode) or "", fl_date, tail,
                                 num(record.get("CRS_DEP_TIME")), text(record.get("ORIGIN")), text(record.get("DEST"))))
            if schedule:
                conn.executemany(
                    "UPDATE flight_schedule SET arr_delay = ? WHERE mode = ? AND fl_date = ? AND tail = ?"
                    " AND crs_dep IS ? AND origin IS ? AND dest IS ?",
                    schedule,
                )
        return matched
