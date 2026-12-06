"""SQLite store for served predictions and the labels delivered later.

One row per classified instance. /classify inserts the rows; /labels fills in
the true label and outcome by (request_id, position), so live performance per
airline/airport and drift can be computed with plain SQL. Every /labels
payload is also kept as received, including ones that match no request.
"""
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
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _text(value: Any) -> str | None:
    """IDs and codes as text; anything else (missing, objects, ...) as NULL."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (str, int, float)):
        return str(value)
    return None


def _json(value: Any) -> str:
    return json.dumps(value, default=str)


class PredictionStore:
    def __init__(self, path: str):
        self.path = path
        with self._transaction() as conn:
            conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the API's writes
            conn.executescript(SCHEMA)
            # Databases created before model_version existed: add the column (old rows stay NULL).
            columns = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
            if "model_version" not in columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN model_version TEXT")

    @contextmanager
    def _transaction(self):
        # A connection per call: FastAPI runs the endpoints in a thread pool.
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def save_predictions(self, request_id: Any, mode: Any, instances: list[Any], labels: list[str],
                         model_version: str | None = None) -> None:
        now = _now()
        rows = []
        for position, (instance, label) in enumerate(zip(instances, labels)):
            record = instance if isinstance(instance, dict) else {}
            rows.append((
                _text(request_id), _text(mode), position, now,
                _text(record.get("FL_DATE")), _text(record.get("OP_UNIQUE_CARRIER")),
                _text(record.get("ORIGIN")), _text(record.get("DEST")),
                _json(instance), label, model_version,
            ))
        with self._transaction() as conn:
            conn.executemany(
                "INSERT INTO predictions (request_id, mode, position, predicted_at, fl_date, carrier,"
                " origin, dest, instance, prediction, model_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def save_labels(self, payload: dict[str, Any]) -> int:
        """Attach labels to the stored predictions; returns how many positions matched."""
        request_id = _text(payload.get("request_id"))
        labels = payload.get("labels") if isinstance(payload.get("labels"), list) else []
        outcomes = payload.get("outcomes") if isinstance(payload.get("outcomes"), list) else []
        now = _now()
        matched = 0
        with self._transaction() as conn:
            for position, label in enumerate(labels):
                outcome = outcomes[position] if position < len(outcomes) else None
                updated = conn.execute(
                    "UPDATE predictions SET label = ?, outcome = ?, labeled_at = ?"
                    " WHERE request_id = ? AND position = ?",
                    (_text(label), None if outcome is None else _json(outcome), now, request_id, position),
                ).rowcount
                matched += updated > 0
            conn.execute(
                "INSERT INTO label_deliveries (request_id, mode, received_at, matched, payload)"
                " VALUES (?, ?, ?, ?, ?)",
                (request_id, _text(payload.get("mode")), now, matched, _json(payload)),
            )
        return matched
