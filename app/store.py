"""Tiny SQLite store for prediction + feedback logs (swap for RDS/S3 later)."""
import json
import sqlite3
import time
from contextlib import closing

from churn.config import log_db_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY, ts REAL, features TEXT,
    probability REAL, prediction INTEGER, latency_ms REAL
);
CREATE TABLE IF NOT EXISTS feedback (
    prediction_id TEXT, ts REAL, actual_churn INTEGER
);
"""


def _connect() -> sqlite3.Connection:
    path = log_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def init_db() -> None:
    with closing(_connect()) as conn:
        conn.executescript(SCHEMA)


def log_prediction(pid: str, features: dict, probability: float, prediction: bool,
                   latency_ms: float) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
            (pid, time.time(), json.dumps(features), probability, int(prediction), latency_ms),
        )


def prediction_exists(pid: str) -> bool:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT 1 FROM predictions WHERE id = ?", (pid,)).fetchone()
    return row is not None


def log_feedback(pid: str, actual_churn: bool) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("INSERT INTO feedback VALUES (?, ?, ?)", (pid, time.time(), int(actual_churn)))
