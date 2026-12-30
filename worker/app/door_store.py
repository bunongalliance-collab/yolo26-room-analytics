"""Persist door crossing events to SQLite, with a retry queue for failed writes.

The worker is the only writer. Each write opens its own connection, as the rest of the worker does.
"""
import sqlite3
import time
from datetime import datetime
from typing import List

from door_counter import CrossingEvent

SCHEMA = """
CREATE TABLE IF NOT EXISTS door_events (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    local_date TEXT NOT NULL,
    door_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    group_size INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_door_events_day ON door_events(local_date, door_id, direction);
"""


def init_door_table(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


class DoorEventWriter:
    def __init__(self, db_path: str, max_retry_sec: float = 60.0):
        self.db_path = db_path
        self.max_retry_sec = max_retry_sec
        self._pending: List[tuple] = []  # (first_failed_at, CrossingEvent)

    def write(self, events: List[CrossingEvent]) -> None:
        now = time.time()
        queue = self._pending + [(now, e) for e in events]
        if not queue:
            return
        rows = [
            (
                e.ts,
                datetime.fromtimestamp(e.ts).strftime("%Y-%m-%d"),
                e.door_id,
                e.direction,
                e.track_id,
                e.group_size,
            )
            for _, e in queue
        ]
        try:
            conn = sqlite3.connect(self.db_path, timeout=5)
            try:
                conn.executemany(
                    "INSERT INTO door_events(ts, local_date, door_id, direction, track_id, group_size) "
                    "VALUES (?,?,?,?,?,?)",
                    rows,
                )
                conn.commit()
            finally:
                conn.close()
            self._pending = []
        except sqlite3.Error as exc:
            print(f"[db] door write skipped, will retry: {exc}", flush=True)
            kept = [(first, e) for first, e in queue if now - first <= self.max_retry_sec]
            dropped = len(queue) - len(kept)
            if dropped:
                print(f"[db] door events dropped after retry window: {dropped}", flush=True)
            self._pending = kept
