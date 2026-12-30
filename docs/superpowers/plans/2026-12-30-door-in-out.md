# Door IN/OUT Counting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Count people entering and leaving the building through two doors, per door and per day, with a group audit for side-by-side walkers.

**Architecture:** Pure counting logic lives in a new module with no camera or database dependency, so it is tested in isolation. The worker feeds it each frame's tracks and writes the resulting events to a new `door_events` table. The dashboard reads daily totals through the existing read-only path.

**Tech Stack:** Python 3.11, numpy, sqlite3 (stdlib), FastAPI (dashboard), pytest (new, tests only).

**Spec:** `docs/superpowers/specs/2026-12-30-door-in-out-design.md`

## Global Constraints

- Must run on macOS (MPS) and Windows (CPU); no OS-specific calls in the new modules.
- Database is SQLite WAL, written only by the worker; the dashboard opens it read-only.
- A crossing cooldown of 3.0 seconds per track per door.
- Group window of 1.0 second; a group is two or more crossings in the same door and direction.
- Door positions are normalised frame coordinates (0 to 1).
- Local date for daily totals.
- No change to existing zone behaviour or the 3D view.

## Review Focus

1. A track that stays inside the doorway (jitter across the line) must not count twice. Test: Task 1, `test_jitter_does_not_double_count`.
2. A track with no previous position (first frame it appears) must not count as a crossing. Test: Task 1, `test_first_sighting_is_not_a_crossing`.
3. A database write that fails must not silently drop the event. Test: Task 3, `test_failed_write_is_retried`.
4. A missing or malformed `doors.json` must not stop the worker or wipe the last good config. Test: Task 2, `test_invalid_file_keeps_last_good`.
5. Two people crossing together within the group window must each be recorded with the group size. Test: Task 1, `test_group_size_for_simultaneous_crossings`.

---

### Task 1: Crossing and group logic (pure)

**Files:**
- Create: `worker/app/door_counter.py`
- Test: `tests/test_door_counter.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `@dataclass Door(id: str, name: str, p1: tuple[float, float], p2: tuple[float, float], in_side: int)` where `in_side` is `+1` or `-1`, the sign of the side that is inside.
  - `@dataclass CrossingEvent(door_id: str, direction: str, track_id: int, ts: float, group_size: int)` where `direction` is `"in"` or `"out"`.
  - `class DoorCounter(doors: list[Door], cooldown: float = 3.0, group_window: float = 1.0)` with:
    - `update(tracks: dict[int, tuple[float, float]], ts: float) -> list[CrossingEvent]`. `tracks` maps track id to foot point `(x, y)` in normalised coordinates.
    - Keeps the previous foot point per track, and the last counted time per (track, door).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_door_counter.py
from door_counter import Door, DoorCounter

# Horizontal line y = 0.5 from x 0.0 to 1.0. Inside is y > 0.5 (in_side = +1).
DOOR = Door(id="door_1", name="Entrance", p1=(0.0, 0.5), p2=(1.0, 0.5), in_side=+1)

def test_crossing_from_outside_to_inside_is_in():
    c = DoorCounter([DOOR])
    c.update({1: (0.5, 0.40)}, ts=0.0)
    events = c.update({1: (0.5, 0.60)}, ts=0.1)
    assert [(e.door_id, e.direction, e.track_id) for e in events] == [("door_1", "in", 1)]

def test_reverse_crossing_is_out():
    c = DoorCounter([DOOR])
    c.update({1: (0.5, 0.60)}, ts=0.0)
    events = c.update({1: (0.5, 0.40)}, ts=0.1)
    assert [e.direction for e in events] == ["out"]

def test_first_sighting_is_not_a_crossing():
    c = DoorCounter([DOOR])
    assert c.update({1: (0.5, 0.60)}, ts=0.0) == []

def test_jitter_does_not_double_count():
    c = DoorCounter([DOOR], cooldown=3.0)
    c.update({1: (0.5, 0.40)}, ts=0.0)
    first = c.update({1: (0.5, 0.60)}, ts=0.1)
    again = c.update({1: (0.5, 0.40)}, ts=0.2)   # back across
    again2 = c.update({1: (0.5, 0.60)}, ts=0.3)  # across again within cooldown
    assert len(first) == 1
    assert again == [] and again2 == []

def test_group_size_for_simultaneous_crossings():
    c = DoorCounter([DOOR], group_window=1.0)
    c.update({1: (0.4, 0.40), 2: (0.6, 0.40)}, ts=0.0)
    events = c.update({1: (0.4, 0.60), 2: (0.6, 0.60)}, ts=0.1)
    assert len(events) == 2
    assert all(e.group_size == 2 for e in events)

def test_single_person_group_size_is_one():
    c = DoorCounter([DOOR])
    c.update({1: (0.5, 0.40)}, ts=0.0)
    events = c.update({1: (0.5, 0.60)}, ts=0.1)
    assert events[0].group_size == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_door_counter.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'door_counter'`

- [ ] **Step 3: Implement `DoorCounter` in `worker/app/door_counter.py`**

Use a standard segment intersection test between the previous and current foot point and the door segment. The side of a point is the sign of the 2D cross product of the door direction and the point offset; `in_side` is compared against it. Apply the cooldown per (track, door). Group size counts crossings with the same door and direction whose timestamps fall within `group_window` of the first crossing in that batch.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_door_counter.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add worker/app/door_counter.py tests/test_door_counter.py
git commit -m "feat: add door crossing and group logic"
```

---

### Task 2: Door configuration file

**Files:**
- Create: `worker/app/door_config.py`
- Test: `tests/test_door_config.py`

**Interfaces:**
- Consumes: `Door` from Task 1.
- Produces: `load_doors(path: Path, last_good: list[Door]) -> list[Door]`. Returns the parsed doors, or `last_good` if the file is missing or invalid (printing one error line). Validation: a list of objects with `id` (unique, non-empty, at most 64 chars), `name` (at most 128 chars), `p1` and `p2` (each `[x, y]`, finite, within 0 to 1), `in_side` (exactly `1` or `-1`). Two points must differ.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_door_config.py
import json
from pathlib import Path
from door_config import load_doors
from door_counter import Door

GOOD = [{"id": "door_1", "name": "Entrance", "p1": [0, 0.5], "p2": [1, 0.5], "in_side": 1}]

def test_valid_file_loads(tmp_path: Path):
    f = tmp_path / "doors.json"
    f.write_text(json.dumps(GOOD))
    doors = load_doors(f, last_good=[])
    assert doors == [Door("door_1", "Entrance", (0.0, 0.5), (1.0, 0.5), 1)]

def test_invalid_file_keeps_last_good(tmp_path: Path):
    f = tmp_path / "doors.json"
    f.write_text("{not json")
    last = [Door("door_1", "Entrance", (0.0, 0.5), (1.0, 0.5), 1)]
    assert load_doors(f, last_good=last) == last

def test_missing_file_returns_last_good(tmp_path: Path):
    last = [Door("door_1", "Entrance", (0.0, 0.5), (1.0, 0.5), 1)]
    assert load_doors(tmp_path / "nope.json", last_good=last) == last

def test_bad_in_side_is_rejected(tmp_path: Path):
    f = tmp_path / "doors.json"
    bad = [dict(GOOD[0], in_side=0)]
    f.write_text(json.dumps(bad))
    assert load_doors(f, last_good=[]) == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_door_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'door_config'`

- [ ] **Step 3: Implement `load_doors` in `worker/app/door_config.py`**

Validate each field as listed in Interfaces. Write nothing back to the file, so an invalid edit never overwrites the owner's file. Print one line on failure.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_door_config.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add worker/app/door_config.py tests/test_door_config.py
git commit -m "feat: load and validate door line config"
```

---

### Task 3: Event storage with retry

**Files:**
- Create: `worker/app/door_store.py`
- Test: `tests/test_door_store.py`

**Interfaces:**
- Consumes: `CrossingEvent` from Task 1.
- Produces:
  - `init_door_table(conn: sqlite3.Connection) -> None`. Creates `door_events(id INTEGER PRIMARY KEY, ts REAL, local_date TEXT, door_id TEXT, direction TEXT, track_id INTEGER, group_size INTEGER)` if missing, with an index on `(local_date, door_id, direction)`.
  - `class DoorEventWriter(db_path: str, max_retry_sec: float = 60.0)` with `write(events: list[CrossingEvent]) -> None`. Failed events are kept in memory and retried on the next `write` call, and dropped with a logged line only after `max_retry_sec`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_door_store.py
import sqlite3
from door_counter import CrossingEvent
from door_store import init_door_table, DoorEventWriter

def ev(direction="in", ts=1.0):
    return CrossingEvent("door_1", direction, 7, ts, 1)

def test_write_and_read_back(tmp_path):
    db = str(tmp_path / "t.db")
    conn = sqlite3.connect(db); init_door_table(conn); conn.close()
    w = DoorEventWriter(db)
    w.write([ev("in"), ev("out")])
    rows = sqlite3.connect(db).execute("SELECT direction FROM door_events ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["in", "out"]

def test_failed_write_is_retried(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    conn = sqlite3.connect(db); init_door_table(conn); conn.close()
    w = DoorEventWriter(db)
    real_connect = sqlite3.connect
    calls = {"n": 0}
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_connect(*a, **k)
    monkeypatch.setattr(sqlite3, "connect", flaky)
    w.write([ev()])
    w.write([])
    rows = real_connect(db).execute("SELECT COUNT(*) FROM door_events").fetchone()[0]
    assert rows == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_door_store.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'door_store'`

- [ ] **Step 3: Implement `init_door_table` and `DoorEventWriter` in `worker/app/door_store.py`**

Use a fresh connection per `write` call, matching the existing worker pattern. `local_date` is set from the event timestamp in local time. Keep the pending list in memory. Log `[db] door write skipped` once per failure, and `[db] door events dropped after retry window` when an event is dropped.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_door_store.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add worker/app/door_store.py tests/test_door_store.py
git commit -m "feat: store door events with retry"
```

---

### Task 4: Wire counting into the native worker

**Files:**
- Modify: `worker/app/native_worker.py` (the per-frame tracking loop, after `assigner.assign`, around the existing `tracks` build)
- Modify: `worker/launch.py` (set `DOORS_FILE` to `ROOT / "data" / "doors.json"` in `build_env`)
- Create: `data/doors.json` (not committed; created from the owner's labelled positions)

**Interfaces:**
- Consumes: `DoorCounter` (Task 1), `load_doors` (Task 2), `DoorEventWriter` and `init_door_table` (Task 3), and the existing track list.
- Produces: no new public function. Adds a `door_counter` and `door_writer` at worker start, and writes events each frame.

- [ ] **Step 1: Write the failing integration check**

Add a test that imports the worker's door-update helper, with a fake track list, and asserts one event is written. The helper is `process_door_frame(counter, writer, tracks, ts)` added to `native_worker.py`.

```python
# tests/test_worker_doors.py
import sqlite3
from door_counter import Door, DoorCounter
from door_store import init_door_table, DoorEventWriter
from native_worker import process_door_frame

def test_frame_writes_one_in_event(tmp_path):
    db = str(tmp_path / "t.db")
    conn = sqlite3.connect(db); init_door_table(conn); conn.close()
    door = Door("door_1", "Entrance", (0.0, 0.5), (1.0, 0.5), 1)
    counter, writer = DoorCounter([door]), DoorEventWriter(db)
    process_door_frame(counter, writer, {1: (0.5, 0.40)}, ts=0.0)
    process_door_frame(counter, writer, {1: (0.5, 0.60)}, ts=0.1)
    assert sqlite3.connect(db).execute("SELECT direction FROM door_events").fetchall() == [("in",)]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_worker_doors.py -v`
Expected: FAIL with `ImportError: cannot import name 'process_door_frame'`

- [ ] **Step 3: Implement `process_door_frame` and wire it in**

- `process_door_frame(counter, writer, tracks, ts)` calls `counter.update`, then `writer.write` with the events.
- Build each track's foot point as `((x1 + x2) / 2, y2)` from its box, divided by frame width and height, so the points are normalised 0 to 1.
- In `native_worker.py`, load doors with `load_doors(DOORS_FILE, last_good=[])` at start and reload every 10 seconds. Re-create the counter only when the door list changes, keeping per-track state otherwise.
- Read `DOORS_FILE` from the environment; default to `data/doors.json` in the project folder.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/ -v`
Expected: all tests from Tasks 1 to 4 pass

- [ ] **Step 5: Commit**

```bash
git add worker/app/native_worker.py worker/launch.py tests/test_worker_doors.py
git commit -m "feat: count door crossings in the native worker"
```

---

### Task 5: Group audit snapshots

**Files:**
- Modify: `worker/app/native_worker.py` (inside `process_door_frame`, when an event has `group_size >= 2`)
- Test: `tests/test_group_audit.py`

**Interfaces:**
- Consumes: `CrossingEvent` (Task 1), `DoorEventWriter` (Task 3).
- Produces: `save_group_snapshot(frame, door_id: str, direction: str, ts: float, group_size: int, snap_dir: Path) -> Path`. Writes `snap_dir/groups/{YYYYMMDD-HHMMSS}_{door_id}_{direction}_{group_size}.jpg`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_group_audit.py
import numpy as np
from pathlib import Path
from native_worker import save_group_snapshot

def test_group_snapshot_is_written(tmp_path: Path):
    frame = np.zeros((50, 80, 3), dtype=np.uint8)
    p = save_group_snapshot(frame, "door_1", "in", 0.0, 3, tmp_path)
    assert p.exists() and p.parent.name == "groups" and "_door_1_in_3" in p.name
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_group_audit.py -v`
Expected: FAIL with `ImportError: cannot import name 'save_group_snapshot'`

- [ ] **Step 3: Implement `save_group_snapshot` and call it from `process_door_frame`**

Use the existing atomic JPEG writer in `native_worker.py` (`write_jpg_atomic`). Save only one snapshot per door, direction and group. Use the group's first timestamp in the file name.

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_group_audit.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add worker/app/native_worker.py tests/test_group_audit.py
git commit -m "feat: save snapshots for group door crossings"
```

---

### Task 6: Dashboard daily totals

**Files:**
- Modify: `web/app/server.py` (add two read-only endpoints)
- Test: `tests/test_door_totals.py`

**Interfaces:**
- Consumes: `door_events` table (Task 3). Uses the existing `read_only_db()` context manager and `db_unavailable(e)` helper.
- Produces:
  - `GET /api/doors/today` returns `{"date": "YYYY-MM-DD", "doors": [{"door_id": str, "in": int, "out": int}], "building": {"in": int, "out": int}}`.
  - `GET /api/doors/daily?days=7` returns `{"days": [{"date": str, "in": int, "out": int}]}`.
  - Both return 503 with the existing JSON if the database is unavailable.
- Helper: `door_totals(conn, date: str | None) -> dict` used by the endpoint and by the tests.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_door_totals.py
import sqlite3
from door_store import init_door_table
from server import door_totals

def test_totals_count_in_and_out_per_door(tmp_path):
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db); init_door_table(conn)
    conn.executemany(
        "INSERT INTO door_events(ts, local_date, door_id, direction, track_id, group_size) VALUES (?,?,?,?,?,?)",
        [(1, "2026-12-30", "door_1", "in", 1, 1), (2, "2026-12-30", "door_1", "in", 2, 1),
         (3, "2026-12-30", "door_2", "in", 3, 1), (4, "2026-12-30", "door_2", "out", 4, 1)])
    conn.commit()
    t = door_totals(conn, "2026-12-30")
    by_id = {d["door_id"]: d for d in t["doors"]}
    assert by_id["door_1"]["in"] == 2 and by_id["door_2"]["out"] == 1
    assert t["building"] == {"in": 3, "out": 1}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_door_totals.py -v`
Expected: FAIL with `ImportError: cannot import name 'door_totals'`

- [ ] **Step 3: Implement `door_totals` and the two endpoints in `web/app/server.py`**

`door_totals` runs one `GROUP BY door_id, direction` query filtered by `local_date`. If `date` is `None`, use today's local date. The daily endpoint runs one query for the last `days` local dates, clamped to 1–60.

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_door_totals.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add web/app/server.py tests/test_door_totals.py
git commit -m "feat: add daily door in/out totals to dashboard API"
```

---

### Task 7: Calibrate lines and audit on real footage

**Files:**
- Create: `data/doors.json` (owner's real positions, not committed)
- Create: `docs/superpowers/plans/door-audit-notes.md` (audit results, committed)

**Interfaces:**
- Consumes: the running worker and dashboard from Tasks 4 to 6.
- Produces: the audit notes, with the hand count, the system count and the group undercount.

- [ ] **Step 1: Set the two door lines**

From the labelled image, set `p1` and `p2` for each door on the floor line in front of it, normalised to the frame (the frame is 2560 × 1440). Set `in_side` so that the inside is on the side the person walks toward when entering.

Verify on the live video: walk through each door once and confirm the dashboard shows one IN. Adjust the line until it does.

- [ ] **Step 2: Hand-count one recorded hour**

Choose one busy hour from the recording. Count IN and OUT per door by hand, and count group crossings (two or more together).

- [ ] **Step 3: Compare**

Run: `curl -s http://127.0.0.1:18080/api/doors/today`
Compare the per-door IN and OUT with the hand count for the same hour. Record the difference and the number of group events in the audit notes.

- [ ] **Step 4: Decide**

If the undercount on groups is above what the owner accepts, record that in the notes and stop; do not tune thresholds without a new measurement.

- [ ] **Step 5: Commit the notes**

```bash
git add docs/superpowers/plans/door-audit-notes.md
git commit -m "docs: record door count audit results"
```
