import json
import sqlite3
import pytest
from fastapi.testclient import TestClient
from door_config import load_doors
from door_counter import CrossingEvent
from door_store import init_door_table, DoorEventWriter
import server

BASE = {"id": "door_1", "name": "Entrance", "p1": [0, 0.5], "p2": [1, 0.5], "in_side": 1}

def _load(tmp_path, items):
    f = tmp_path / "doors.json"
    f.write_text(json.dumps(items))
    return load_doors(f, last_good=["sentinel"])

@pytest.mark.parametrize("change", [
    {"id": "<script>"},
    {"id": ""},
    {"id": "x" * 65},
    {"name": "n" * 129},
    {"p1": [0, 2]},
    {"p1": [True, 0.5]},
    {"p1": [0.5, 0.5], "p2": [0.5, 0.5]},
    {"in_side": True},
    {"in_side": 2},
])
def test_invalid_door_entry_rejected(tmp_path, change):
    # A bad entry makes the whole file invalid, so the last good doors are kept.
    assert _load(tmp_path, [dict(BASE, **change)]) == ["sentinel"]

def test_duplicate_door_ids_rejected(tmp_path):
    assert _load(tmp_path, [BASE, dict(BASE)]) == ["sentinel"]

def test_not_a_list_rejected(tmp_path):
    f = tmp_path / "doors.json"
    f.write_text(json.dumps({"id": "door_1"}))
    assert load_doors(f, last_good=[]) == []

def test_writer_with_no_events_does_nothing(tmp_path):
    db = str(tmp_path / "t.db")
    conn = sqlite3.connect(db); init_door_table(conn); conn.close()
    DoorEventWriter(db).write([])
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM door_events").fetchone()[0] == 0

def test_pending_events_cleared_after_successful_retry(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    conn = sqlite3.connect(db); init_door_table(conn); conn.close()
    w = DoorEventWriter(db)
    real = sqlite3.connect
    state = {"fail": True}
    def flaky(*a, **k):
        if state["fail"]:
            raise sqlite3.OperationalError("locked")
        return real(*a, **k)
    monkeypatch.setattr(sqlite3, "connect", flaky)
    w.write([CrossingEvent("door_1", "in", 1, 1.0, 1)])
    state["fail"] = False
    w.write([])
    w.write([])
    assert real(db).execute("SELECT COUNT(*) FROM door_events").fetchone()[0] == 1

def test_api_zero_when_database_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DB_PATH", str(tmp_path / "absent.db"))
    client = TestClient(server.app)
    today = client.get("/api/doors/today").json()
    assert today["building"] == {"in": 0, "out": 0} and today["doors"] == []
    days = client.get("/api/doors/daily?days=3").json()["days"]
    assert len(days) == 3 and all(d["in"] == 0 and d["out"] == 0 for d in days)

def test_api_503_when_table_missing(monkeypatch, tmp_path):
    db = tmp_path / "no_table.db"
    sqlite3.connect(db).close()
    monkeypatch.setattr(server, "DB_PATH", str(db))
    client = TestClient(server.app)
    assert client.get("/api/doors/today").status_code == 503
    assert client.get("/api/doors/daily").status_code == 503

def test_daily_days_is_clamped(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DB_PATH", str(tmp_path / "absent.db"))
    client = TestClient(server.app)
    assert len(client.get("/api/doors/daily?days=0").json()["days"]) == 1
    assert len(client.get("/api/doors/daily?days=999").json()["days"]) == 60

def test_daily_counts_match_stored_events(monkeypatch, tmp_path):
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db); init_door_table(conn)
    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")
    conn.executemany(
        "INSERT INTO door_events(ts, local_date, door_id, direction, track_id, group_size) VALUES (?,?,?,?,?,?)",
        [(1, today, "door_1", "in", 1, 1), (2, today, "door_1", "in", 2, 1), (3, today, "door_1", "out", 3, 1)])
    conn.commit(); conn.close()
    monkeypatch.setattr(server, "DB_PATH", str(db))
    client = TestClient(server.app)
    day = client.get("/api/doors/daily?days=1").json()["days"][0]
    assert (day["in"], day["out"]) == (2, 1)

def test_dashboard_page_has_door_panel():
    html = TestClient(server.app).get("/").text
    assert 'id="doors-box"' in html and 'id="doors-days"' in html
    assert "/api/doors/today" in html and "/api/doors/daily" in html

def test_totals_include_group_crossings(tmp_path):
    db = tmp_path / "g.db"
    conn = sqlite3.connect(db); init_door_table(conn)
    conn.executemany(
        "INSERT INTO door_events(ts, local_date, door_id, direction, track_id, group_size) VALUES (?,?,?,?,?,?)",
        [(1, "2026-12-30", "door_1", "in", 1, 2), (2, "2026-12-30", "door_1", "in", 2, 2),
         (3, "2026-12-30", "door_1", "out", 3, 1)])
    conn.commit()
    assert server.door_totals(conn, "2026-12-30")["group_events"] == 2
