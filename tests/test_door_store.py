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
