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
