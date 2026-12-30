import sqlite3
import numpy as np
from door_counter import Door, DoorCounter
from door_store import init_door_table, DoorEventWriter
from native_worker import process_door_frame, foot_points

def test_frame_writes_one_in_event(tmp_path):
    db = str(tmp_path / "t.db")
    conn = sqlite3.connect(db); init_door_table(conn); conn.close()
    door = Door("door_1", "Entrance", (0.0, 0.5), (1.0, 0.5), 1)
    counter, writer = DoorCounter([door]), DoorEventWriter(db)
    process_door_frame(counter, writer, {1: (0.5, 0.40)}, ts=0.0)
    process_door_frame(counter, writer, {1: (0.5, 0.60)}, ts=0.1)
    assert sqlite3.connect(db).execute("SELECT direction FROM door_events").fetchall() == [("in",)]

def test_foot_point_is_bottom_centre_normalised():
    xyxy = np.array([[100.0, 200.0, 300.0, 600.0]], dtype=np.float32)
    pts = foot_points(xyxy, [7], frame_w=1000, frame_h=1000)
    assert pts == {7: (0.2, 0.6)}
