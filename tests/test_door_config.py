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
