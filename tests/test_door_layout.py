import json
from fastapi.testclient import TestClient
import server

def test_layout_empty_when_file_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DOORS_JSON", tmp_path / "none.json")
    assert TestClient(server.app).get("/api/doors/layout").json() == []

def test_layout_returns_valid_doors_and_skips_broken(monkeypatch, tmp_path):
    f = tmp_path / "doors.json"
    f.write_text(json.dumps([
        {"id": "door_1", "name": "Entrance", "p1": [0.1, 0.2], "p2": [0.3, 0.4], "in_side": -1},
        {"id": "broken", "p1": [0.1]},
    ]))
    monkeypatch.setattr(server, "DOORS_JSON", f)
    out = TestClient(server.app).get("/api/doors/layout").json()
    assert [d["id"] for d in out] == ["door_1"]
    assert out[0]["in_side"] == -1 and out[0]["p2"] == [0.3, 0.4]

def test_layout_empty_for_bad_json(monkeypatch, tmp_path):
    f = tmp_path / "doors.json"
    f.write_text("{not json")
    monkeypatch.setattr(server, "DOORS_JSON", f)
    assert TestClient(server.app).get("/api/doors/layout").json() == []

def test_page_has_door_overlay():
    html = TestClient(server.app).get("/").text
    assert 'id="doorlines"' in html and "/api/doors/layout" in html and "drawDoorLines" in html
