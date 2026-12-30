import numpy as np
from pathlib import Path
from native_worker import save_group_snapshot

def test_group_snapshot_is_written(tmp_path: Path):
    frame = np.zeros((50, 80, 3), dtype=np.uint8)
    p = save_group_snapshot(frame, "door_1", "in", 0.0, 3, tmp_path)
    assert p.exists() and p.parent.name == "groups" and "_door_1_in_3" in p.name
