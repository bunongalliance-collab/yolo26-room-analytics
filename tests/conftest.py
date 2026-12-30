import os
import sys
import tempfile
from pathlib import Path

# Let tests import worker modules (door_counter, door_config, door_store, native_worker).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker" / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web" / "app"))

# The worker's config module creates its folders at import time. Point every path at a
# temporary folder so importing it in tests never touches /app or real data.
_tmp = Path(tempfile.mkdtemp(prefix="yolo26-tests-"))
os.environ.setdefault("DB_PATH", str(_tmp / "room_analytics.db"))
os.environ.setdefault("SNAPSHOT_DIR", str(_tmp / "snapshots"))
os.environ.setdefault("ZONES_FILE", str(_tmp / "zones.json"))
os.environ.setdefault("CAMERA_RTSP_URL", str(_tmp / "none.mp4"))
os.environ.setdefault("TRACK_MODEL_PATH", str(_tmp / "none.pt"))
os.environ.setdefault("CENSUS_MODEL_PATH", str(_tmp / "none.pt"))
