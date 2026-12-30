import sys
from pathlib import Path

# Let tests import worker modules (door_counter, door_config, door_store, native_worker).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker" / "app"))
