"""Start the native worker or the dashboard on macOS or Windows.

Usage (from the project folder):
    python worker/launch.py worker        # detector + tracker (one copy only)
    python worker/launch.py dashboard     # web view at http://127.0.0.1:18080

Settings come from .env and .env.homography, the same as the shell scripts.
Paths are set here per system, so .env's container paths (/app/...) are ignored.
Set NATIVE_SOURCE or NATIVE_DB_PATH to override the camera or the database location.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_WINDOWS = os.name == "nt"


def read_env_file(path: Path) -> dict:
    values = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def default_db_dir() -> Path:
    if IS_WINDOWS:
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "yolo26-room-analytics" / "db"
    return Path("/private/var/tmp/yolo26-db")


def venv_python() -> Path:
    if IS_WINDOWS:
        return ROOT / ".venv-native" / "Scripts" / "python.exe"
    return ROOT / ".venv-native" / "bin" / "python"


def build_env(mode: str) -> dict:
    env = os.environ.copy()
    env.update(read_env_file(ROOT / ".env"))
    homography = read_env_file(ROOT / ".env.homography")
    for key in ("HOMOGRAPHY_SRC", "HOMOGRAPHY_DST"):
        if key in homography:
            env[key] = homography[key]

    db_path = os.environ.get("NATIVE_DB_PATH") or str(default_db_dir() / "room_analytics.db")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    env["DB_PATH"] = db_path
    env["ZONES_FILE"] = str(ROOT / "data" / "zones.json")
    env["SNAPSHOT_DIR"] = str(ROOT / "data" / "snapshots")
    env["MODEL_PATH"] = str(ROOT / "models" / "yolo26n.pt")
    env["TRACK_MODEL_PATH"] = env["MODEL_PATH"]
    env["CENSUS_MODEL_PATH"] = env["MODEL_PATH"]
    env["YOLO_AUTOINSTALL"] = "false"

    if mode == "worker":
        env["CAMERA_RTSP_URL"] = os.environ.get("NATIVE_SOURCE") or str(ROOT / "data" / "video2.mp4")
        env.setdefault("HEAD_START_SEC", "0.8")
        # YOLO_DEVICE is left empty so the worker picks MPS, CUDA or CPU itself.
        env["YOLO_DEVICE"] = ""
    return env


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"worker", "dashboard"}:
        print(__doc__)
        return 2
    mode = sys.argv[1]
    python = venv_python()
    if not python.exists():
        print(f"Python environment not found at {python}. Follow SETUP.md step 3 first.")
        return 1

    env = build_env(mode)
    if mode == "worker":
        cwd = ROOT / "worker" / "app"
        cmd = [str(python), "native_worker.py"]
    else:
        cwd = ROOT / "web" / "app"
        cmd = [str(python), "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "18080"]

    try:
        return subprocess.call(cmd, cwd=str(cwd), env=env)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
