#!/usr/bin/env bash
# Runs the detector directly on macOS so it can use the M1 GPU (MPS).
# Settings come from .env. Paths are set to this folder, not the container's.
# Homography calibration is read from .env.homography (two lines only).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

set -a
source "$ROOT/.env"
set +a

HOMO_SRC_LINE="$(grep -E '^HOMOGRAPHY_SRC=' "$ROOT/.env.homography" || true)"
HOMO_DST_LINE="$(grep -E '^HOMOGRAPHY_DST=' "$ROOT/.env.homography" || true)"
[ -n "$HOMO_SRC_LINE" ] && export "$HOMO_SRC_LINE"
[ -n "$HOMO_DST_LINE" ] && export "$HOMO_DST_LINE"

export CAMERA_RTSP_URL="${NATIVE_SOURCE:-$ROOT/data/video2.mp4}"
export MODEL_PATH="$ROOT/models/yolo26n.pt"
export TRACK_MODEL_PATH="$ROOT/models/yolo26n.pt"
export CENSUS_MODEL_PATH="$ROOT/models/yolo26n.pt"
export DB_PATH="${NATIVE_DB_PATH:-/private/var/tmp/yolo26-db/room_analytics.db}"
export ZONES_FILE="$ROOT/data/zones.json"
export SNAPSHOT_DIR="$ROOT/data/snapshots"
export YOLO_DEVICE=mps
export HEAD_START_SEC="${HEAD_START_SEC:-0.8}"
export YOLO_AUTOINSTALL=false

cd "$ROOT/worker/app"
exec "$ROOT/.venv-native/bin/python" native_worker.py
