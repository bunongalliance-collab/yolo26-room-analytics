#!/usr/bin/env bash
# Serves the dashboard on macOS, next to the native worker (same database, same files).
# Open http://localhost:18080
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export DB_PATH="${NATIVE_DB_PATH:-/private/var/tmp/yolo26-db/room_analytics.db}"
export SNAPSHOT_DIR="$ROOT/data/snapshots"
export ZONES_FILE="$ROOT/data/zones.json"
cd "$ROOT/web/app"
exec "$ROOT/.venv-native/bin/python" -m uvicorn server:app --host 127.0.0.1 --port 18080
