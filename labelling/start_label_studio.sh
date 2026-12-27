#!/bin/bash
# Serves the labelling frames from this project folder only.
export LABEL_STUDIO_BASE_DATA_DIR="$HOME/.label-studio-data"
export LOCAL_FILES_SERVING_ENABLED=true
export LOCAL_FILES_DOCUMENT_ROOT="/Users/TomAdmin/yolo26-room-analytics"
exec "$HOME/label-studio-env/bin/label-studio" start --port 8089 --no-browser
