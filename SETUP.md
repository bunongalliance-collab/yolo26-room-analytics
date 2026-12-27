# Setup: room analytics on a new Mac

This runs natively (no Docker). The detector uses the Mac GPU (Apple Silicon), so an
Apple Silicon Mac is strongly recommended. An Intel Mac works but is much slower.

## 1. Stop everything on the old machine

Stop the worker and dashboard before copying, so the database is not being written:

```bash
pkill -f native_worker.py; pkill -f run_native.sh; pkill -f "uvicorn server:app"; pkill -f run_dashboard_native.sh
```

## 2. Copy the files

Copy these, for example with a USB drive (use exFAT or APFS):

| Copy | From | Notes |
|---|---|---|
| Project folder | `~/yolo26-room-analytics` | Everything except `.venv-native/` |
| Database (optional) | `/private/var/tmp/yolo26-db/` | Keeps dashboard history. Skip to start fresh |
| `.env` | inside the project | Contains camera settings. Keep it private |

Do not copy `data/room_analytics.db*` or `data/*.corrupt*` from the old copy. The
database lives in `/private/var/tmp/yolo26-db/`.

On the new machine, put the project in your home folder and the database here:

```bash
cp -R "/Volumes/USB_DRIVE/yolo26-room-analytics" ~/
mkdir -p /private/var/tmp && cp -R "/Volumes/USB_DRIVE/yolo26-db" /private/var/tmp/
```

## 3. Install Python and the packages

```bash
brew install python@3.11
cd ~/yolo26-room-analytics
python3.11 -m venv .venv-native
.venv-native/bin/pip install torch==2.16.0 torchvision==0.29.2 ultralytics==8.4.253 \
    opencv-python-headless==5.1.0.95 numpy lap fastapi "uvicorn[standard]"
```

The versions above are the ones this setup has been tested with.

## 4. Check the settings

- **`.env`**: check `CAMERA_RTSP_URL`. Set it to your camera's stream URL, or leave it as
  the video file (`data/video2.mp4`) to test.
- **`models/yolo26n.pt`**: the detector weights. Keep them in `models/`.
- **`.env.homography`**: camera calibration for the floor map. It only matches the camera
  position it was made for.
- **`data/zones.json`**: your zones. Copied with the project.
- **Database location**: `/private/var/tmp/yolo26-db/room_analytics.db` by default. To use
  another location, set `NATIVE_DB_PATH` before starting.

## 5. Run

Open two terminals in the project folder.

```bash
cd ~/yolo26-room-analytics
worker/run_native.sh              # terminal 1: detector
```

```bash
cd ~/yolo26-room-analytics
worker/run_dashboard_native.sh    # terminal 2: dashboard
```

Open **http://127.0.0.1:18080** in a browser.

Start the worker before the dashboard. Only one worker can run at a time. If you see
"Another native worker is already running", stop the other one first.

## 6. Labelling (optional)

Used only to score the detector against hand labels. Not needed to run the system.

```bash
python3.11 -m venv ~/label-studio-env
~/label-studio-env/bin/pip install label-studio "sentry-sdk<2"
cd ~/yolo26-room-analytics
labelling/start_label_studio.sh   # then open http://localhost:8089
```

See [labelling/README.md](labelling/README.md) for the steps.

## Troubleshooting

- **Video stops or the page shows "waiting"**: check that the worker terminal shows no
  errors. The worker restarts itself after an error and prints the reason.
- **Dashboard history is empty**: the database path differs from the worker's. Both
  scripts must use the same `NATIVE_DB_PATH`.
- **"database disk image is malformed"**: the database was written by two processes, or
  copied while running. Stop everything, move the damaged files aside, and start again.
  Do not share the database folder with another machine or a VM while it runs.
