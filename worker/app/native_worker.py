"""Native macOS worker: smooth video on one thread, detection on another.

- FrameSource plays the source at its real frame rate and publishes every frame
  for the dashboard's video stream. It never waits for YOLO.
- The detection loop always takes the newest frame. Each result is stored as a
  packet stamped with the time of its frame.
- The dashboard draws the 3D view HEAD_START seconds behind the video and
  interpolates between packets, so the 3D stays smooth even when detection is slower.

Run it with worker/run_native.sh, which uses the Mac GPU through MPS.
Detection helpers (tracking, census, zones, DB) are reused from main.py.
"""
import json
import os
import sqlite3
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import main as core
from person_tracker import PersonTracker, remove_duplicates
from door_counter import DoorCounter
from door_config import load_doors
from door_store import DoorEventWriter, init_door_table

DOORS_FILE = Path(os.getenv("DOORS_FILE", str(Path(__file__).resolve().parents[2] / "data" / "doors.json")))
DOOR_RELOAD_SEC = 10.0

HEAD_START = float(os.getenv("HEAD_START_SEC", "0.8"))
DISPLAY_MAX_W = int(os.getenv("DISPLAY_MAX_W", "960"))
DISPLAY_JPEG_Q = int(os.getenv("DISPLAY_JPEG_Q", "80"))
HISTORY_SEC = 3.0
CENSUS_INTERVAL = float(os.getenv("CENSUS_INTERVAL_SEC", "1.0"))  # seconds between tiled census passes
def pick_device():
    """Use the GPU the machine has: Apple MPS on a Mac, CUDA on an NVIDIA PC, otherwise CPU."""
    if core.DEVICE:
        return core.DEVICE
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


DEVICE = pick_device()
DISPLAY_JPG = core.SNAP_DIR / "display.jpg"


def replace_with_retry(src, dst, attempts=10, delay=0.02) -> bool:
    """os.replace that survives Windows sharing errors (a reader holding the file open).

    Returns False after the last attempt instead of raising, so the video thread keeps running.
    """
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return True
        except PermissionError:
            if i == attempts - 1:
                break
            time.sleep(delay)
    print(f"[display] could not replace {dst.name}, skipping this frame")
    return False


def write_jpg_atomic(target, frame, quality=82):
    """Write a JPEG so readers never see a partial file; temp name is unique to this process."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return
    tmp = target.parent / f".{target.stem}.{os.getpid()}.tmp"
    tmp.write_bytes(buf.tobytes())
    replace_with_retry(tmp, target)


def write_display(frame):
    """Write the current video frame (small JPEG) for the dashboard's video stream."""
    h, w = frame.shape[:2]
    if w > DISPLAY_MAX_W:
        frame = cv2.resize(frame, (DISPLAY_MAX_W, int(h * DISPLAY_MAX_W / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, DISPLAY_JPEG_Q])
    if not ok:
        return
    data = buf.tobytes()
    for target in (DISPLAY_JPG, core.RAW_JPG):
        tmp = target.parent / f".{target.stem}.{os.getpid()}.tmp"
        tmp.write_bytes(data)
        replace_with_retry(tmp, target)


ACTIVE_SOURCES = []  # every running FrameSource, so a restart can stop them all


class FrameSource(threading.Thread):
    """Reads the source on its own thread and keeps only the newest frame."""

    def __init__(self, source, is_file):
        super().__init__(daemon=True)
        self.is_file = is_file
        self.cap = core.open_capture(source, is_file)
        ACTIVE_SOURCES.append(self)
        fps = self.cap.get(cv2.CAP_PROP_FPS) if is_file else 0.0
        self.fps = fps if 0 < fps <= 120 else 25.0
        self.lock = threading.Lock()
        self.seq = 0
        self.epoch = 0  # goes up each time a file restarts from the beginning
        self.pts = 0.0
        self.frame = None
        self.failed = False
        self.read_fails = 0
        self.running = True
        self.last_t = time.time()

    def publish(self, frame, pts):
        with self.lock:
            self.frame = frame
            self.pts = pts
            self.seq += 1
            self.last_t = time.time()
        write_display(frame)

    def newer_than(self, seq):
        with self.lock:
            if self.frame is None or self.seq == seq:
                return None
            return self.seq, self.epoch, self.pts, self.frame

    def stale(self, seconds):
        return time.time() - self.last_t > seconds

    def stop(self):
        self.running = False
        if self in ACTIVE_SOURCES:
            ACTIVE_SOURCES.remove(self)

    def run(self):
        # The capture is released here, on the thread that reads it, never from another thread.
        try:
            if self.is_file:
                self._run_file()
            else:
                self._run_stream()
        finally:
            self.cap.release()

    def _run_file(self):
        period = 1.0 / self.fps
        anchor = time.time()  # wall-clock time of frame 0 of this pass
        idx = 0
        while self.running:
            # Wall-clock playback: skip frames we are already late for, so the video
            # never falls behind real time even when the source is slow to decode.
            due = int((time.time() - anchor) * self.fps)
            while idx < due - 1:
                if not self.cap.grab():
                    break
                idx += 1
            ok, frame = self.cap.read()
            if not ok:
                # End of file: rewind and start another pass. If several reads in a row fail,
                # the file is unreadable, so report it instead of spinning.
                self.read_fails += 1
                if self.read_fails > 3:
                    self.failed = True
                    return
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                anchor = time.time()
                idx = 0
                with self.lock:
                    self.epoch += 1
                time.sleep(0.05)
                continue
            self.read_fails = 0
            self.publish(frame, anchor + idx * period)
            idx += 1
            wait = anchor + idx * period - time.time()
            if wait > 0:
                time.sleep(wait)

    def _run_stream(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.failed = True
                return
            self.publish(frame, time.time())


class Detections:
    """Detections in the shape extract_tracks() expects (xyxy, conf, id)."""

    def __init__(self, xyxy, conf, ids):
        self.xyxy = torch.as_tensor(xyxy, dtype=torch.float32)
        self.conf = torch.as_tensor(conf, dtype=torch.float32)
        self.id = torch.as_tensor(np.array(ids, dtype=np.int64))
        self._n = len(xyxy)

    def __len__(self):
        return self._n


def add_census_heat(boxes, frame_w, frame_h):
    for b in boxes:
        cx = float(np.clip((b[0] + b[2]) * 0.5 / max(frame_w, 1), 0.0, 0.999))
        cy = float(np.clip(b[3] / max(frame_h, 1), 0.0, 0.999))
        gy = min(int(cy * core.GRID_H), core.GRID_H - 1)
        gx = min(int(cx * core.GRID_W), core.GRID_W - 1)
        core.HEATMAP[gy, gx] = min(core.HEATMAP[gy, gx] + 0.12, 1.0)


def foot_points(xyxy, det_ids, frame_w, frame_h):
    """Each tracked person's foot point (bottom centre of the box), normalised to 0 to 1."""
    points = {}
    for box, tid in zip(xyxy, det_ids):
        if tid is None:
            continue
        x = ((float(box[0]) + float(box[2])) * 0.5) / max(frame_w, 1)
        y = float(box[3]) / max(frame_h, 1)
        points[int(tid)] = (x, y)
    return points


def save_group_snapshot(frame, door_id, direction, ts, group_size, snap_dir):
    """Save one picture of a group crossing so it can be checked against a hand count."""
    groups = Path(snap_dir) / "groups"
    groups.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(ts).strftime("%Y%m%d-%H%M%S")
    target = groups / f"{stamp}_{door_id}_{direction}_{group_size}.jpg"
    write_jpg_atomic(target, frame, quality=85)
    return target


def process_door_frame(counter, writer, tracks, ts, frame=None, snap_dir=None):
    """Feed one frame's foot points to the door counter, store crossings, and audit groups."""
    events = counter.update(tracks, ts)
    if events:
        writer.write(events)
    if frame is not None and snap_dir is not None:
        saved = set()
        for e in events:
            key = (e.door_id, e.direction)
            if e.group_size >= 2 and key not in saved:
                save_group_snapshot(frame, e.door_id, e.direction, e.ts, e.group_size, snap_dir)
                saved.add(key)


def acquire_single_worker_lock():
    """Only one worker may write the database. A second copy would corrupt it, so refuse to start."""
    lock_path = core.DATA_DIR / "worker.lock"
    handle = open(lock_path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"Another native worker is already running (lock {lock_path}). Stop it first.")
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle  # keep a reference so the lock is held for the life of the process


def main():
    """Run the worker, restarting it after unexpected errors so one bad frame or source never stops the room view."""
    _lock = acquire_single_worker_lock()
    while True:
        try:
            run_worker()
            return
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep the process alive; the error is printed with its traceback
            print(f"[worker] stopped by error, restarting in 3s: {e!r}", flush=True)
            traceback.print_exc()
            for src in list(ACTIVE_SOURCES):
                src.stop()
            time.sleep(3)


def run_worker():
    conn = core.init_db()
    track_path = core.resolve_model_path(core.TRACK_MODEL_PATH)
    census_path = core.resolve_model_path(core.CENSUS_MODEL_PATH)
    track_model = YOLO(track_path)
    census_model = track_model if census_path == track_path else YOLO(census_path)
    zones = core.load_zones()
    init_door_table(conn)
    doors = load_doors(DOORS_FILE, last_good=[])
    door_counter = DoorCounter(doors)
    door_writer = DoorEventWriter(core.DB_PATH)
    last_door_reload = -1e9

    is_file = Path(core.SOURCE).exists()
    mode_name = "file" if is_file else "stream"
    print(
        f"Native worker source={core.SOURCE!r} model={track_path!r} device={DEVICE} "
        f"mode={mode_name} head_start={HEAD_START}s conf={core.CONF} census_conf={core.CENSUS_CONF} "
        f"imgsz={core.IMGSZ} tiles={core.TILE_CROWD}",
        flush=True,
    )

    src = FrameSource(core.SOURCE, is_file)
    src.start()

    history = deque()
    assigner = PersonTracker()
    frame_times = deque(maxlen=30)
    seq = 0
    epoch = src.epoch
    peak_tracks = 0
    peak_census = 0
    last_census_count = 0
    last_census_boxes = np.empty((0, 4), dtype=np.float32)
    last_census_time = -1e9  # so the first frame runs a census straight away
    last_db_log = 0.0
    last_peak_snap = 0.0
    last_zone_reload = time.time()

    while True:
        if src.failed or (not is_file and src.stale(10.0)):
            print("Stream dropped, reconnecting in 3s...", flush=True)
            src.stop()
            time.sleep(3)
            src = FrameSource(core.SOURCE, is_file)
            src.start()
            seq = 0
            epoch = src.epoch
            history.clear()
            assigner.reset()
            track_model.predictor = None
            core.TRACK_STATE.clear()
            continue

        item = src.newer_than(seq)
        if item is None:
            time.sleep(0.002)
            continue
        seq, cur_epoch, pts, frame = item
        if cur_epoch != epoch:
            epoch = cur_epoch
            track_model.predictor = None
            core.TRACK_STATE.clear()
            assigner.reset()
            history.clear()

        t0 = time.perf_counter()
        frame_h, frame_w = frame.shape[:2]
        # Tracking: one full-frame pass on every frame (about 25 ms on the GPU). At this rate the
        # same person is matched between frames far more reliably than with the slower tiled pass.
        results = track_model.predict(
            frame,
            classes=[0],
            conf=core.CONF,
            iou=core.IOU,
            imgsz=core.IMGSZ,
            verbose=False,
            device=DEVICE,
        )
        boxes_np = results[0].boxes
        if boxes_np is not None and len(boxes_np):
            xyxy = boxes_np.xyxy.cpu().numpy()
            conf_np = boxes_np.conf.cpu().numpy()
        else:
            xyxy = np.empty((0, 4), dtype=np.float32)
            conf_np = np.empty((0,), dtype=np.float32)
        xyxy, conf_np = remove_duplicates(xyxy, conf_np)
        det_ids = assigner.assign(xyxy, conf_np, (frame_h, frame_w), pts)
        dets = Detections(xyxy, conf_np, det_ids)
        now = time.time()

        # Door counting: IN/OUT crossings of the two door lines. Config is reloaded every 10 s;
        # a bad file keeps the last good doors, and the counter is rebuilt only when they change.
        if now - last_door_reload > DOOR_RELOAD_SEC:
            new_doors = load_doors(DOORS_FILE, last_good=doors)
            if new_doors != doors:
                doors = new_doors
                door_counter = DoorCounter(doors)
            last_door_reload = now
        process_door_frame(
            door_counter, door_writer, foot_points(xyxy, det_ids, frame_w, frame_h), now,
            frame=frame, snap_dir=core.SNAP_DIR,
        )

        # Census: tiled pass every CENSUS_INTERVAL seconds. It finds small and distant people,
        # so it feeds the census count and the heatmap; it does not change the tracks.
        if core.TILE_CROWD and now - last_census_time >= CENSUS_INTERVAL:
            c_xyxy, _c_conf = core.run_tiled_census(census_model, frame, DEVICE)
            last_census_boxes = np.asarray(c_xyxy, dtype=np.float32).reshape(-1, 4)
            last_census_count = len(last_census_boxes)
            add_census_heat(last_census_boxes, frame_w, frame_h)
            last_census_time = now
        elif not core.TILE_CROWD:
            last_census_boxes = xyxy
            last_census_count = len(xyxy)

        if now - last_zone_reload > 5.0:
            zones = core.load_zones()
            last_zone_reload = now

        events = []
        tracks = core.extract_tracks(dets, frame_w, frame_h, zones, pts, events)
        track_count = len(tracks)
        est_count = track_count

        ts_now = datetime.now().isoformat(timespec="seconds")
        frame_times.append((time.perf_counter() - t0) * 1000.0)
        fps = round(1000.0 / max(sum(frame_times) / len(frame_times), 1.0), 1)

        zone_counts = {z["id"]: 0 for z in zones}
        for tr in tracks:
            if tr["zone"] in zone_counts:
                zone_counts[tr["zone"]] += 1

        peak_tracks = max(peak_tracks, track_count)
        if est_count > peak_census:
            peak_census = est_count
            if now - last_peak_snap >= 10.0:
                vis = frame.copy()
                for b in last_census_boxes:
                    x1, y1, x2, y2 = [int(v) for v in b]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (78, 205, 196), 1)
                cv2.imwrite(str(core.SNAP_DIR / f"peak_{peak_census}_{int(now)}.jpg"), vis)
                last_peak_snap = now

        # Packet stamped with the frame's own time: the dashboard shows it later, in step with the video.
        history.append({"t": round(pts, 3), "cur": est_count, "tracks": tracks})
        while history and pts - history[0]["t"] > HISTORY_SEC:
            history.popleft()

        # Annotated frame for the snapshot/tile views, then the tracks.
        vis = frame.copy()
        for (x1, y1, x2, y2), cf, tid in zip(xyxy, conf_np, det_ids):
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (78, 205, 196), 2)
            cv2.putText(vis, f"#{tid} {cf:.2f}", (int(x1), max(int(y1) - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (78, 205, 196), 1)
        cv2.putText(vis, f"Detections: {len(xyxy)} | Tracks: {track_count}", (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (78, 205, 196), 2)
        write_jpg_atomic(core.LATEST_JPG, vis)

        payload = {
            "ts": ts_now,
            "head_start": HEAD_START,
            "current": est_count,
            "tracks_count": track_count,
            "census_count": last_census_count,
            "peak": peak_census,
            "peak_tracks": peak_tracks,
            "fps": fps,
            "aspect": round(frame_w / max(frame_h, 1), 4),
            "mode": mode_name,
            "model": track_path,
            "census_model": census_path,
            "calibrated": core.HOMOGRAPHY is not None,
            "zones": zones,
            "zone_counts": zone_counts,
            "heatmap": np.round(core.HEATMAP, 2).tolist(),
            "tracks": tracks,
            "history": list(history),
        }
        core.atomic_write_json(core.TRACKS_JSON, payload)

        # A database problem must not stop detection; it is reported and the write is skipped.
        try:
            if events:
                conn.executemany(
                    "INSERT INTO zone_events (ts, track_id, zone_id, event, dwell_sec) VALUES (?, ?, ?, ?, ?)",
                    [(ts_now, tid, zid, ev, dw) for tid, zid, ev, dw in events],
                )
                conn.commit()

            if now - last_db_log >= 2.0:
                conn.execute(
                    "INSERT INTO occupancy_log (ts, current_count, peak_count) VALUES (?, ?, ?)",
                    (ts_now, est_count, peak_census),
                )
                conn.execute(
                    "INSERT INTO track_history (ts, current_count, peak_count, tracks_json) VALUES (?, ?, ?, ?)",
                    (ts_now, est_count, peak_census, json.dumps(tracks)),
                )
                conn.execute(
                    "DELETE FROM track_history WHERE id NOT IN (SELECT id FROM track_history ORDER BY id DESC LIMIT 1200)"
                )
                conn.commit()
                last_db_log = now
        except sqlite3.Error as e:
            conn.rollback()
            print(f"[db] write skipped: {e}", flush=True)
            last_db_log = now


if __name__ == "__main__":
    main()
