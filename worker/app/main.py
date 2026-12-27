import json
import math
import os
import sqlite3
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

SOURCE = os.getenv("CAMERA_RTSP_URL", "")
TRACK_MODEL_PATH = os.getenv("TRACK_MODEL_PATH", os.getenv("MODEL_PATH", "/app/models/yolo26n.pt"))
CENSUS_MODEL_PATH = os.getenv("CENSUS_MODEL_PATH", TRACK_MODEL_PATH)
CENSUS_REMOTE_URL = os.getenv("CENSUS_REMOTE_URL", "").strip()

TRACKER_CFG = os.getenv("TRACKER_CFG", "botsort.yaml")
CONF = float(os.getenv("CONF_THRESHOLD", "0.28"))
IOU = float(os.getenv("IOU_THRESHOLD", "0.55"))
IMGSZ = int(os.getenv("IMGSZ", os.getenv("YOLO_IMGSZ", "800")))
FRAME_STRIDE = max(1, int(os.getenv("FRAME_STRIDE", "2")))
VIDEO_LOOP_FPS = float(os.getenv("VIDEO_LOOP_FPS", "0"))
# Minimum seconds between picture writes. 0 = every processed frame, so the
# video and the tracks always describe the same frame.
IMG_MIN_INTERVAL = float(os.getenv("IMG_MIN_INTERVAL", "0"))
DEVICE = os.getenv("YOLO_DEVICE", "")

TILE_CROWD = os.getenv("TILE_CROWD", "true").lower() in {"1", "true", "yes", "on"}
CENSUS_EVERY_SEC = max(0.5, float(os.getenv("CENSUS_EVERY_SEC", "4.0")))
CENSUS_TILE_GRID = os.getenv("CENSUS_TILE_GRID", "3x2")
CENSUS_TILE_OVERLAP = float(np.clip(float(os.getenv("CENSUS_TILE_OVERLAP", "0.22")), 0.0, 0.5))
CENSUS_CONF = float(os.getenv("CENSUS_CONF", "0.18"))
CENSUS_IOU = float(os.getenv("CENSUS_IOU", "0.45"))
CENSUS_IMGSZ = int(os.getenv("CENSUS_IMGSZ", "640"))

DB_PATH = os.getenv("DB_PATH", "/app/data/room_analytics.db")
SNAP_DIR = Path(os.getenv("SNAPSHOT_DIR", "/app/data/snapshots"))
SNAP_DIR.mkdir(parents=True, exist_ok=True)
LATEST_JPG = SNAP_DIR / "latest.jpg"
RAW_JPG = SNAP_DIR / "raw.jpg"
DATA_DIR = Path(DB_PATH).parent
TRACKS_JSON = DATA_DIR / "tracks.json"
ZONES_JSON = Path(os.getenv("ZONES_FILE", str(DATA_DIR / "zones.json")))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

GRID_W, GRID_H = 24, 16
HEATMAP = np.zeros((GRID_H, GRID_W), dtype=np.float32)


def parse_points(env_val):
    if not env_val:
        return None
    try:
        pts = json.loads(env_val)
        arr = np.array(pts, dtype=np.float32)
        return arr if arr.shape == (4, 2) else None
    except Exception:
        return None


HOMOGRAPHY = None
src_pts = parse_points(os.getenv("HOMOGRAPHY_SRC", ""))
dst_pts = parse_points(os.getenv("HOMOGRAPHY_DST", ""))
if src_pts is not None and dst_pts is not None:
    HOMOGRAPHY = cv2.getPerspectiveTransform(src_pts, dst_pts)


def parse_grid(spec: str):
    try:
        parts = spec.lower().replace(" ", "").split("x")
        cols = max(1, min(6, int(parts[0])))
        rows = max(1, min(6, int(parts[1])))
        return cols, rows
    except Exception:
        return 3, 2


ZONE_ID_MAX = 64
DEFAULT_ZONES = [
    {"id": "entry", "name": "Entry Zone", "poly": [[0.02, 0.05], [0.28, 0.05], [0.28, 0.45], [0.02, 0.45]]},
    {"id": "floor", "name": "Main Floor", "poly": [[0.30, 0.15], [0.96, 0.15], [0.96, 0.92], [0.30, 0.92]]},
]


def validate_zones(raw):
    """Return a clean zone list (normalised 0..1 polygons), or raise ValueError naming the first problem."""
    if not isinstance(raw, list):
        raise ValueError("zones must be a JSON list")
    out, seen = [], set()
    for i, z in enumerate(raw):
        if not isinstance(z, dict):
            raise ValueError(f"zone {i} is not an object")
        zid = z.get("id")
        if not isinstance(zid, str) or not zid.strip() or len(zid) > ZONE_ID_MAX:
            raise ValueError(f"zone {i} needs a non-empty string id of at most {ZONE_ID_MAX} characters")
        if zid in seen:
            raise ValueError(f"duplicate zone id {zid!r}")
        seen.add(zid)
        poly = z.get("poly")
        if not isinstance(poly, list) or len(poly) < 3:
            raise ValueError(f"zone {zid!r} needs at least 3 points")
        pts = []
        for p in poly:
            if not (isinstance(p, list) and len(p) == 2
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p)):
                raise ValueError(f"zone {zid!r} has a point that is not [x, y]")
            pts.append([min(max(float(p[0]), 0.0), 1.0), min(max(float(p[1]), 0.0), 1.0)])
        out.append({**z, "id": zid, "name": str(z.get("name", zid))[:128], "poly": pts})
    return out


_last_good_zones = None
_zone_error_shown = None


def load_zones():
    """Zones from the zones file. A broken file is never overwritten; the last good zones are kept."""
    global _last_good_zones, _zone_error_shown
    if not ZONES_JSON.exists():
        zones = validate_zones(DEFAULT_ZONES)
        atomic_write_json(ZONES_JSON, zones)
        _last_good_zones = zones
        return zones
    try:
        zones = validate_zones(json.loads(ZONES_JSON.read_text(encoding="utf-8")))
        _last_good_zones = zones
        _zone_error_shown = None
        return zones
    except (OSError, ValueError) as e:
        msg = str(e)
        if msg != _zone_error_shown:
            print(f"[zones] {ZONES_JSON} is invalid, keeping last good zones: {msg}", flush=True)
            _zone_error_shown = msg
        return _last_good_zones or []


def point_in_poly(x, y, poly):
    pts = np.array(poly, dtype=np.float32)
    return cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS occupancy_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            current_count INTEGER NOT NULL,
            peak_count INTEGER NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS zone_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            zone_id TEXT NOT NULL,
            event TEXT NOT NULL,
            dwell_sec REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS track_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            current_count INTEGER NOT NULL,
            peak_count INTEGER NOT NULL,
            tracks_json TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def atomic_write_json(target: Path, payload) -> None:
    """Write JSON so readers never see a partial file. The temp name is unique to this process."""
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, target)


def atomic_write_jpg(target: Path, frame):
    tmp = target.parent / f".{target.stem}.{os.getpid()}.tmp.jpg"
    if cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 82]):
        os.replace(tmp, target)


def resolve_model_path(model_path: str) -> str:
    p = Path(model_path)
    return str(p) if p.exists() else p.name


def nms_boxes_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        ovr = inter / union
        order = order[1:][ovr <= iou_thresh]
    return keep


def run_tiled_census(census_model: YOLO, frame: np.ndarray, device: str):
    """Lane A: Remote LAN offload (if set) or full-frame + overlapping-tile NMS census."""
    if CENSUS_REMOTE_URL:
        try:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                req = urllib.request.Request(
                    CENSUS_REMOTE_URL,
                    data=buf.tobytes(),
                    headers={"Content-Type": "image/jpeg"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                boxes = np.array(data.get("boxes", []), dtype=np.float32).reshape(-1, 4)
                scores = np.array(data.get("scores", []), dtype=np.float32).reshape(-1)
                if len(boxes) > 0:
                    keep = nms_boxes_xyxy(boxes, scores, CENSUS_IOU)
                    return boxes[keep], scores[keep]
                return boxes, scores
        except Exception as exc:
            print(f"Remote census fallback to local tiles: {exc}", flush=True)

    h, w = frame.shape[:2]
    cols, rows = parse_grid(CENSUS_TILE_GRID)
    all_boxes = []
    all_scores = []

    kwargs_base = dict(classes=[0], conf=CENSUS_CONF, iou=IOU, imgsz=CENSUS_IMGSZ, verbose=False)
    if device:
        kwargs_base["device"] = device

    full_res = census_model.predict(frame, **kwargs_base)[0]
    if full_res.boxes is not None and len(full_res.boxes) > 0:
        all_boxes.append(full_res.boxes.xyxy.cpu().numpy())
        all_scores.append(full_res.boxes.conf.cpu().numpy())

    tile_w = w / cols
    tile_h = h / rows
    pad_x = tile_w * CENSUS_TILE_OVERLAP
    pad_y = tile_h * CENSUS_TILE_OVERLAP

    for r in range(rows):
        for c in range(cols):
            x0 = max(0, int(c * tile_w - pad_x))
            y0 = max(0, int(r * tile_h - pad_y))
            x1 = min(w, int((c + 1) * tile_w + pad_x))
            y1 = min(h, int((r + 1) * tile_h + pad_y))
            if x1 - x0 < 32 or y1 - y0 < 32:
                continue
            crop = frame[y0:y1, x0:x1]
            res = census_model.predict(crop, **kwargs_base)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                b = res.boxes.xyxy.cpu().numpy().copy()
                b[:, [0, 2]] += x0
                b[:, [1, 3]] += y0
                all_boxes.append(b)
                all_scores.append(res.boxes.conf.cpu().numpy())

    if not all_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    boxes = np.vstack(all_boxes)
    scores = np.concatenate(all_scores)
    keep = nms_boxes_xyxy(boxes, scores, CENSUS_IOU)
    return boxes[keep], scores[keep]


TRACK_STATE = {}


def extract_tracks(boxes, frame_w, frame_h, zones, now, events_out):
    global HEATMAP
    HEATMAP *= 0.965
    tracks = []
    if boxes is None or len(boxes) == 0:
        return tracks

    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().numpy().tolist() if boxes.id is not None else [None] * len(xyxy)
    confs = boxes.conf.cpu().numpy().tolist() if boxes.conf is not None else [0.0] * len(xyxy)

    for idx, (box, tid, conf) in enumerate(zip(xyxy, ids, confs)):
        track_id = int(tid) if tid is not None else idx + 1
        x1, y1, x2, y2 = [float(v) for v in box]
        foot_x = float(np.clip((x1 + x2) * 0.5, 0.0, frame_w))
        foot_y = float(np.clip(y2, 0.0, frame_h))

        if HOMOGRAPHY is not None:
            pt = np.array([[[foot_x, foot_y]]], dtype=np.float32)
            mapped = cv2.perspectiveTransform(pt, HOMOGRAPHY)[0][0]
            room_x = float(np.clip(mapped[0], 0.0, 1.0))
            room_y = float(np.clip(mapped[1], 0.0, 1.0))
        else:
            room_x = float(np.clip(foot_x / max(frame_w, 1), 0.0, 1.0))
            room_y = float(np.clip(foot_y / max(frame_h, 1), 0.0, 1.0))

        gx = min(int(room_x * GRID_W), GRID_W - 1)
        gy = min(int(room_y * GRID_H), GRID_H - 1)
        HEATMAP[gy, gx] = min(HEATMAP[gy, gx] + 0.35, 1.0)

        active_zone = None
        for z in zones:
            if point_in_poly(room_x, room_y, z.get("poly", [])):
                active_zone = z["id"]
                break

        st = TRACK_STATE.get(track_id)
        if st is None:
            st = {
                "x": room_x, "y": room_y, "vx": 0.0, "vy": 0.0,
                "first_seen": now, "last_seen": now,
                "zone": active_zone, "zone_since": now if active_zone else None,
                "speed": 0.0,
            }
            TRACK_STATE[track_id] = st
            events_out.append((track_id, active_zone or "room", "enter", 0.0))
        else:
            dt = max(now - st["last_seen"], 0.04)
            raw_vx = (room_x - st["x"]) / dt
            raw_vy = (room_y - st["y"]) / dt
            st["vx"] = 0.65 * st["vx"] + 0.35 * raw_vx
            st["vy"] = 0.65 * st["vy"] + 0.35 * raw_vy
            st["speed"] = float(np.hypot(st["vx"], st["vy"]))
            st["x"], st["y"], st["last_seen"] = room_x, room_y, now

            if active_zone != st["zone"]:
                if st["zone"] and st["zone_since"]:
                    events_out.append((track_id, st["zone"], "exit", round(now - st["zone_since"], 2)))
                if active_zone:
                    events_out.append((track_id, active_zone, "enter", 0.0))
                st["zone"] = active_zone
                st["zone_since"] = now if active_zone else None

        dwell = round(now - st["first_seen"], 1)
        zone_dwell = round(now - st["zone_since"], 1) if st["zone_since"] else 0.0
        tracks.append({
            "id": track_id,
            "conf": round(float(conf), 3),
            "x": round(room_x, 4),
            "y": round(room_y, 4),
            "vx": round(st["vx"], 4),
            "vy": round(st["vy"], 4),
            "speed": round(st["speed"], 3),
            "dwell_sec": dwell,
            "zone": active_zone or "unassigned",
            "zone_dwell_sec": zone_dwell,
        })

    stale = [k for k, v in TRACK_STATE.items() if now - v["last_seen"] > 6.0]
    for k in stale:
        st = TRACK_STATE.pop(k)
        events_out.append((k, st["zone"] or "room", "exit", round(now - st["first_seen"], 2)))

    return tracks


class LatestFrameReader:
    """Background reader for live streams that keeps only the newest frame.

    A slow processing loop otherwise reads from OpenCV's decode buffer, which
    holds seconds of old frames, so the picture falls further behind every minute.
    """

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.last_seq_read = 0
        self.last_frame_t = time.time()
        self.failed = False
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.failed = True
                return
            with self.lock:
                self.frame = frame
                self.seq += 1
                self.last_frame_t = time.time()

    def read_latest(self):
        """Newest frame not yet handed out, or None if nothing new has arrived."""
        with self.lock:
            if self.seq == self.last_seq_read:
                return None
            self.last_seq_read = self.seq
            return self.frame

    def stale(self, seconds: float) -> bool:
        return time.time() - self.last_frame_t > seconds

    def stop(self):
        self.running = False


def open_capture(source: str, is_file: bool):
    if not source:
        raise RuntimeError("No video source: set CAMERA_RTSP_URL (a stream URL or a file path)")
    cap = cv2.VideoCapture(source) if is_file else cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video source {'file' if is_file else 'stream'}: check the path or URL")
    return cap


def main():
    conn = init_db()
    resolved_track_model = resolve_model_path(TRACK_MODEL_PATH)
    resolved_census_model = resolve_model_path(CENSUS_MODEL_PATH)
    track_model = YOLO(resolved_track_model)
    census_model = (
        track_model
        if (CENSUS_REMOTE_URL or resolved_census_model == resolved_track_model)
        else YOLO(resolved_census_model)
    )

    zones = load_zones()
    peak_tracks = 0
    peak_census = 0
    last_census_count = 0
    last_census_boxes = np.empty((0, 4), dtype=np.float32)
    last_census_time = 0.0
    last_db_log = 0.0
    last_img_write = 0.0
    last_peak_snap = 0.0
    last_zone_reload = time.time()
    frame_times = []
    frame_idx = 0

    source_path = Path(SOURCE)
    ext = source_path.suffix.lower()
    is_image = ext in IMAGE_EXTS and source_path.exists()
    is_video_file = (not is_image) and (ext in VIDEO_EXTS or source_path.exists())
    mode_name = "image" if is_image else ("file" if is_video_file else "stream")
    print(
        f"Starting source={SOURCE!r} track_model={resolved_track_model!r} "
        f"census_model={CENSUS_REMOTE_URL or resolved_census_model!r} mode={mode_name} "
        f"track_imgsz={IMGSZ} conf={CONF} iou={IOU} stride={FRAME_STRIDE} "
        f"tile_census={TILE_CROWD} grid={CENSUS_TILE_GRID} every={CENSUS_EVERY_SEC}s",
        flush=True,
    )

    cap = None if is_image else open_capture(SOURCE, is_video_file)
    static_frame = cv2.imread(str(source_path)) if is_image else None
    reader = None
    src_fps = 0.0
    if cap is not None and is_video_file:
        fps_prop = cap.get(cv2.CAP_PROP_FPS)
        src_fps = fps_prop if 0 < fps_prop <= 120 else 25.0
    if cap is not None and not is_video_file:
        reader = LatestFrameReader(cap)
    play_t0 = time.perf_counter()

    while True:
        t0 = time.perf_counter()
        if is_image:
            ok, frame = (static_frame is not None), static_frame
            if not ok:
                time.sleep(2)
                static_frame = cv2.imread(str(source_path))
                continue
        elif reader is not None:
            # Live stream: always take the newest frame, never a backlog of old ones.
            if reader.failed or reader.stale(10.0):
                print("Stream dropped, reconnecting in 3s...", flush=True)
                reader.stop()
                cap.release()
                time.sleep(3)
                cap = open_capture(SOURCE, False)
                reader = LatestFrameReader(cap)
                continue
            frame = reader.read_latest()
            if frame is None:
                time.sleep(0.005)
                continue
            ok = True
        else:
            # Video file: keep playback on the wall clock. If processing is slower
            # than the source, skip ahead so the picture never falls behind real time.
            if src_fps > 0:
                due = int((time.perf_counter() - play_t0) * src_fps)
                while frame_idx + 1 < due:
                    if not cap.grab():
                        break
                    frame_idx += 1
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    cap.release()
                    cap = open_capture(SOURCE, True)
                    ok, frame = cap.read()
                if ok:
                    track_model.predictor = None
                    TRACK_STATE.clear()
                    frame_idx = 0
                    play_t0 = time.perf_counter()
                    continue
                time.sleep(1)
                continue

        frame_idx += 1
        if is_video_file and FRAME_STRIDE > 1 and (frame_idx % FRAME_STRIDE) != 0:
            continue

        frame_h, frame_w = frame.shape[:2]

        # Lane B: Fast live tracking
        track_kwargs = dict(
            persist=not is_image,
            tracker=TRACKER_CFG,
            classes=[0],
            conf=CONF,
            iou=IOU,
            imgsz=IMGSZ,
            verbose=False,
        )
        if DEVICE:
            track_kwargs["device"] = DEVICE

        results = track_model.track(frame, **track_kwargs)
        now = time.time()

        # Lane A: Throttled tiled census pass
        if TILE_CROWD and (now - last_census_time >= CENSUS_EVERY_SEC):
            c_boxes, _ = run_tiled_census(census_model, frame, DEVICE)
            last_census_boxes = c_boxes
            last_census_count = int(len(c_boxes))
            last_census_time = now
            for b in c_boxes:
                cx = float(np.clip((b[0] + b[2]) * 0.5 / max(frame_w, 1), 0.0, 0.999))
                cy = float(np.clip(b[3] / max(frame_h, 1), 0.0, 0.999))
                HEATMAP[min(int(cy * GRID_H), GRID_H - 1), min(int(cx * GRID_W), GRID_W - 1)] = min(
                    HEATMAP[min(int(cy * GRID_H), GRID_H - 1), min(int(cx * GRID_W), GRID_W - 1)] + 0.12,
                    1.0,
                )
        elif not TILE_CROWD:
            last_census_count = len(results[0].boxes) if results[0].boxes is not None else 0

        if now - last_zone_reload > 5.0:
            zones = load_zones()
            last_zone_reload = now

        events = []
        tracks = extract_tracks(results[0].boxes, frame_w, frame_h, zones, now, events)
        track_count = len(tracks)
        est_count = max(track_count, last_census_count) if TILE_CROWD else track_count

        ts_now = datetime.now().isoformat(timespec="seconds")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        frame_times.append(dt_ms)
        if len(frame_times) > 30:
            frame_times.pop(0)
        fps = round(1000.0 / max(sum(frame_times) / len(frame_times), 1.0), 1)

        zone_counts = {z["id"]: 0 for z in zones}
        for tr in tracks:
            if tr["zone"] in zone_counts:
                zone_counts[tr["zone"]] += 1

        if track_count > peak_tracks:
            peak_tracks = track_count
        if est_count > peak_census:
            peak_census = est_count
            if now - last_peak_snap >= 10.0:
                vis = frame.copy()
                for b in last_census_boxes:
                    x1, y1, x2, y2 = [int(v) for v in b]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (78, 205, 196), 1)
                cv2.imwrite(str(SNAP_DIR / f"peak_{peak_census}_{int(now)}.jpg"), vis)
                last_peak_snap = now

        payload = {
            "ts": ts_now,
            "current": est_count,
            "tracks_count": track_count,
            "census_count": last_census_count,
            "peak": peak_census,
            "peak_tracks": peak_tracks,
            "fps": fps,
            "aspect": round(frame_w / max(frame_h, 1), 4),
            "mode": mode_name,
            "model": resolved_track_model,
            "census_model": CENSUS_REMOTE_URL or resolved_census_model,
            "calibrated": HOMOGRAPHY is not None,
            "zones": zones,
            "zone_counts": zone_counts,
            "heatmap": np.round(HEATMAP, 2).tolist(),
            "tracks": tracks,
        }
        if events:
            conn.executemany(
                "INSERT INTO zone_events (ts, track_id, zone_id, event, dwell_sec) VALUES (?, ?, ?, ?, ?)",
                [(ts_now, tid, zid, ev, dw) for tid, zid, ev, dw in events],
            )
            conn.commit()

        if now - last_img_write >= IMG_MIN_INTERVAL:
            atomic_write_jpg(RAW_JPG, frame)
            vis = results[0].plot()
            if TILE_CROWD and len(last_census_boxes) > 0:
                for b in last_census_boxes:
                    x1, y1, x2, y2 = [int(v) for v in b]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (78, 205, 196), 1)
                cv2.putText(
                    vis,
                    f"Census(tiled): {last_census_count} | Tracks: {track_count}",
                    (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (78, 205, 196),
                    2,
                )
            atomic_write_jpg(LATEST_JPG, vis)
            last_img_write = now

        # Written after the pictures, so a dashboard reading tracks.json sees
        # the picture of the same frame, not an older one.
        atomic_write_json(TRACKS_JSON, payload)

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

        if is_image:
            time.sleep(0.5)
        elif is_video_file and VIDEO_LOOP_FPS > 0:
            target_dt = 1.0 / VIDEO_LOOP_FPS
            elapsed = time.perf_counter() - t0
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
        if is_video_file and src_fps > 0:
            # Do not run ahead of the source clock when processing is fast.
            ahead = (frame_idx - 1) / src_fps - (time.perf_counter() - play_t0)
            if ahead > 0:
                time.sleep(min(ahead, 0.5))


if __name__ == "__main__":
    main()
