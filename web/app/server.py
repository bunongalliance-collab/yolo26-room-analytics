import asyncio
import contextlib
import csv
import io
import json
import math
import os
import sqlite3
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

DB_PATH = os.getenv("DB_PATH", "/app/data/room_analytics.db")
SNAP_DIR = Path(os.getenv("SNAPSHOT_DIR", "/app/data/snapshots"))
DATA_DIR = Path(DB_PATH).parent
TRACKS_JSON = DATA_DIR / "tracks.json"
ZONES_JSON = Path(os.getenv("ZONES_FILE", str(DATA_DIR / "zones.json")))
DOORS_JSON = Path(os.getenv("DOORS_FILE", str(Path(__file__).resolve().parents[2] / "data" / "doors.json")))
ALERT_CAP = int(os.getenv("ALERT_CAPACITY", "0"))
ZONE_ID_MAX = 64
EMPTY_TRACKS = {"ts": "", "current": 0, "tracks_count": 0, "census_count": 0, "peak": 0, "fps": 0, "aspect": 1.6667, "calibrated": False, "zones": [], "zone_counts": {}, "heatmap": [], "tracks": []}
app = FastAPI()
_last_good_tracks = None


def validate_zones(raw):
    """Same rules as the worker: normalised 0..1 polygons with unique ids. Raises ValueError with the first problem."""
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


@contextlib.contextmanager
def read_only_db():
    """Read-only connection that is always closed, even when a query fails."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
    try:
        yield conn
    finally:
        conn.close()


def db_unavailable(e):
    print(f"[db] read failed: {e}", flush=True)
    return JSONResponse({"error": "database unavailable, try again shortly"}, status_code=503)


def read_tracks_payload():
    """Latest tracks. If the file is unreadable (for example mid-write on a slow disk) the last good copy is served."""
    global _last_good_tracks
    if not TRACKS_JSON.exists():
        return dict(EMPTY_TRACKS)
    try:
        data = json.loads(TRACKS_JSON.read_text(encoding="utf-8"))
        _last_good_tracks = data
    except (OSError, ValueError) as e:
        print(f"[tracks] could not read {TRACKS_JSON}: {e}", flush=True)
        data = dict(_last_good_tracks) if _last_good_tracks else dict(EMPTY_TRACKS)
    data["alert"] = bool(ALERT_CAP > 0 and data.get("current", 0) >= ALERT_CAP)
    data["alert_capacity"] = ALERT_CAP
    return data


@app.get("/api/stats")
def stats():
    if not Path(DB_PATH).exists():
        return {"current": 0, "peak": 0, "ts": "Waiting for worker...", "history": [], "events": []}
    try:
        with read_only_db() as conn:
            row = conn.execute("SELECT ts, current_count, peak_count FROM occupancy_log ORDER BY id DESC LIMIT 1").fetchone()
            history = conn.execute("SELECT ts, current_count FROM occupancy_log ORDER BY id DESC LIMIT 60").fetchall()
            events = conn.execute("SELECT ts, track_id, zone_id, event, dwell_sec FROM zone_events ORDER BY id DESC LIMIT 25").fetchall()
    except sqlite3.Error as e:
        return db_unavailable(e)
    return {
        "ts": row[0] if row else "",
        "current": row[1] if row else 0,
        "peak": row[2] if row else 0,
        "history": [{"ts": r[0], "count": r[1]} for r in reversed(history)],
        "events": [{"ts": r[0], "track_id": r[1], "zone_id": r[2], "event": r[3], "dwell_sec": r[4]} for r in events],
    }


@app.get("/api/replay")
def replay(limit: int = 180):
    limit = max(1, min(limit, 600))
    if not Path(DB_PATH).exists():
        return {"frames": []}
    try:
        with read_only_db() as conn:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(track_history)").fetchall()]
            if "tracks_json" not in cols:
                return {"frames": []}
            rows = conn.execute(
                "SELECT id, ts, current_count, peak_count, tracks_json FROM track_history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    except sqlite3.Error as e:
        return db_unavailable(e)
    frames = []
    for r in reversed(rows):
        try:
            tr = json.loads(r[4])
        except Exception:
            tr = []
        frames.append({"id": r[0], "ts": r[1], "current": r[2], "peak": r[3], "tracks": tr})
    return {"frames": frames}


@app.get("/api/snapshots")
def snapshots():
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted([p.name for p in SNAP_DIR.glob("peak_*.jpg")], reverse=True)[:20]
    return {"snapshots": files}


def door_totals(conn, date=None):
    """IN and OUT counts per door and for the building, for one local date (today if None)."""
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    rows = conn.execute(
        "SELECT door_id, direction, COUNT(*) FROM door_events WHERE local_date = ? "
        "GROUP BY door_id, direction ORDER BY door_id",
        (date,),
    ).fetchall()
    doors = {}
    building = {"in": 0, "out": 0}
    for door_id, direction, n in rows:
        d = doors.setdefault(door_id, {"door_id": door_id, "in": 0, "out": 0})
        d[direction] += n
        building[direction] += n
    return {"date": date, "doors": list(doors.values()), "building": building}


@app.get("/api/doors/layout")
def doors_layout():
    """Door lines for the live-video overlay. Empty list if the file is missing or unreadable."""
    try:
        raw = json.loads(DOORS_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for d in raw if isinstance(raw, list) else []:
        try:
            p1, p2 = d["p1"], d["p2"]
            out.append({"id": str(d["id"]), "name": str(d.get("name", d["id"])),
                        "p1": [float(p1[0]), float(p1[1])], "p2": [float(p2[0]), float(p2[1])],
                        "in_side": int(d.get("in_side", 1))})
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return out


@app.get("/api/doors/today")
def doors_today():
    if not Path(DB_PATH).exists():
        return {"date": datetime.now().strftime("%Y-%m-%d"), "doors": [], "building": {"in": 0, "out": 0}}
    try:
        with read_only_db() as conn:
            return door_totals(conn, None)
    except sqlite3.Error as e:
        return db_unavailable(e)


@app.get("/api/doors/daily")
def doors_daily(days: int = 7):
    days = max(1, min(60, days))
    today = datetime.now().date()
    dates = [(today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
    if not Path(DB_PATH).exists():
        return {"days": [{"date": d, "in": 0, "out": 0} for d in dates]}
    try:
        with read_only_db() as conn:
            rows = conn.execute(
                "SELECT local_date, direction, COUNT(*) FROM door_events WHERE local_date >= ? "
                "GROUP BY local_date, direction",
                (dates[0],),
            ).fetchall()
    except sqlite3.Error as e:
        return db_unavailable(e)
    counts = {d: {"in": 0, "out": 0} for d in dates}
    for day, direction, n in rows:
        if day in counts:
            counts[day][direction] += n
    return {"days": [{"date": d, "in": counts[d]["in"], "out": counts[d]["out"]} for d in dates]}


@app.get("/api/tracks")
def tracks():
    return JSONResponse(read_tracks_payload())


@app.get("/api/zones")
def get_zones():
    if not ZONES_JSON.exists():
        return JSONResponse([])
    try:
        return JSONResponse(validate_zones(json.loads(ZONES_JSON.read_text(encoding="utf-8"))))
    except (OSError, ValueError) as e:
        return JSONResponse({"ok": False, "error": f"zones file is invalid: {e}"}, status_code=500)


@app.post("/api/zones")
async def save_zones(request: Request):
    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse({"ok": False, "error": "Body must be valid JSON"}, status_code=400)
    try:
        zones = validate_zones(payload)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    ZONES_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = ZONES_JSON.parent / f".{ZONES_JSON.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(zones, indent=2), encoding="utf-8")
    os.replace(tmp, ZONES_JSON)
    return JSONResponse({"ok": True, "count": len(zones)})


@app.get("/api/export.csv")
def export_csv():
    if not Path(DB_PATH).exists():
        return StreamingResponse(io.StringIO("ts,current_count,peak_count\n"), media_type="text/csv")
    try:
        with read_only_db() as conn:
            rows = conn.execute("SELECT ts, current_count, peak_count FROM occupancy_log ORDER BY id DESC LIMIT 5000").fetchall()
    except sqlite3.Error as e:
        return db_unavailable(e)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["ts", "current_count", "peak_count"])
    w.writerows(rows)
    buf.seek(0)
    return StreamingResponse(buf, media_type="text/csv", headers={"Content-Disposition": "attachment; filename=occupancy_log.csv"})


@app.websocket("/ws/tracks")
async def ws_tracks(ws: WebSocket):
    await ws.accept()
    last_sent = ""
    try:
        while True:
            payload = read_tracks_payload()
            raw = json.dumps(payload)
            if raw != last_sent:
                await ws.send_text(raw)
                last_sent = raw
            await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        return
    except Exception:
        # The browser went away mid-send, or something unexpected happened: close this one socket only.
        traceback.print_exc()
        with contextlib.suppress(Exception):
            await ws.close()


@app.get("/latest.jpg")
def latest():
    p = SNAP_DIR / "latest.jpg"
    return FileResponse(p) if p.exists() else HTMLResponse("No frame yet", status_code=404)


@app.get("/raw.jpg")
def raw_frame():
    p = SNAP_DIR / "raw.jpg"
    fallback = SNAP_DIR / "latest.jpg"
    target = p if p.exists() else fallback
    return FileResponse(target) if target.exists() else HTMLResponse("No frame yet", status_code=404)


@app.get("/snapshots/{name}")
def snapshot_file(name: str):
    safe = Path(name).name
    p = SNAP_DIR / safe
    if not p.exists() or not safe.startswith("peak_") or p.suffix.lower() != ".jpg":
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(p)


DISPLAY_JPG = SNAP_DIR / "display.jpg"


async def mjpeg_frames(request: Request):
    """Yield each new video frame as it is written. Stops as soon as the viewer disconnects."""
    last = None
    while True:
        if await request.is_disconnected():
            return
        try:
            st = DISPLAY_JPG.stat()
            key = (st.st_mtime_ns, st.st_size)
            if key != last:
                data = DISPLAY_JPG.read_bytes()
                last = key
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                continue
        except OSError:
            pass  # frame not written yet, or being replaced: try again shortly
        await asyncio.sleep(0.008)


@app.get("/video.mjpeg")
def video_mjpeg(request: Request):
    return StreamingResponse(mjpeg_frames(request), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Spatial Twin — Review & Demo Studio</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0c0f12; color: #eceff2; }
    header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 16px; border-bottom: 1px solid #222830; background: #14181d; }
    .kpi { display: flex; gap: 14px; align-items: center; font-size: 0.92rem; font-weight: 600; }
    .kpi .alert { color: #ff6b6b; }
    .bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    button, a.btn { background: #20262d; color: #eceff2; border: 1px solid #323b45; padding: 6px 11px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 0.84rem; text-decoration: none; }
    button.active { background: #2f6f4e; border-color: #49a274; color: #fff; }
    .layout { display: grid; grid-template-columns: 1fr 310px; gap: 12px; max-width: 1460px; margin: 12px auto; padding: 0 14px; }
    @media (max-width: 1020px) { .layout { grid-template-columns: 1fr; } }
    .panel { display: none; position: relative; }
    .panel.active { display: block; }
    canvas.stage, img.feed { width: 100%; height: 70vh; display: block; background: #0a0d10; border: 1px solid #222830; border-radius: 8px; touch-action: none; }
    img.feed { object-fit: contain; }
    .feedwrap { position: relative; width: 100%; height: 70vh; }
    .feedwrap img.feed { height: 100%; }
    canvas.doorlines { position: absolute; left: 0; top: 0; width: 100%; height: 100%; pointer-events: none; }
    .scrub { margin-top: 8px; display: flex; gap: 10px; align-items: center; background: #14181d; border: 1px solid #222830; border-radius: 8px; padding: 8px 12px; font-size: 0.82rem; }
    .scrub input[type=range] { flex: 1; }
    .hud { position: absolute; bottom: 10px; left: 12px; font-size: 0.78rem; color: #c4ced8; background: rgba(12,15,18,0.78); padding: 4px 10px; border-radius: 5px; pointer-events: none; }
    aside { display: flex; flex-direction: column; gap: 10px; }
    .card { background: #14181d; border: 1px solid #222830; border-radius: 8px; padding: 12px; }
    .card h3 { margin: 0 0 8px; font-size: 0.84rem; text-transform: uppercase; letter-spacing: 0.05em; color: #9aa6b2; }
    .spark { width: 100%; height: 60px; display: block; }
    .events { max-height: 190px; overflow-y: auto; font-size: 0.78rem; display: flex; flex-direction: column; gap: 5px; }
    .ev { padding: 5px 7px; border-radius: 5px; background: #0d1013; border: 1px solid #1e242b; }
    .kv { font-size: 0.82rem; color: #cfd8e0; line-height: 1.5; }
    .snap-list { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
    .snap-list img { width: 82px; height: 48px; object-fit: cover; border-radius: 4px; border: 1px solid #323b45; cursor: pointer; }
  </style>
</head>
<body>
  <header>
    <div class="kpi">
      <span id="k-cur">Count: 0</span>
      <span id="k-trk">3D Tracks: 0</span>
      <span id="k-peak">Peak: 0</span>
      <span id="k-fps">FPS: 0</span>
      <span id="k-mode">Transport: WS</span>
    </div>
    <div class="bar">
      <button class="active" data-tab="twin3d">3D Digital Twin</button>
      <button data-tab="floor2d">2D Floor + Heat</button>
      <button data-tab="live">Live Video</button>
      <button id="cam-preset" type="button">Cam: Overview</button>
      <button id="toggle-heat" type="button">Heat: Off</button>
      <button id="toggle-floor" type="button">Floor: Grid</button>
      <a class="btn" href="/api/export.csv">CSV</a>
    </div>
  </header>

  <div class="layout">
    <section>
      <div class="panel active" id="panel-twin3d">
        <canvas class="stage" id="canvas3d"></canvas>
        <div class="hud">Drag orbit · Scroll zoom · Click walker to inspect · Dual-lane Census + Dead-reckoned 3D</div>
      </div>
      <div class="panel" id="panel-floor2d">
        <canvas class="stage" id="canvas2d"></canvas>
      </div>
      <div class="panel" id="panel-live">
        <div class="feedwrap">
          <img class="feed" id="feed" src="/video.mjpeg" alt="Live video" />
          <canvas class="doorlines" id="doorlines"></canvas>
        </div>
      </div>

      <div class="scrub">
        <button id="replay-toggle" type="button">Live</button>
        <button id="replay-load" type="button">Load History</button>
        <input id="scrub-slider" type="range" min="0" max="0" value="0" />
        <span id="scrub-label">Live stream</span>
      </div>
    </section>

    <aside>
      <div class="card">
        <h3>Selected Track</h3>
        <div class="kv" id="inspector">Click a walker in 3D or 2D.</div>
      </div>
      <div class="card">
        <h3>Zones & Occupancy</h3>
        <div class="kv" id="zones-box">Waiting for data...</div>
      </div>
      <div class="card">
        <h3>Doors Today (IN / OUT)</h3>
        <div class="kv" id="doors-box">Waiting for data...</div>
        <div class="kv" id="doors-days"></div>
      </div>
      <div class="card">
        <h3>Occupancy Trend</h3>
        <canvas class="spark" id="spark"></canvas>
      </div>
      <div class="card">
        <h3>Peak Demo Snapshots</h3>
        <div class="snap-list" id="snap-list"></div>
      </div>
      <div class="card">
        <h3>Recent Zone Events</h3>
        <div class="events" id="events-box"></div>
      </div>
    </aside>
  </div>

  <script type="module">
    const MAX_TRAIL = 48;
    const MAX_ACTORS = 128;
    const actors = new Map();
    let pendingPayload = null;
    let latestPayload = { tracks: [], zones: [], zone_counts: {}, heatmap: [], fps: 0, current: 0, tracks_count: 0, peak: 0 };
    let replayFrames = [];
    let replayMode = false;
    let selectedId = null;
    let activeTab = 'twin3d';
    let showHeat = false;
    let showVideoFloor = false;
    let camMode = 0;
    const camLabels = ['Cam: Overview', 'Cam: Overhead', 'Cam: Follow'];

    document.querySelectorAll('header [data-tab]').forEach(btn => {
      btn.addEventListener('click', () => {
        activeTab = btn.dataset.tab;
        document.querySelectorAll('header [data-tab]').forEach(b => b.classList.toggle('active', b === btn));
        ['twin3d', 'floor2d', 'live'].forEach(k => document.getElementById('panel-' + k).classList.toggle('active', k === activeTab));
        resizeAll();
      });
    });

    const camBtn = document.getElementById('cam-preset');
    camBtn.addEventListener('click', () => { camMode = (camMode + 1) % camLabels.length; camBtn.textContent = camLabels[camMode]; });

    const heatBtn = document.getElementById('toggle-heat');
    heatBtn.addEventListener('click', () => { showHeat = !showHeat; heatBtn.textContent = showHeat ? 'Heat: On' : 'Heat: Off'; heatBtn.classList.toggle('active', showHeat); });

    let floorImgReady = false, floorBitmap = null, floorTexDirty = false, floorFetching = false;
    const floorBtn = document.getElementById('toggle-floor');
    floorBtn.addEventListener('click', () => {
      showVideoFloor = !showVideoFloor;
      floorBtn.textContent = showVideoFloor ? 'Floor: Video' : 'Floor: Grid';
      floorBtn.classList.toggle('active', showVideoFloor);
      if (showVideoFloor) refreshFloorMedia();
      applyFloorMode();
    });

    async function refreshFloorMedia() {
      if (floorFetching) return;
      floorFetching = true;
      try {
        const res = await fetch('/raw.jpg?t=' + Date.now(), { cache: 'no-store' });
        if (!res.ok) return;
        const blob = await res.blob();
        if (typeof createImageBitmap === 'function') {
          const bmp = await createImageBitmap(blob);
          if (floorBitmap && floorBitmap.close) floorBitmap.close();
          floorBitmap = bmp;
          floorImgReady = true;
          if (showVideoFloor) floorTexDirty = true;
        }
      } catch (_) {} finally { floorFetching = false; }
    }

    const slider = document.getElementById('scrub-slider');
    const scrubLabel = document.getElementById('scrub-label');
    const replayToggle = document.getElementById('replay-toggle');

    document.getElementById('replay-load').addEventListener('click', async () => {
      const r = await fetch('/api/replay?limit=240', { cache: 'no-store' });
      const d = await r.json();
      replayFrames = d.frames || [];
      slider.max = Math.max(replayFrames.length - 1, 0);
      slider.value = slider.max;
      if (replayFrames.length) {
        replayMode = true;
        replayToggle.textContent = 'Replay';
        replayToggle.classList.add('active');
        applyReplayFrame(Number(slider.value));
      }
    });

    replayToggle.addEventListener('click', () => {
      replayMode = !replayMode;
      replayToggle.textContent = replayMode ? 'Replay' : 'Live';
      replayToggle.classList.toggle('active', replayMode);
      if (!replayMode) { scrubLabel.textContent = 'Live stream'; feedSnapshot = null; document.getElementById('feed').src = '/video.mjpeg'; }
      else if (replayFrames.length) applyReplayFrame(Number(slider.value));
    });

    slider.addEventListener('input', () => {
      if (!replayFrames.length) return;
      replayMode = true;
      replayToggle.textContent = 'Replay';
      replayToggle.classList.add('active');
      applyReplayFrame(Number(slider.value));
    });

    function applyReplayFrame(idx) {
      const f = replayFrames[idx];
      if (!f) return;
      actors.clear();
      scrubLabel.textContent = `${f.ts} (${idx + 1}/${replayFrames.length})`;
      pendingPayload = { ...latestPayload, ts: f.ts, current: f.current, peak: f.peak, tracks: f.tracks || [] };
      consumePendingPayload(performance.now());
    }

    function consumePendingPayload(now) {
      if (!pendingPayload) return;
      const data = pendingPayload;
      pendingPayload = null;
      latestPayload = data;

      for (const t of (data.tracks || [])) {
        let a = actors.get(t.id);
        if (!a) {
          a = {
            ...t,
            px: t.x, py: t.y,
            errX: 0, errY: 0,
            yaw: Math.atan2(t.vx || 0, t.vy || 0.001),
            gait: (t.id * 1.17) % (Math.PI * 2),
            trail: [{ x: t.x, y: t.y }],
            lastPacketMs: now,
            lastSeenMs: now,
          };
          actors.set(t.id, a);
        } else {
          const curX = a.px + a.errX;
          const curY = a.py + a.errY;
          a.errX = Math.max(-0.18, Math.min(0.18, curX - t.x));
          a.errY = Math.max(-0.18, Math.min(0.18, curY - t.y));
          a.px = t.x;
          a.py = t.y;
          const spd = t.speed ?? Math.hypot(t.vx || 0, t.vy || 0);
          a.vx = spd < 0.015 ? 0 : (t.vx ?? 0);
          a.vy = spd < 0.015 ? 0 : (t.vy ?? 0);
          a.speed = spd < 0.015 ? 0 : spd;
          a.conf = t.conf;
          a.zone = t.zone;
          a.zone_dwell_sec = t.zone_dwell_sec;
          a.dwell_sec = t.dwell_sec;
          a.lastPacketMs = now;
          a.lastSeenMs = now;
          if (a.speed > 0.03) {
            const targetYaw = Math.atan2(a.vx, a.vy);
            let diff = targetYaw - a.yaw;
            while (diff > Math.PI) diff -= Math.PI * 2;
            while (diff < -Math.PI) diff += Math.PI * 2;
            a.yaw += diff * 0.35;
          }
        }
      }

      const curEl = document.getElementById('k-cur');
      curEl.textContent = `Count: ${data.current ?? 0}`;
      curEl.classList.toggle('alert', Boolean(data.alert));
      document.getElementById('k-trk').textContent = `3D Tracks: ${data.tracks_count ?? (data.tracks?.length ?? 0)}`;
      document.getElementById('k-peak').textContent = `Peak: ${data.peak ?? 0}`;
      document.getElementById('k-fps').textContent = `FPS: ${data.fps ?? 0}`;
      const zEntries = Object.entries(data.zone_counts || {});
      document.getElementById('zones-box').innerHTML = zEntries.length ? zEntries.map(([k, v]) => `${k}: <b>${v}</b>`).join('<br>') : 'No zones';
      updateInspector();
    }

    // ---- Live 3D: drawn headStart seconds behind the video, interpolated between packets.
    let headStart = 0.6;
    const packetBuf = [];

    function applyMeta(data) {
      const curEl = document.getElementById('k-cur');
      curEl.textContent = `Count: ${data.current ?? 0}`;
      curEl.classList.toggle('alert', Boolean(data.alert));
      document.getElementById('k-trk').textContent = `3D Tracks: ${data.tracks_count ?? (data.tracks?.length ?? 0)}`;
      document.getElementById('k-peak').textContent = `Peak: ${data.peak ?? 0}`;
      document.getElementById('k-fps').textContent = `FPS: ${data.fps ?? 0}`;
      const zEntries = Object.entries(data.zone_counts || {});
      document.getElementById('zones-box').innerHTML = zEntries.length ? zEntries.map(([k, v]) => `${k}: <b>${v}</b>`).join('<br>') : 'No zones';
      updateInspector();
    }

    function ingestTracks(d) {
      if (replayMode || !d) return;
      latestPayload = d;
      if (d.head_start != null) headStart = d.head_start;
      for (const p of (d.history || [])) {
        if (!packetBuf.length || p.t > packetBuf[packetBuf.length - 1].t) packetBuf.push(p);
      }
      const cutoff = Date.now() / 1000 - headStart - 3;
      while (packetBuf.length && packetBuf[0].t < cutoff) packetBuf.shift();
      applyMeta(d);
    }

    function sampleTracksAt(T) {
      const n = packetBuf.length;
      if (!n) return [];
      if (T <= packetBuf[0].t) return packetBuf[0].tracks;
      if (T >= packetBuf[n - 1].t) return packetBuf[n - 1].tracks;
      let i = 0;
      while (i < n - 2 && packetBuf[i + 1].t < T) i++;
      const p0 = packetBuf[i], p1 = packetBuf[i + 1];
      const k = (T - p0.t) / Math.max(p1.t - p0.t, 1e-3);
      const next = new Map(p1.tracks.map(t => [t.id, t]));
      const out = [];
      for (const a of p0.tracks) {
        const b = next.get(a.id);
        if (!b) { out.push(a); continue; }
        next.delete(a.id);
        out.push({ ...b,
          x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k,
          vx: a.vx + (b.vx - a.vx) * k, vy: a.vy + (b.vy - a.vy) * k,
          speed: a.speed + (b.speed - a.speed) * k });
      }
      for (const b of next.values()) out.push(b);
      return out;
    }

    function liveSync(renderT, now) {
      const seen = new Set();
      for (const t of sampleTracksAt(renderT)) {
        seen.add(t.id);
        let a = actors.get(t.id);
        if (!a) {
          a = { id: t.id, trail: [{ x: t.x, y: t.y }], yaw: Math.atan2(t.vx || 0, t.vy || 0.001),
                gait: (t.id * 1.17) % (Math.PI * 2), px: t.x, py: t.y, errX: 0, errY: 0 };
          actors.set(t.id, a);
        }
        const spd = t.speed ?? Math.hypot(t.vx || 0, t.vy || 0);
        a.px = t.x; a.py = t.y; a.errX = 0; a.errY = 0;
        a.vx = spd < 0.015 ? 0 : (t.vx ?? 0);
        a.vy = spd < 0.015 ? 0 : (t.vy ?? 0);
        a.speed = spd < 0.015 ? 0 : spd;
        a.conf = t.conf; a.zone = t.zone; a.zone_dwell_sec = t.zone_dwell_sec; a.dwell_sec = t.dwell_sec;
        a.lastSeenMs = now;
        if (a.speed > 0.03) {
          let diff = Math.atan2(a.vx, a.vy) - a.yaw;
          while (diff > Math.PI) diff -= Math.PI * 2;
          while (diff < -Math.PI) diff += Math.PI * 2;
          a.yaw += diff * 0.35;
        }
      }
      for (const [id, a] of actors) {
        if (!seen.has(id) && now - (a.lastSeenMs ?? 0) > 400) {
          actors.delete(id);
          const tr = trails.get(id);
          if (tr && threeReady) { scene.remove(tr.line); tr.geom.dispose(); trails.delete(id); }
        }
      }
    }

    function updateInspector() {
      const el = document.getElementById('inspector');
      if (selectedId == null) { el.textContent = 'Click a walker in 3D or 2D.'; return; }
      const a = actors.get(selectedId);
      if (!a) { el.textContent = `Track #${selectedId} exited.`; return; }
      el.innerHTML = `ID: <b>#${a.id}</b> · Conf: ${a.conf}<br>Zone: <b>${a.zone}</b> (${a.zone_dwell_sec}s)<br>Dwell: ${a.dwell_sec}s · Speed: ${a.speed}`;
    }

    async function pollMeta() {
      try {
        const [sRes, pRes] = await Promise.all([fetch('/api/stats', { cache: 'no-store' }), fetch('/api/snapshots', { cache: 'no-store' })]);
        const d = await sRes.json();
        const p = await pRes.json();
        drawSpark(d.history || []);
        document.getElementById('events-box').innerHTML = (d.events || []).slice(0, 12).map(e =>
          `<div class="ev">#${e.track_id} <b>${e.event}</b> ${e.zone_id} (${e.dwell_sec}s) · ${e.ts.slice(11)}</div>`
        ).join('');
        const esc = (v) => String(v).replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
        try {
          const [tRes, dRes] = await Promise.all([fetch('/api/doors/today', { cache: 'no-store' }), fetch('/api/doors/daily?days=7', { cache: 'no-store' })]);
          if (tRes.ok) {
            const t = await tRes.json();
            const rows = (t.doors || []).map(d => `<div class="ev">${esc(d.door_id)} &nbsp; IN <b>${d.in}</b> &nbsp; OUT <b>${d.out}</b></div>`).join('');
            document.getElementById('doors-box').innerHTML =
              `<div class="ev"><b>Building</b> &nbsp; IN <b>${t.building.in}</b> &nbsp; OUT <b>${t.building.out}</b></div>` + (rows || '<div class="ev">No door events yet.</div>');
          }
          if (dRes.ok) {
            const dd = await dRes.json();
            document.getElementById('doors-days').innerHTML = (dd.days || []).map(d =>
              `<div class="ev">${esc(d.date)} &nbsp; IN <b>${d.in}</b> &nbsp; OUT <b>${d.out}</b></div>`).join('');
          }
        } catch (_) {}
        const snapBox = document.getElementById('snap-list');
        snapBox.innerHTML = '';
        for (const name of (p.snapshots || []).slice(0, 6)) {
          const im = document.createElement('img');
          im.src = `/snapshots/${name}`;
          im.title = name;
          im.addEventListener('click', () => {
            feedSnapshot = name;
            document.getElementById('feed').src = `/snapshots/${name}`;
            document.querySelector('[data-tab=live]').click();
          });
          snapBox.appendChild(im);
        }
      } catch (_) {}
    }

    function connectWS() {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${proto}://${location.host}/ws/tracks`);
      ws.onmessage = (ev) => {
        document.getElementById('k-mode').textContent = 'Transport: WS';
        if (!replayMode) ingestTracks(JSON.parse(ev.data));
      };
      ws.onclose = () => {
        document.getElementById('k-mode').textContent = 'Transport: Poll';
        setTimeout(connectWS, 1500);
      };
    }

    setInterval(async () => {
      if (!replayMode && document.getElementById('k-mode').textContent === 'Transport: Poll') {
        try { ingestTracks(await (await fetch('/api/tracks', { cache: 'no-store' })).json()); } catch (_) {}
      }
    }, 150);

    // Live video is a continuous MJPEG stream from the worker (see /video.mjpeg).
    let feedSnapshot = null;
    setInterval(() => {
      if (activeTab === 'floor2d' || showVideoFloor) refreshFloorMedia();
    }, 150);

    // Door lines drawn over the live video, placed in the same 0-1 frame coordinates the worker uses.
    let doorLayout = [];
    async function pollDoorLayout() {
      try { doorLayout = await (await fetch('/api/doors/layout', { cache: 'no-store' })).json(); } catch (_) {}
    }
    function drawDoorLines() {
      const img = document.getElementById('feed');
      const cv = document.getElementById('doorlines');
      if (!img || !cv) return;
      const w = img.clientWidth, h = img.clientHeight;
      if (cv.width !== w) cv.width = w;
      if (cv.height !== h) cv.height = h;
      const ctx = cv.getContext('2d');
      ctx.clearRect(0, 0, w, h);
      // object-fit: contain leaves bars; map 0-1 onto the picture itself, not the box.
      const nw = img.naturalWidth || w, nh = img.naturalHeight || h;
      const s = Math.min(w / nw, h / nh);
      const ox = (w - nw * s) / 2, oy = (h - nh * s) / 2;
      const P = (p) => [ox + p[0] * nw * s, oy + p[1] * nh * s];
      for (const d of doorLayout) {
        const a = P(d.p1), b = P(d.p2);
        ctx.strokeStyle = '#ff3b30'; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        // Arrow on the IN side: it points where people walking in are heading.
        const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
        const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy) || 1;
        let nx = -dy / len, ny = dx / len;
        if (d.in_side === -1) { nx = -nx; ny = -ny; }
        ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(mx + nx * 28, my + ny * 28); ctx.stroke();
        ctx.fillStyle = '#ff3b30'; ctx.font = 'bold 14px sans-serif';
        ctx.fillText(d.name, mx + 6, my - 8);
      }
    }
    pollDoorLayout();
    setInterval(pollDoorLayout, 10000);
    setInterval(drawDoorLines, 200);
    document.getElementById('feed').addEventListener('load', drawDoorLines);
    pollMeta();
    setInterval(pollMeta, 3000);
    connectWS();

    const sp = document.getElementById('spark');
    const sctx = sp.getContext('2d');
    function drawSpark(hist) {
      sp.width = sp.clientWidth || 280; sp.height = 60;
      sctx.clearRect(0, 0, sp.width, sp.height);
      if (hist.length < 2) return;
      const maxV = Math.max(...hist.map(h => h.count), 1);
      sctx.strokeStyle = '#4ecdc4'; sctx.lineWidth = 2; sctx.beginPath();
      hist.forEach((h, i) => {
        const x = (i / (hist.length - 1)) * (sp.width - 6) + 3;
        const y = sp.height - (h.count / maxV) * (sp.height - 10) - 5;
        i ? sctx.lineTo(x, y) : sctx.moveTo(x, y);
      });
      sctx.stroke();
    }

    const c2d = document.getElementById('canvas2d');
    const ctx2d = c2d.getContext('2d');
    let last2DRect = { rx: 0, ry: 0, rw: 1, rh: 1 };

    function draw2D() {
      const w = c2d.width, h = c2d.height;
      ctx2d.clearRect(0, 0, w, h);
      const pad = 20, aspect = latestPayload.aspect || 1.66;
      const r = Math.min((w - pad * 2) / aspect, h - pad * 2);
      const rw = r * aspect, rh = r, rx = (w - rw) * 0.5, ry = (h - rh) * 0.5;
      last2DRect = { rx, ry, rw, rh };
      if (floorImgReady && floorBitmap) {
        ctx2d.drawImage(floorBitmap, rx, ry, rw, rh);
        ctx2d.fillStyle = 'rgba(10,13,16,0.32)';
        ctx2d.fillRect(rx, ry, rw, rh);
      }
      ctx2d.strokeStyle = '#384654'; ctx2d.lineWidth = 2; ctx2d.strokeRect(rx, ry, rw, rh);

      if (showHeat && latestPayload.heatmap?.length) {
        const hm = latestPayload.heatmap, rows = hm.length, cols = hm[0].length;
        for (let gy = 0; gy < rows; gy++) for (let gx = 0; gx < cols; gx++) {
          const v = hm[gy][gx];
          if (v <= 0.04) continue;
          ctx2d.fillStyle = `rgba(255, 94, 58, ${Math.min(v * 0.55, 0.55)})`;
          ctx2d.fillRect(rx + (gx / cols) * rw, ry + (gy / rows) * rh, rw / cols, rh / rows);
        }
      }
      for (const z of (latestPayload.zones || [])) {
        if (!z.poly?.length) continue;
        ctx2d.strokeStyle = 'rgba(78,205,196,0.75)'; ctx2d.lineWidth = 1.5; ctx2d.beginPath();
        z.poly.forEach(([px, py], i) => { const x = rx + px * rw, y = ry + py * rh; i ? ctx2d.lineTo(x, y) : ctx2d.moveTo(x, y); });
        ctx2d.closePath(); ctx2d.stroke();
      }
      for (const a of actors.values()) {
        const rxp = a.px + a.errX, ryp = a.py + a.errY;
        if (a.trail.length > 1) {
          ctx2d.strokeStyle = '#4ecdc4'; ctx2d.lineWidth = 2.5; ctx2d.beginPath();
          a.trail.forEach((p, i) => { const x = rx + p.x * rw, y = ry + p.y * rh; i ? ctx2d.lineTo(x, y) : ctx2d.moveTo(x, y); });
          ctx2d.stroke();
        }
        const px = rx + rxp * rw, py = ry + ryp * rh;
        ctx2d.fillStyle = a.id === selectedId ? '#fff' : '#f4a261';
        ctx2d.beginPath(); ctx2d.arc(px, py, 9, 0, Math.PI * 2); ctx2d.fill();
        ctx2d.fillStyle = '#fff'; ctx2d.font = 'bold 12px system-ui'; ctx2d.fillText(`#${a.id}`, px + 12, py + 4);
      }
    }

    c2d.addEventListener('click', (e) => {
      const rect = c2d.getBoundingClientRect();
      const sx = (e.clientX - rect.left) * (c2d.width / Math.max(rect.width, 1));
      const sy = (e.clientY - rect.top) * (c2d.height / Math.max(rect.height, 1));
      const { rx, ry, rw, rh } = last2DRect;
      let bestId = null, bestDist = 22;
      for (const a of actors.values()) {
        const px = rx + (a.px + a.errX) * rw;
        const py = ry + (a.py + a.errY) * rh;
        const d = Math.hypot(sx - px, sy - py);
        if (d < bestDist) { bestDist = d; bestId = a.id; }
      }
      selectedId = bestId;
      updateInspector();
    });

    const c3d = document.getElementById('canvas3d');
    const ROOM_W = 12, ROOM_D = 7.2, WALL_H = 2.6;
    let THREE = null, threeReady = false, scene, camera, renderer, floorMat, floorTex, gridHelper, raycaster, pointer;
    let torsoMesh, headMesh, armLMesh, armRMesh, legLMesh, legRMesh, ringMesh;
    const trails = new Map();
    const instanceTrackIds = [];
    const paletteHex = [0xf4a261, 0x4ecdc4, 0xe76f51, 0x2a9d8f, 0xe9c46a, 0x74b9ff];
    let theta = 0.35, phi = 0.9, radius = 13.5, dragging = false, moved = false, lx = 0, ly = 0, lastFrameMs = performance.now();

    c3d.addEventListener('pointerdown', (e) => { dragging = true; moved = false; lx = e.clientX; ly = e.clientY; c3d.setPointerCapture(e.pointerId); });
    c3d.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const dx = e.clientX - lx, dy = e.clientY - ly;
      if (Math.hypot(dx, dy) > 4) moved = true;
      theta -= dx * 0.007; phi = Math.max(0.18, Math.min(1.45, phi - dy * 0.007));
      lx = e.clientX; ly = e.clientY;
    });
    c3d.addEventListener('pointerup', (e) => {
      dragging = false;
      if (!moved && threeReady && torsoMesh) {
        const rect = c3d.getBoundingClientRect();
        pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects([torsoMesh, headMesh], false);
        selectedId = (hits.length && hits[0].instanceId != null) ? (instanceTrackIds[hits[0].instanceId] ?? null) : null;
        updateInspector();
      }
    });
    c3d.addEventListener('wheel', (e) => { e.preventDefault(); radius = Math.max(5, Math.min(25, radius + e.deltaY * 0.01)); }, { passive: false });

    function applyFloorMode() {
      if (!threeReady) return;
      if (showVideoFloor && floorTex) { floorMat.map = floorTex; floorMat.color.setHex(0xffffff); gridHelper.visible = false; }
      else { floorMat.map = null; floorMat.color.setHex(0x14191f); gridHelper.visible = true; }
      floorMat.needsUpdate = true;
    }

    async function initThree() {
      try {
        THREE = await import('https://unpkg.com/three@0.169.0/build/three.module.js');
        scene = new THREE.Scene(); scene.background = new THREE.Color(0x0a0d10);
        camera = new THREE.PerspectiveCamera(44, Math.max(c3d.clientWidth, 1) / Math.max(c3d.clientHeight, 1), 0.1, 80);
        renderer = new THREE.WebGLRenderer({ canvas: c3d, antialias: true, powerPreference: 'high-performance' });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
        renderer.setSize(Math.max(c3d.clientWidth, 1), Math.max(c3d.clientHeight, 1), false);
        raycaster = new THREE.Raycaster(); pointer = new THREE.Vector2();

        scene.add(new THREE.AmbientLight(0xffffff, 0.78));
        const dir = new THREE.DirectionalLight(0xffffff, 0.9); dir.position.set(8, 14, 10); scene.add(dir);

        floorMat = new THREE.MeshStandardMaterial({ color: 0x14191f, roughness: 0.9 });
        const floor = new THREE.Mesh(new THREE.PlaneGeometry(ROOM_W, ROOM_D), floorMat); floor.rotation.x = -Math.PI / 2; scene.add(floor);
        gridHelper = new THREE.GridHelper(ROOM_W, 12, 0x354350, 0x1e262e); gridHelper.position.y = 0.01; scene.add(gridHelper);
        const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(ROOM_W, WALL_H, ROOM_D)), new THREE.LineBasicMaterial({ color: 0x384654, transparent: true, opacity: 0.5 }));
        box.position.y = WALL_H / 2; scene.add(box);

        const torsoGeom = new THREE.CapsuleGeometry(0.16, 0.44, 4, 10);
        const headGeom = new THREE.SphereGeometry(0.14, 12, 10);
        const limbGeom = new THREE.CapsuleGeometry(0.062, 0.42, 3, 8);
        const ringGeom = new THREE.RingGeometry(0.28, 0.36, 20);
        ringGeom.rotateX(-Math.PI / 2);

        const matBase = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.55 });
        const matLimb = new THREE.MeshStandardMaterial({ color: 0xd0d7de, roughness: 0.7 });
        const matRing = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, transparent: true, opacity: 0.85 });

        torsoMesh = new THREE.InstancedMesh(torsoGeom, matBase, MAX_ACTORS);
        headMesh = new THREE.InstancedMesh(headGeom, matBase, MAX_ACTORS);
        armLMesh = new THREE.InstancedMesh(limbGeom, matLimb, MAX_ACTORS);
        armRMesh = new THREE.InstancedMesh(limbGeom, matLimb, MAX_ACTORS);
        legLMesh = new THREE.InstancedMesh(limbGeom, matLimb, MAX_ACTORS);
        legRMesh = new THREE.InstancedMesh(limbGeom, matLimb, MAX_ACTORS);
        ringMesh = new THREE.InstancedMesh(ringGeom, matRing, MAX_ACTORS);

        for (const m of [torsoMesh, headMesh, armLMesh, armRMesh, legLMesh, legRMesh, ringMesh]) {
          m.count = 0;
          m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
          scene.add(m);
        }

        window.__dummy = new THREE.Object3D();
        window.__limbDummy = new THREE.Object3D();
        window.__tempColor = new THREE.Color();
        threeReady = true;
      } catch (_) { threeReady = false; }
    }

    function ensureTrail(id, colorHex) {
      let t = trails.get(id);
      if (t || !threeReady) return t;
      const pos = new Float32Array(MAX_TRAIL * 3);
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      const line = new THREE.Line(geom, new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.78 }));
      scene.add(line);
      t = { geom, pos, line };
      trails.set(id, t);
      return t;
    }

    function stepAndRender3D(now) {
      const dt = Math.min((now - lastFrameMs) / 1000, 0.05);
      lastFrameMs = now;
      consumePendingPayload(now);
      if (!replayMode) liveSync(Date.now() / 1000 - headStart, now);

      const errorBleed = Math.exp(-dt / 0.14);
      for (const [id, a] of actors.entries()) {
        a.errX *= errorBleed;
        a.errY *= errorBleed;

        const rx = a.px + a.errX, ry = a.py + a.errY;
        const last = a.trail[a.trail.length - 1];
        if (!last || Math.hypot(rx - last.x, ry - last.y) > 0.008) {
          a.trail.push({ x: rx, y: ry });
          if (a.trail.length > MAX_TRAIL) a.trail.shift();
        }

        const strideRate = a.speed < 0.015 ? 0 : Math.min(11, (a.speed || 0) * 24);
        a.gait += dt * strideRate;

        if (!replayMode && (now - a.lastSeenMs) > 5000) {
          actors.delete(id);
          const tr = trails.get(id);
          if (tr && threeReady) { scene.remove(tr.line); tr.geom.dispose(); trails.delete(id); }
        }
      }

      if (!threeReady) return;

      if (showVideoFloor && floorBitmap && floorTexDirty) {
        const nextTex = new THREE.Texture(floorBitmap);
        nextTex.colorSpace = THREE.SRGBColorSpace;
        nextTex.needsUpdate = true;
        if (floorTex) floorTex.dispose();
        floorTex = nextTex;
        floorTexDirty = false;
        applyFloorMode();
      }

      if (camMode === 1) { camera.position.set(0, 16, 0.01); camera.lookAt(0, 0, 0); }
      else if (camMode === 2 && selectedId != null && actors.has(selectedId)) {
        const sel = actors.get(selectedId);
        const tx = ((sel.px + sel.errX) - 0.5) * ROOM_W, tz = ((sel.py + sel.errY) - 0.5) * ROOM_D;
        camera.position.set(tx + 3.5, 4.2, tz + 4.5); camera.lookAt(tx, 1.0, tz);
      } else {
        camera.position.set(Math.sin(theta) * Math.sin(phi) * radius, Math.cos(phi) * radius, Math.cos(theta) * Math.sin(phi) * radius);
        camera.lookAt(0, 0.6, 0);
      }

      const d = window.__dummy, ld = window.__limbDummy, col = window.__tempColor;
      instanceTrackIds.length = 0;
      let i = 0;

      for (const a of actors.values()) {
        if (i >= MAX_ACTORS) break;
        instanceTrackIds.push(a.id);

        const x = ((a.px + a.errX) - 0.5) * ROOM_W;
        const z = ((a.py + a.errY) - 0.5) * ROOM_D;
        const isSel = a.id === selectedId;
        const scale = isSel ? 1.16 : 1.0;
        const swing = a.speed < 0.015 ? 0 : Math.sin(a.gait) * Math.min(0.68, (a.speed || 0) * 2.2);
        const bob = a.speed < 0.015 ? 0 : Math.abs(Math.cos(a.gait)) * Math.min(0.06, (a.speed || 0) * 0.2);

        d.position.set(x, 1.05 + bob, z); d.rotation.set(0, a.yaw, 0); d.scale.set(scale, scale, scale); d.updateMatrix();
        torsoMesh.setMatrixAt(i, d.matrix);
        const hex = paletteHex[Math.abs(a.id) % paletteHex.length];
        col.setHex(isSel ? 0xffffff : hex);
        torsoMesh.setColorAt(i, col);

        d.position.set(x, 1.56 + bob, z); d.rotation.set(0, a.yaw, 0); d.updateMatrix();
        headMesh.setMatrixAt(i, d.matrix); headMesh.setColorAt(i, col);

        d.position.set(x, 0.03, z); d.rotation.set(0, 0, 0); d.scale.set(isSel ? 1.35 : 1.0, 1, isSel ? 1.35 : 1.0); d.updateMatrix();
        ringMesh.setMatrixAt(i, d.matrix); col.setHex(isSel ? 0x4ecdc4 : hex); ringMesh.setColorAt(i, col);

        const sinY = Math.sin(a.yaw), cosY = Math.cos(a.yaw), armOffset = 0.24 * scale;
        ld.position.set(x + cosY * armOffset, 1.08 + bob, z - sinY * armOffset); ld.rotation.set(-swing, a.yaw, 0); ld.scale.set(scale, scale, scale); ld.updateMatrix();
        armLMesh.setMatrixAt(i, ld.matrix);

        ld.position.set(x - cosY * armOffset, 1.08 + bob, z + sinY * armOffset); ld.rotation.set(swing, a.yaw, 0); ld.updateMatrix();
        armRMesh.setMatrixAt(i, ld.matrix);

        const legOffset = 0.1 * scale;
        ld.position.set(x + cosY * legOffset, 0.44 + bob * 0.4, z - sinY * legOffset); ld.rotation.set(swing, a.yaw, 0); ld.updateMatrix();
        legLMesh.setMatrixAt(i, ld.matrix);

        ld.position.set(x - cosY * legOffset, 0.44 + bob * 0.4, z + sinY * legOffset); ld.rotation.set(-swing, a.yaw, 0); ld.updateMatrix();
        legRMesh.setMatrixAt(i, ld.matrix);

        const tr = ensureTrail(a.id, hex);
        if (tr) {
          for (let k = 0; k < a.trail.length; k++) {
            tr.pos[k * 3] = (a.trail[k].x - 0.5) * ROOM_W;
            tr.pos[k * 3 + 1] = 0.05;
            tr.pos[k * 3 + 2] = (a.trail[k].y - 0.5) * ROOM_D;
          }
          tr.geom.attributes.position.needsUpdate = true;
          tr.geom.setDrawRange(0, a.trail.length);
        }
        i++;
      }

      for (const m of [torsoMesh, headMesh, armLMesh, armRMesh, legLMesh, legRMesh, ringMesh]) {
        m.count = i;
        m.instanceMatrix.needsUpdate = true;
        if (m.instanceColor) m.instanceColor.needsUpdate = true;
      }

      renderer.render(scene, camera);
    }

    function resizeAll() {
      for (const c of [c2d, c3d]) {
        const rect = c.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          c.width = rect.width; c.height = rect.height;
          if (threeReady && c === c3d) { camera.aspect = rect.width / rect.height; camera.updateProjectionMatrix(); renderer.setSize(rect.width, rect.height, false); }
        }
      }
    }

    await initThree(); resizeAll(); window.addEventListener('resize', resizeAll);
    function loop(now) { stepAndRender3D(now); if (activeTab === 'floor2d') draw2D(); requestAnimationFrame(loop); }
    requestAnimationFrame(loop);
  </script>
</body>
</html>
"""
