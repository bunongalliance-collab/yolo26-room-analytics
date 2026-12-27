"""Person tracker for detections that arrive at a few frames per second.

Why not ByteTrack / IoU matching: at ~5 detections per second a walker moves far enough
between frames that their boxes barely overlap, so IoU matching keeps losing people and
giving them new ids. This tracker:

- predicts each person's position from their own speed, using the real time between
  frames (not a fixed step per frame);
- matches detections to tracks by distance from that prediction, measured in person
  heights, with box overlap as a tie-breaker (optimal assignment via lap.lapjv);
- keeps a lost person's id for MAX_AGE seconds, so a short miss does not create a new id.

Every detection always gets an id, so nobody is dropped from the 3D view.
"""
import os
from dataclasses import dataclass

import lap
import numpy as np

GATE = float(os.getenv("TRACK_GATE", "2.5"))        # max distance in person heights for a match
MAX_AGE = float(os.getenv("TRACK_MAX_AGE", "3.0"))  # seconds a lost person keeps their id
VEL_ALPHA = float(os.getenv("TRACK_VEL_ALPHA", "0.5"))  # how fast velocity adapts (0..1)


DEDUPE = float(os.getenv("DETECT_DEDUPE", "0.7"))  # drop a box if this share of it lies inside a larger, more confident box


def remove_duplicates(boxes, conf, thr=DEDUPE):
    """Tiles overlap, so one person can be found twice. Keep the more confident box."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    conf = np.asarray(conf, dtype=np.float32).reshape(-1)
    if len(boxes) < 2:
        return boxes, conf
    keep = []
    for i in np.argsort(-conf):
        a = boxes[i]
        area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
        dup = False
        for j in keep:
            b = boxes[j]
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
            if ix * iy / min(area_a, area_b) > thr:
                dup = True
                break
        if not dup:
            keep.append(i)
    keep = np.array(sorted(keep), dtype=int)
    return boxes[keep], conf[keep]


def _centre_h(boxes):
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    return cx, cy, h


def _iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


@dataclass
class _Track:
    tid: int
    box: np.ndarray
    t: float
    vx: float = 0.0  # pixels per second
    vy: float = 0.0
    hits: int = 1


class PersonTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1

    def _predict(self, tr, t):
        dt = max(t - tr.t, 0.0)
        cx, cy, h = _centre_h(tr.box[None, :])
        pcx = cx[0] + tr.vx * dt
        pcy = cy[0] + tr.vy * dt
        half_w = (tr.box[2] - tr.box[0]) * 0.5
        half_h = h[0] * 0.5
        return np.array([pcx - half_w, pcy - half_h, pcx + half_w, pcy + half_h], dtype=np.float32), h[0]

    def assign(self, xyxy, conf, frame_shape, t):
        """Return one id per detection, in the same order as xyxy."""
        boxes = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        n = len(boxes)
        self.tracks = [tr for tr in self.tracks if t - tr.t <= MAX_AGE]
        if n == 0:
            return []
        ids = [None] * n

        if self.tracks:
            preds = [self._predict(tr, t) for tr in self.tracks]
            pboxes = np.array([p[0] for p in preds], dtype=np.float32)
            ph = np.array([p[1] for p in preds], dtype=np.float32)
            dcx, dcy, dh = _centre_h(boxes)
            pcx, pcy, _ = _centre_h(pboxes)
            scale = np.maximum(0.5 * (dh[:, None] + ph[None, :]), 1.0)
            dist = np.hypot(dcx[:, None] - pcx[None, :], dcy[:, None] - pcy[None, :]) / scale
            iou = _iou(boxes, pboxes)
            cost = dist - 0.5 * iou
            cost[dist > GATE] = 1e6
            # Optimal one-to-one assignment; costs above the gate are not allowed.
            _, rows, _ = lap.lapjv(cost, extend_cost=True, cost_limit=GATE + 1.0)
            for i, j in enumerate(rows):
                if j >= 0 and j < len(self.tracks) and cost[i, j] < 1e5:
                    tr = self.tracks[j]
                    ids[i] = tr.tid
                    dt = t - tr.t
                    if dt > 1e-3:
                        ox, oy, _ = _centre_h(boxes[i : i + 1])
                        px, py, _ = _centre_h(tr.box[None, :])
                        vx = (ox[0] - px[0]) / dt
                        vy = (oy[0] - py[0]) / dt
                        tr.vx = (1 - VEL_ALPHA) * tr.vx + VEL_ALPHA * vx
                        tr.vy = (1 - VEL_ALPHA) * tr.vy + VEL_ALPHA * vy
                    tr.box = boxes[i].copy()
                    tr.t = t
                    tr.hits += 1

        for i in range(n):
            if ids[i] is None:
                tid = self.next_id
                self.next_id += 1
                ids[i] = tid
                self.tracks.append(_Track(tid=tid, box=boxes[i].copy(), t=t))
        return ids
