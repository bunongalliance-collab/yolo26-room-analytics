"""Score the detector against hand labels exported from Label Studio.

Usage: python score_labels.py labelling/export.json

For each labelled frame, matches boxes one-to-one (IoU >= 0.5) and reports precision and
recall for two detector outputs: raw detections, and detections after de-duplication
(person_tracker.remove_duplicates). Needs the detections the labels were built from
(scratch dets.npy) to re-run the detector output, so it reads them from DETS.
"""
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "worker" / "app"))
import person_tracker as pt

DETS = Path(os.getenv("DETS_FILE", "/private/tmp/claude-502/s/866234937837/scratchpad/dets.npy"))
IOU_MATCH = 0.5


def gt_boxes(annotation, W, H):
    boxes = []
    for r in annotation.get("result", []):
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        w_ = v.get("original_width", W); h_ = v.get("original_height", H)
        x1 = v["x"] / 100 * w_; y1 = v["y"] / 100 * h_
        boxes.append([x1, y1, x1 + v["width"] / 100 * w_, y1 + v["height"] / 100 * h_])
    return np.array(boxes, np.float32).reshape(-1, 4)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-6)


def match(pred, gt):
    """Greedy one-to-one matching by IoU. Returns (tp, fp, fn)."""
    M = iou_matrix(pred, gt)
    tp = 0; used_g = set(); used_p = set()
    for idx in np.dstack(np.unravel_index(np.argsort(-M, axis=None), M.shape))[0]:
        p, g = int(idx[0]), int(idx[1])
        if M[p, g] < IOU_MATCH: break
        if p in used_p or g in used_g: continue
        used_p.add(p); used_g.add(g); tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def main(export_path):
    export = json.loads(Path(export_path).read_text())
    D = np.load(DETS, allow_pickle=True)
    totals = {"raw": [0, 0, 0], "dedup": [0, 0, 0]}
    per_frame = []
    for task in export:
        frame = task["data"]["frame"]; t = task["data"]["t"]
        # Detections for this frame come from the same stored packet the labels were built from.
        idx = next(i for i in range(len(D)) if abs(float(D[i][0]) - t) < 0.01)
        _, xyxy, conf, (H, W) = D[idx][0], D[idx][1], D[idx][2], D[idx][3]
        xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        dedup, _ = pt.remove_duplicates(xyxy, conf)
        anns = task.get("annotations", [])
        if not anns:
            continue
        gt = gt_boxes(anns[-1], W, H)  # last submitted annotation
        row = {"frame": frame}
        for key, pred in (("raw", xyxy), ("dedup", dedup)):
            tp, fp, fn = match(pred, gt)
            totals[key][0] += tp; totals[key][1] += fp; totals[key][2] += fn
            row[key] = (tp, fp, fn)
        per_frame.append(row)
    for key in ("raw", "dedup"):
        tp, fp, fn = totals[key]
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        print(f"{key:6s} TP={tp} FP={fp} FN={fn}  precision={prec:.3f}  recall={rec:.3f}")
    print(f"frames scored: {len(per_frame)}")


if __name__ == "__main__":
    main(sys.argv[1])
