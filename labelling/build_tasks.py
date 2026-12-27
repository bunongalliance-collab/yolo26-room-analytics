"""Build Label Studio tasks for the 30 labelling frames.

Each task has the clean frame and the current raw detector boxes as pre-annotations
(predictions), so the labeller only deletes wrong boxes and adds missing people.
Ground-truth boxes are compared with the de-duplicated detections later by score_labels.py.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np

SCRATCH = Path(sys.argv[1])          # folder with dets.npy and frames_meta.json
ROOT = Path(sys.argv[2])             # project root (served as Label Studio's local files root)
OUT = ROOT / "labelling"
D = np.load(SCRATCH / "dets.npy", allow_pickle=True)
meta = json.loads((SCRATCH / "label" / "frames_meta.json").read_text())
cap = cv2.VideoCapture(str(ROOT / "data" / "video2.mp4")); fps = cap.get(cv2.CAP_PROP_FPS)
tasks = []
for m in meta:
    n = m["label_no"]; t, xyxy, conf, shape = D[m["det_index"]]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"could not read frame {n}")
    h, w = frame.shape[:2]
    rel = f"labelling/frames/frame_{n:02d}.jpg"
    cv2.imwrite(str(ROOT / rel), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    results = []
    for x1, y1, x2, y2 in np.asarray(xyxy, float):
        results.append({
            "from_name": "box", "to_name": "image", "type": "rectanglelabels",
            "original_width": w, "original_height": h,
            "value": {"x": x1 / w * 100, "y": y1 / h * 100,
                      "width": (x2 - x1) / w * 100, "height": (y2 - y1) / h * 100,
                      "rotation": 0, "rectanglelabels": ["Person"]},
        })
    tasks.append({
        "data": {"image": f"/data/local-files/?d={rel}", "frame": n, "t": round(float(t), 2)},
        "predictions": [{"model_version": "yolo26-raw-detections", "score": 0.0, "result": results}],
    })
(OUT / "tasks_30_frames.json").write_text(json.dumps(tasks, indent=1))
print("tasks", len(tasks), "frame size", w, h)
