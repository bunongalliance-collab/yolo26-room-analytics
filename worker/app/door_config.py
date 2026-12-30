"""Load and validate door line positions from data/doors.json.

An invalid or missing file never overwrites anything on disk and never stops the worker:
the last good list is returned instead.
"""
import json
import math
import re
from pathlib import Path
from typing import List

from door_counter import Door


def _point(raw) -> tuple:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError("point must be [x, y]")
    x, y = raw
    for v in (x, y):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("point values must be finite numbers")
        if not 0.0 <= v <= 1.0:
            raise ValueError("point values must be within 0 to 1")
    return (float(x), float(y))


def _parse(raw) -> List[Door]:
    if not isinstance(raw, list):
        raise ValueError("doors file must be a list")
    seen = set()
    doors = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each door must be an object")
        door_id = item.get("id")
        if not isinstance(door_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", door_id):
            raise ValueError("door id must be 1 to 64 letters, digits, underscore or hyphen")
        if door_id in seen:
            raise ValueError("door ids must be unique")
        seen.add(door_id)
        name = item.get("name", door_id)
        if not isinstance(name, str) or len(name) > 128:
            raise ValueError("door name must be a string of at most 128 characters")
        p1, p2 = _point(item.get("p1")), _point(item.get("p2"))
        if p1 == p2:
            raise ValueError("door line needs two different points")
        in_side = item.get("in_side")
        if isinstance(in_side, bool) or in_side not in (1, -1):
            raise ValueError("in_side must be 1 or -1")
        doors.append(Door(door_id, name, p1, p2, int(in_side)))
    return doors


def load_doors(path: Path, last_good: List[Door]) -> List[Door]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return _parse(raw)
    except FileNotFoundError:
        return last_good
    except (OSError, ValueError, TypeError) as exc:
        print(f"[doors] invalid {path}, keeping last good doors: {exc}", flush=True)
        return last_good
