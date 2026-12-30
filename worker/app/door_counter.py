"""Door crossing logic: counts a tracked person when their foot point crosses a door line.

Pure Python, no camera or database. Coordinates are normalised frame values (0 to 1).
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class Door:
    id: str
    name: str
    p1: Point
    p2: Point
    in_side: int  # +1 or -1: the sign of the side of the line that is inside


@dataclass(frozen=True)
class CrossingEvent:
    door_id: str
    direction: str  # "in" or "out"
    track_id: int
    ts: float
    group_size: int


def _orient(a: Point, b: Point, c: Point) -> float:
    """Signed area: >0 if c is left of a->b, <0 if right, 0 if on the line."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """True if segment a-b properly crosses segment c-d."""
    d1 = _orient(c, d, a)
    d2 = _orient(c, d, b)
    d3 = _orient(a, b, c)
    d4 = _orient(a, b, d)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


class DoorCounter:
    def __init__(self, doors: List[Door], cooldown: float = 3.0, group_window: float = 1.0):
        self.doors = list(doors)
        self.cooldown = cooldown
        self.group_window = group_window
        self._prev: Dict[int, Point] = {}
        self._last_counted: Dict[Tuple[int, str], float] = {}
        self._recent: List[Tuple[float, str, str]] = []  # (ts, door_id, direction)

    def _side(self, door: Door, p: Point) -> int:
        v = _orient(door.p1, door.p2, p)
        if v > 0:
            return 1
        if v < 0:
            return -1
        return 0

    def update(self, tracks: Dict[int, Point], ts: float) -> List[CrossingEvent]:
        found: List[Tuple[int, Door, str]] = []
        for tid, cur in tracks.items():
            prev = self._prev.get(tid)
            if prev is None:
                continue
            for door in self.doors:
                key = (tid, door.id)
                last = self._last_counted.get(key)
                if last is not None and ts - last < self.cooldown:
                    continue
                if not _segments_cross(prev, cur, door.p1, door.p2):
                    continue
                side_now = self._side(door, cur)
                if side_now == 0:
                    continue
                direction = "in" if side_now == door.in_side else "out"
                self._last_counted[key] = ts
                found.append((tid, door, direction))

        # Group size: crossings through the same door in the same direction within the window.
        for _, door, direction in found:
            self._recent.append((ts, door.id, direction))
        self._recent = [r for r in self._recent if ts - r[0] <= self.group_window]

        events: List[CrossingEvent] = []
        for tid, door, direction in found:
            size = sum(1 for r in self._recent if r[1] == door.id and r[2] == direction)
            events.append(CrossingEvent(door.id, direction, tid, ts, size))

        self._prev = dict(tracks)
        return events
