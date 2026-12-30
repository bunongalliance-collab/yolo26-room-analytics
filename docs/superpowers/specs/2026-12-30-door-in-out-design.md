# Door IN/OUT counting — design

Status: approved by the owner on 2026-12-30.

## Intent

Count how many people enter the building through each of the two doors, and report the daily total. The owner's goal is the number of people who came in for the day.

## Scope

In scope:
- IN and OUT counts for each of two doors, both visible in the one camera.
- Daily totals per door and for the building.
- A group audit: log and snapshot when two or more people cross the same line together.
- Dashboard display of the per-door and daily totals.

Out of scope (for now):
- Occupancy (how many people are inside at one time).
- Any change to the 3D view.
- Counting people who move between rooms inside the building.

## Goals

- Each person crossing a doorway is counted once, with the correct direction.
- Totals survive a worker restart.
- Side-by-side walkers are measured, not silently undercounted.

## Non-goals

- Exact counts when people overlap heavily. The group audit measures the undercount; it does not remove it.

## Anti-goals

- Counting someone standing in a doorway twice.
- Silently dropping a crossing when the worker is busy or restarting.

## Constraints

- The detector and tracker already exist (`worker/app/native_worker.py`, `worker/app/person_tracker.py`). Track IDs persist across frames, so a crossing can be detected from a track's position history.
- Runs on the Mac (MPS) and the Windows PC (CPU). The design must not depend on one platform.
- The database is SQLite in WAL mode, written only by the worker. The dashboard reads it read-only.

## Approaches considered

1. **Line crossing per doorway (chosen).** Each doorway has a line and a direction. A track crossing the line from outside to inside is IN, and the reverse is OUT. Simple, and it counts each person once.
2. **Zones (rejected).** The app already has polygon zones with enter and exit events. A person standing in a doorway can enter and exit repeatedly, which inflates counts.
3. **Re-identification (rejected for now).** Matching appearance across the two doors. Heavier, and not needed when the two doors have separate lines.

## Design

### Lines
- One line per door, stored in `data/zones.json` (or a new `data/doors.json`, see Open items). Each line has two endpoints in normalised frame coordinates (0 to 1), an id (`door_1`, `door_2`), a name, and the IN direction.
- The IN direction is the side of the line that is inside the building. Crossing from the outside side to the inside side is IN.
- Lines are drawn from the labelled frame. Their positions are confirmed on the live view before counting is trusted.

### Crossing detection
- For each track, keep the last known centre point from the previous frame.
- A crossing happens when the segment from the previous centre to the current centre intersects the door line.
- Use the foot point (bottom centre of the box) rather than the box centre, because feet cross the threshold of a doorway.
- Crossing direction comes from the sign of the side change.
- A track counts once per door per direction, with a short cooldown (default 3 seconds) so jitter across the line cannot count twice. The cooldown is per track and per door.

### Storage
- New table `door_events`: `id`, `ts`, `door_id`, `direction` (`in` or `out`), `track_id`, `group_size`.
- Daily totals come from `door_events`, grouped by door, direction and local date.
- Writes use the same try/except pattern as existing DB writes, and log `[db] write skipped` on failure.
- A crossing that cannot be written is kept in memory and retried, so it is not silently lost. Retry stops after 60 seconds, and the failure is logged.

### Group audit
- When two or more tracks cross the same door in the same direction within 1 second, record `group_size` on each event.
- Save one snapshot per group event to `data/snapshots/groups/`, named by time, door and direction.
- Group events are kept in the database. A report lists them for manual comparison with a hand count.

### Dashboard
- Show IN and OUT totals for each door and the building total for today.
- Add a daily total for the last 7 days.
- Read-only, through the existing read-only database path. Failures return the existing 503 JSON.

## Open items for the implementation plan

- **Config location.** Put door lines in `data/zones.json` alongside zones, or in a new `data/doors.json`. Default: a new file, so zone validation stays unchanged.
- **Cross-platform run.** Both launchers (`.sh` and `launch.py`) pass the same settings, so no change is needed to them beyond the new file path.
- **Backfill.** Existing events are not reconstructed. Counting starts from the first run after this change.
- **Hand-count audit.** Use the labelling tool on a few recorded hours to measure the group undercount before trusting daily totals.

## Risks

- Side-by-side walkers can merge into one track, so IN totals can be low. The group audit measures this.
- Wrong line position makes counts unreliable. The live check and the hand count catch this.
- Track ID switches near a door can double count or miss a person. The cooldown reduces but does not remove this.
