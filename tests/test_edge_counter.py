from door_counter import Door, DoorCounter

LINE = Door(id="door_1", name="Entrance", p1=(0.0, 0.5), p2=(1.0, 0.5), in_side=+1)

def test_crossing_survives_one_missed_frame():
    # The detector drops the person for one frame while they cross: still one IN.
    c = DoorCounter([LINE])
    c.update({1: (0.5, 0.40)}, ts=0.0)
    c.update({}, ts=0.05)
    events = c.update({1: (0.5, 0.60)}, ts=0.10)
    assert [e.direction for e in events] == ["in"]

def test_stale_position_is_forgotten_after_gap():
    # Seen again more than a second later: no crossing from the old position.
    c = DoorCounter([LINE])
    c.update({1: (0.5, 0.40)}, ts=0.0)
    assert c.update({1: (0.5, 0.60)}, ts=5.0) == []

def test_movement_parallel_to_line_is_not_a_crossing():
    c = DoorCounter([LINE])
    c.update({1: (0.2, 0.60)}, ts=0.0)
    assert c.update({1: (0.8, 0.61)}, ts=0.1) == []

def test_crossing_outside_the_door_segment_is_ignored():
    short = Door(id="door_2", name="Side", p1=(0.0, 0.5), p2=(0.2, 0.5), in_side=+1)
    c = DoorCounter([short])
    c.update({1: (0.8, 0.40)}, ts=0.0)
    assert c.update({1: (0.8, 0.60)}, ts=0.1) == []

def test_reversed_in_side_flips_direction():
    flipped = Door(id="door_3", name="Back", p1=(0.0, 0.5), p2=(1.0, 0.5), in_side=-1)
    c = DoorCounter([flipped])
    c.update({1: (0.5, 0.40)}, ts=0.0)
    events = c.update({1: (0.5, 0.60)}, ts=0.1)
    assert [e.direction for e in events] == ["out"]

def test_cooldown_is_separate_per_door():
    a = Door(id="a", name="A", p1=(0.0, 0.5), p2=(1.0, 0.5), in_side=+1)
    b = Door(id="b", name="B", p1=(0.0, 0.5), p2=(1.0, 0.5), in_side=+1)
    c = DoorCounter([a, b], cooldown=3.0)
    c.update({1: (0.5, 0.40)}, ts=0.0)
    events = c.update({1: (0.5, 0.60)}, ts=0.1)
    assert sorted(e.door_id for e in events) == ["a", "b"]

def test_point_on_the_line_is_not_counted():
    c = DoorCounter([LINE])
    c.update({1: (0.5, 0.40)}, ts=0.0)
    assert c.update({1: (0.5, 0.5)}, ts=0.1) == []

def test_two_separate_people_each_counted_once():
    c = DoorCounter([LINE])
    c.update({1: (0.3, 0.40), 2: (0.7, 0.40)}, ts=0.0)
    events = c.update({1: (0.3, 0.60), 2: (0.7, 0.60)}, ts=0.1)
    assert sorted(e.track_id for e in events) == [1, 2]
