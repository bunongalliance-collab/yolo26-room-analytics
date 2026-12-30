from door_counter import Door, DoorCounter

# Horizontal line y = 0.5 from x 0.0 to 1.0. Inside is y > 0.5 (in_side = +1).
DOOR = Door(id="door_1", name="Entrance", p1=(0.0, 0.5), p2=(1.0, 0.5), in_side=+1)

def test_crossing_from_outside_to_inside_is_in():
    c = DoorCounter([DOOR])
    c.update({1: (0.5, 0.40)}, ts=0.0)
    events = c.update({1: (0.5, 0.60)}, ts=0.1)
    assert [(e.door_id, e.direction, e.track_id) for e in events] == [("door_1", "in", 1)]

def test_reverse_crossing_is_out():
    c = DoorCounter([DOOR])
    c.update({1: (0.5, 0.60)}, ts=0.0)
    events = c.update({1: (0.5, 0.40)}, ts=0.1)
    assert [e.direction for e in events] == ["out"]

def test_first_sighting_is_not_a_crossing():
    c = DoorCounter([DOOR])
    assert c.update({1: (0.5, 0.60)}, ts=0.0) == []

def test_jitter_does_not_double_count():
    c = DoorCounter([DOOR], cooldown=3.0)
    c.update({1: (0.5, 0.40)}, ts=0.0)
    first = c.update({1: (0.5, 0.60)}, ts=0.1)
    again = c.update({1: (0.5, 0.40)}, ts=0.2)   # back across
    again2 = c.update({1: (0.5, 0.60)}, ts=0.3)  # across again within cooldown
    assert len(first) == 1
    assert again == [] and again2 == []

def test_group_size_for_simultaneous_crossings():
    c = DoorCounter([DOOR], group_window=1.0)
    c.update({1: (0.4, 0.40), 2: (0.6, 0.40)}, ts=0.0)
    events = c.update({1: (0.4, 0.60), 2: (0.6, 0.60)}, ts=0.1)
    assert len(events) == 2
    assert all(e.group_size == 2 for e in events)

def test_single_person_group_size_is_one():
    c = DoorCounter([DOOR])
    c.update({1: (0.5, 0.40)}, ts=0.0)
    events = c.update({1: (0.5, 0.60)}, ts=0.1)
    assert events[0].group_size == 1
