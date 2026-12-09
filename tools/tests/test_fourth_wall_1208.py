"""A room's fourth wall is built, with a door in it by default, and its wall pieces are filed by their side."""
import re
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "places", "scenes", ""):
    sys.path.insert(0, str(A / sub))
import world_parts as WP  # noqa: E402

ROOM = {"kind": "room", "name": "hall", "at": [0, 0, 0], "size_m": [6.0, 8.0, 3.0], "wall": "plaster",
        "floor": "boards", "roof": "none", "doors": [{"side": "north", "at_m": 1.0, "width_m": 1.0, "height_m": 2.0}]}


def boxes(room):
    w = WP.build({"schema": "world/1", "stage_m": [6.0, 8.0], "ground": [], "parts": [room], "inside": True,
                  "materials": {}})
    return [e for e in w["structure"] if e.get("kind") == "box"]


def test_the_side_it_is_seen_through_is_a_wall_with_a_door():
    b = boxes(ROOM)
    south = [e for e in b if e["name"] == "hall_wall_south"]
    assert south and all(abs(e["base"][1] + 4.0 + WP.ROOM_WALL_M / 2) < 0.01 for e in south)
    door = [e for e in b if e["name"] == "hall_door_south"]
    # (a quarter along a wall long enough for a window beside it, 12-09)
    assert len(door) == 1 and door[0]["size_m"][0] == 1.0 and door[0]["size_m"][2] == 2.0 and door[0]["base"][0] == -1.5
    # (the doorway is cut: no wall piece stands across its middle below its top)
    assert not any(e["base"][2] < 1.9 and abs(e["base"][0] + 1.5) < 0.4 and e["size_m"][0] > 0.9 for e in south)
    narrow = [e for e in boxes(dict(ROOM, size_m=[2.5, 8.0, 3.0])) if e["name"] == "hall_door_south"]
    assert narrow[0]["base"][0] == 0.0                                         # (a short wall: its door in the middle)
    assert len([e for e in b if e["name"] == "hall_door_north"]) == 1           # (the plan's own door: as before)


def test_the_fourth_wall_is_in_no_cameras_way():
    plan = {"schema": "world/1", "stage_m": [6.0, 8.0], "ground": [], "parts": [ROOM], "inside": True, "materials": {}}
    with_, without = WP.build(plan)["solids"], WP.build(dict(plan, parts=[dict(ROOM, fourth_wall=False)]))["solids"]
    assert with_ == without                                    # (where a camera may stand is as it was)


def test_a_plan_that_gives_that_side_a_door_keeps_it_and_one_may_leave_the_wall_out():
    b = boxes(dict(ROOM, doors=[{"side": "south", "at_m": -1.5, "width_m": 1.2, "height_m": 2.1}]))
    door = [e for e in b if e["name"] == "hall_door_south"]
    assert len(door) == 1 and door[0]["base"][0] == -1.5 and door[0]["size_m"][0] == 1.2
    b = boxes(dict(ROOM, fourth_wall=False))
    assert not [e for e in b if re.search(r"_(wall|door)_south", e["name"])] and [e for e in b if e["name"] == "hall_wall_north"]


def test_wall_pieces_are_filed_by_their_side():
    src = (A / "sets" / "layout.py").read_text()
    m = re.search(r're\.search\(r"([^"]+)", str\(el\.get\("name"\)', src)
    assert m, "the box's folder rule is not where it was"
    rx = m.group(1)
    side = lambda n: (re.search(rx, n) or [None, None])[1]                      # noqa: E731
    assert side("hall_wall_south") == "south" and side("the king's hall_door_north") == "north"
    assert side("hall_window_east") == "east" and side("hall_floor") is None and side("west wall post") is None


if __name__ == "__main__":
    for n_, f_ in list(globals().items()):
        if n_.startswith("test_"):
            f_()
    print("ok")


def test_a_wall_inside_the_room_with_its_doorway_open_and_the_room_beyond_kept():
    b = boxes(dict(ROOM, partitions=[{"side": "east", "inset_m": 1.27, "doors": [
        {"at_m": 1.0, "width_m": 1.0, "height_m": 2.0}]}]))
    part = [e for e in b if e["name"] == "hall_wall_east_partition0"]
    assert part and all(abs(e["base"][0] - (3.0 - 1.27)) < 0.01 and e["size_m"][0] == WP.PARTITION_WALL_M for e in part)
    # (it runs the room's whole depth, and nothing of it stands in the doorway below its top)
    assert min(e["base"][1] - e["size_m"][1] / 2 for e in part) <= -3.99 and max(e["base"][1] + e["size_m"][1] / 2 for e in part) >= 3.99
    assert not any(e["base"][2] < 1.9 and abs(e["base"][1] - 1.0) < 0.45 for e in part)
    assert any(e["base"][2] >= 1.99 and abs(e["base"][1] - 1.0) < 0.01 for e in part)        # (the wall over it)
    assert [e for e in b if e["name"] == "hall_wall_east"]                       # (the final wall beyond: as it was)
    src = (A / "sets" / "layout.py").read_text()
    rx = re.search(r're\.search\(r"([^"]+)", str\(el\.get\("name"\)', src).group(1)
    assert re.search(rx, "hall_wall_east_partition0")[1] == "east"


def test_the_fourth_wall_takes_a_window_like_the_rooms_own_and_no_light_of_its_own():
    win = {"side": "east", "at_m": 0.5, "width_m": 1.2, "z_m": 0.9, "height_m": 1.4}
    plan = {"schema": "world/1", "stage_m": [6.0, 8.0], "ground": [], "parts": [dict(ROOM, windows=[win])],
            "inside": True, "materials": {}}
    w = WP.build(plan)
    b = [e for e in w["structure"] if e.get("kind") == "box"]
    sw = [e for e in b if e["name"] == "hall_window_south"]
    assert len(sw) == 1 and sw[0]["base"][0] == 1.5 and sw[0]["size_m"][0] == 1.2 and sw[0]["size_m"][2] == 1.4
    assert len([e for e in b if e["name"] == "hall_window_east"]) == 1
    none = WP.build(dict(plan, parts=[dict(ROOM, windows=[win], fourth_wall=False)]))
    assert len(w.get("lights") or []) == len(none.get("lights") or [])        # (the copy lights nothing)
    # a room with no window gets none, and a side the plan gives a window keeps the plan's alone
    assert not [e for e in boxes(ROOM) if "window" in e["name"]]
    own = boxes(dict(ROOM, windows=[win, dict(win, side="south", at_m=-2.0)]))
    assert [e["base"][0] for e in own if e["name"] == "hall_window_south"] == [-2.0]
