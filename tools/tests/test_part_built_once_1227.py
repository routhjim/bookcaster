"""A piece the drawing shows as part of a structure made whole from its cut is not made a second time (12-27): a
temple's doors, drawn in its front wall, were made again 6 m high and stood in the street."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "sets"))
import place_build as PB        # noqa: E402

fails = []


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name, why if not ok else "")
    if not ok:
        fails.append(name)


hall = {"id": "w4", "kind": "work_piece", "_drawn_at": True, "_box": [0.0, 0.0, 0.4, 0.7], "source": "cut.png",
        "_part_boxes": [[0.09, 0.06, 0.165, 0.43]]}            # the doorway the measure found flat on its wall
door = {"id": "p1", "kind": "landmark", "look": "tall doors"}
donkey = {"id": "w19", "kind": "work_piece", "look": "donkey"}
man = {"id": "b1", "kind": "bystander"}
boxes = {"p1": [0.09, 0.07, 0.17, 0.43], "w19": [0.02, 0.55, 0.18, 0.69], "b1": [0.09, 0.06, 0.165, 0.43]}
ps, nm = PB.parts_of_made([hall, door, donkey, man], boxes, {"at the temple doors": "p1", "by the donkey": "w19"})
check("the doors drawn in the hall's wall are not made again; a place named for them is the hall's",
      [p["id"] for p in ps] == ["w4", "w19", "b1"] and nm == {"at the temple doors": "w4", "by the donkey": "w19"}, (ps, nm))
check("a donkey standing before the hall, its box inside the hall's, is no part of it; nor is a person", any(p["id"] == "w19" for p in ps))
ps2, _ = PB.parts_of_made([dict(hall, source=None), door], boxes, {})
check("a structure with no cut to be made from is no host: the piece is made as before", [p["id"] for p in ps2] == ["w4", "p1"])
ps3, _ = PB.parts_of_made([{k: v for k, v in hall.items() if k != "_part_boxes"}, dict(door)], boxes, {})
check("a structure the measure found no parts on hosts none", len(ps3) == 2)
ps4, nm4 = PB.parts_of_made([door, donkey], boxes, {"x": "p1"})
check("no made structure: nothing changes", len(ps4) == 2 and nm4 == {"x": "p1"})
# ---- in the open a part bigger than half the stage is a structure: it stays the plan's solid
plan = {"stage_m": [14, 14, 6], "parts": [
    {"kind": "block", "name": "long shelter", "at": [-7.5, 5, 0], "size_m": [2, 16, 3.2]},
    {"kind": "block", "name": "market crate", "at": [3, 3, 0], "size_m": [1.2, 1.0, 0.9]}]}
got, left = PB.world_props({"pieces": []}, plan, records=[])
check("a 16 m shelter beside a 14 m stage is not shaped from its words; a crate still is",
      len(got) == 1 and "crate" in got[0]["look"] and len(left["parts"]) + len(got) >= 2, [q["look"] for q in got])
room = dict(plan, inside=True, stage_m=[6, 5, 3], parts=[{"kind": "block", "name": "long table", "at": [0, 1.8, 0], "size_m": [4, 1, 0.8]}])
got2, _ = PB.world_props({"pieces": []}, room, records=[])
check("indoors nothing changes: a long table of a small room is still made", len(got2) == 1, got2)
sys.exit(print("all passed") if not fails else f"{len(fails)} failed")
