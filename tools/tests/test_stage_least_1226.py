"""The world plan's least stage size never exceeds the room size the same check asks for (12-26: a small hall's own
6 by 2.8 m was faulted "between 3 and 80 m each way" in every answer; the place was built without its drawing)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import world_plan as W  # noqa: E402

fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


def stage_faults(spec, st):
    plan = {"schema": W.WP.SCHEMA, "stage_m": st, "parts": [{"kind": "room", "name": "r", "at": [0, 0, 0],
                                                                "size_m": st}]}
    return [x for x in W.faults(plan, spec) if x.startswith("the stage is")]


inside = next(s for s in ({"kind": k, "size": z, "inside": True, "world": {"inside": True}}
                          for k in ("hall", "corridor", "room", "") for z in ("small", "medium"))
              if W.is_inside(s)) if any(W.is_inside({"kind": k, "size": "small", "inside": True,
                                                     "world": {"inside": True}}) for k in ("hall", "")) else None
if inside is None:
    print("SKIP: no spec shape this test knows reads as indoors")
    sys.exit(0)
k, (w, d, h) = W.room_size(inside)
check("the room's own size is a stage with no size fault", stage_faults(inside, [w, d, h]) == [])
check("a stage far under it is still faulted", stage_faults(inside, [0.5, 0.5, h]) != [])
check("a stage over 80 m is still faulted", stage_faults(inside, [90.0, max(d, 3.0), h]) != [])
sys.exit(1 if fails else 0)
