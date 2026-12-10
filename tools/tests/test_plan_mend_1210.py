"""A world plan's slips mended instead of the room lost (12-10): a block's missing or zero side from its usual
size, a part without a name named by its kind."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parent.parent / "assets"
for sub in ("sets", "places", "scenes", ""):
    sys.path.insert(0, str(A / sub))
import world_plan as W  # noqa: E402


def test_a_zero_or_missing_side_takes_the_things_usual_size():
    plan = {"parts": [{"kind": "block", "name": "large dark mahogany writing desk with a drawer", "at": [0, 0, 0],
                       "size_m": [1.48, 0.76, 0]},
                      {"kind": "block", "name": "small round side table on a pedestal", "at": [1, 1, 0], "size_m": [0.6]}]}
    W.mend(plan)
    a, b = plan["parts"]
    assert a["size_m"][:2] == [1.48, 0.76] and a["size_m"][2] > 0.5
    assert b["size_m"][0] == 0.6 and len(b["size_m"]) == 3 and all(v > 0 for v in b["size_m"])


def test_an_unknown_thing_keeps_its_fault_and_a_nameless_part_is_named():
    plan = {"parts": [{"kind": "block", "name": "strange contraption", "at": [0, 0, 0], "size_m": [1, 1, 0]},
                      {"kind": "block", "at": [1, 1, 0], "size_m": [1, 1, 1]}]}
    W.mend(plan)
    assert plan["parts"][0]["size_m"] == [1, 1, 0] and plan["parts"][1]["name"]
