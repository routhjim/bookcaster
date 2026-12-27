"""A place's drawing must show the story's own fixed things (12-27): a temple gate's drawing was a village street
with a plain doorway, and its "tall paired bronze temple doors" were made from words 6 m high and stood in the
street. The drawing is asked whether it shows them and drawn again when it does not, in the open as in a room."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "scenes"))
import concept as CO            # noqa: E402

fails = []


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name, why if not ok else "")
    if not ok:
        fails.append(name)


spec = {"pieces": [{"id": "p1", "kind": "landmark", "look": "Temple doors: tall paired bronze doors, dark brown metal."},
                   {"id": "p2", "kind": "bench", "look": "stone bench, plain", "phrases": ["on the bench by the gate"]},
                   {"id": "p3", "kind": "jar", "look": "clay jar"},
                   {"id": "b1", "kind": "bystander", "look": "a worshipper", "phrases": ["x"]}]}
th = CO.fixed_things(spec)
check("the story's fixed things: its landmarks and the pieces people are put at, by their looks; no bystander, no loose jar",
      th == ["Temple doors: tall paired bronze doors, dark brown metal", "stone bench, plain"], th)
q = CO.room_asks({"things": th, "at": [], "people": 9, "crowd": "many", "open": True})
check("in the open the drawing is asked for each fixed thing, and not for floor room",
      sorted(q) == ["thing0", "thing1"] and "tall paired bronze doors" in q["thing0"][0] and "whole and clear to see" in q["thing0"][1], q)
qr = CO.room_asks({"things": th, "at": [], "people": 9, "crowd": "many"})
check("in a room it is asked for them and for its floor as before", "thing0" in qr and "floor" in qr, sorted(qr))
check("a place with no such thing is asked nothing new", not any(k.startswith("thing") for k in CO.room_asks({"at": [], "people": 1})))
seen = []
def judge(items):
    seen.extend(items[0]["ask"])
    return {"room": {k: ("no, only a plain doorway" if k == "thing0" else "yes") for k in items[0]["ask"]}}
r = CO.room_for("sheet.png", {"things": th, "at": [], "open": True}, judge)
check("a drawing that lacks one is told so in the words a new drawing is asked with",
      r["lacks"] == ["Temple doors: tall paired bronze doors, dark brown metal, whole and clear to see, a main thing of the place"], r["lacks"])
sys.exit(print("all passed") if not fails else f"{len(fails)} failed")
