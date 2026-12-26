"""A world plan is not lost to what code can put right (12-26): a size a little outside its kind's range, a deck that
is the stage's one floor and smaller than it, a thing left behind when what it hangs on is moved, and a last resort
that blames the part whose solid stands in the people's middle (never the floor, nor a hull under it)."""
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in ("assets/scenes", "assets/sets", "assets"):
    sys.path.insert(0, str(HERE.parent / d))
import world_plan as W  # noqa: E402

SPEC = {"place": "Ship Deck", "kind": "outdoors", "room": "the open deck of a ship at sea", "pieces": []}


def plan():
    return {"schema": W.WP.SCHEMA, "stage_m": [14, 14, 10], "posts": True,
            "ground": [{"name": "sea", "material": "water", "z_m": -1.2}], "spots": {},
            "parts": [{"kind": "deck", "name": "deck planks", "at": [0, 0, 0], "size_m": [13, 11], "material": "timber"},
                      {"kind": "hull", "name": "ship hull", "at": [0, 0, -1.2], "length_m": 28, "beam_m": 7},
                      {"kind": "mast", "name": "tall mast", "at": [0.5, 0.5, 0], "height_m": 12},
                      {"kind": "garland", "name": "fir garland mast", "from": [0.5, 0.5, 1], "to": [0.5, 0.5, 9]},
                      {"kind": "lantern", "name": "hanging lantern", "at": [0.5, 0.5, 4.2]},
                      {"kind": "stack", "name": "coiled rope", "at": [-4.8, -2.5, 0], "height_m": 0.35},
                      {"kind": "barrel", "name": "wooden barrel", "at": [4.2, 2.2, 0], "height_m": 1}]}


def ok(what, cond):
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        ok.bad = True


ok.bad = False

p = plan()
did = W.mend(p)
rope = next(q for q in p["parts"] if q["name"] == "coiled rope")
ok("a coil 0.35 m high is a stack's least, 0.4 m", rope["height_m"] == 0.4 and any("coiled rope" in d for d in did))
q = plan()
next(x for x in q["parts"] if x["name"] == "coiled rope")["height_m"] = 0.05
W.mend(q)
ok("a size far outside its range is left to be said", next(x for x in q["parts"] if x["name"] == "coiled rope")["height_m"] == 0.05)
q = plan()
next(x for x in q["parts"] if x["name"] == "tall mast")["height_m"] = 100
W.mend(q)
ok("a mast a little over the most is the most", next(x for x in q["parts"] if x["name"] == "tall mast")["height_m"] == 60)

did = W.settle(p, SPEC)
ok("the stage is the deck, its one floor", p["stage_m"][:2] == [13, 11] and any("one floor" in d for d in did))
mast = next(x for x in p["parts"] if x["name"] == "tall mast")
gar = next(x for x in p["parts"] if x["name"] == "fir garland mast")
lan = next(x for x in p["parts"] if x["name"] == "hanging lantern")
ok("the mast is out of the people's middle", (mast["at"][0] ** 2 + mast["at"][1] ** 2) ** 0.5 >= W.clear_r(p))
ok("its garland went with it", gar["from"][:2] == mast["at"][:2] and gar["to"][:2] == mast["at"][:2] and gar["to"][2] == 9)
ok("its lantern went with it", lan["at"][:2] == mast["at"][:2] and lan["at"][2] == 4.2)
ok("the plan has no fault left", W.faults(p, SPEC) == [])

q = plan()
q["ground"].append({"name": "quay", "material": "stone", "z_m": 0})
W.settle(q, SPEC)
ok("a place with ground at its floor's height keeps its stage", q["stage_m"][:2] == [14, 14])
q = plan()
q["parts"][0]["size_m"] = [3, 3]
ok("a deck too small to be the floor is not the stage", W.floor_stage(q) is None)

# the last resort: a garland's post in the middle is the garland's
r = plan()
r["parts"] = [x for x in r["parts"] if x["name"] in ("deck planks", "ship hull", "wooden barrel")]
r["parts"][0]["size_m"] = [14, 14]
r["parts"] += [{"kind": "garland", "name": "festive garland", "from": [-2.5, 0, 1.0], "to": [0, 0, 1.0]},
               {"kind": "garland", "name": "festive garland", "from": [3, 5, 1.0], "to": [5, 5, 1.0]}]
fl = W.faults(r, SPEC)
ok("a post in the people's middle is a fault", len(fl) == 1 and fl[0].startswith("a solid at [0, 0]"))
less = W.without_faulty(copy.deepcopy(r), fl, SPEC)
names = [x["name"] for x in (less or {}).get("parts") or []]
ok("the plan is built without that garland alone",
   names == ["deck planks", "ship hull", "wooden barrel", "festive garland"] and W.faults(less, SPEC) == [])

sys.exit(1 if ok.bad else 0)
