"""A place in the open built from its drawing is not dressed with what the drawing does not show, and a flock's
stand-in animals are the distance's. (12-26: the shepherds' fields in Roman Judea were hung with garlands of greenery
and red berries, and twelve sheep of white balls on pegs stood at the camera's feet.)"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(HERE / "sets"))
sys.path.insert(0, str(HERE / "scenes"))
import place_build as PB   # noqa: E402
import world_parts as WP   # noqa: E402

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


PARTS = [{"kind": "garland", "name": "garland", "from": [5, 2, 3.0], "to": [5, -3, 3.0]},
         {"kind": "lights", "name": "string of lights", "from": [0, 2, 3.0], "to": [3, 2, 3.0]},
         {"kind": "sheaf", "name": "bundled straw", "at": [1, 1, 0]},
         {"kind": "pole", "name": "wooden post", "at": [5, 2, 0], "to": [5, 2, 2.5]},
         {"kind": "cover", "name": "cover_near_left"},
         {"kind": "lantern", "name": "lantern", "at": [5, 2, 2.2]}]

with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    png = d / "world_sheet.png"
    png.write_bytes(b"")
    said = d / "world_sheet.said.txt"
    plan = {"parts": [dict(p) for p in PARTS]}
    sp = {"_sheet_png": str(png)}
    check("no words of the drawing: the plan as it is", PB.drawn_hangings(plan, sp)["parts"] == plan["parts"])
    said.write_text("A tall wooden pole supports a draped banner. A wooden stake holds a hanging iron lantern. "
                    "Bundles of barley stalks lie on the earth by a fire pit.")
    kinds = [p["kind"] for p in PB.drawn_hangings(plan, sp)["parts"]]
    check("a garland the drawing does not show is not hung", "garland" not in kinds)
    check("nor a string of lights", "lights" not in kinds)
    check("the rest is the plan's own, judged by no word", kinds == ["sheaf", "pole", "cover", "lantern"])
    said.write_text("Fir garlands with red bows run along both rails of the deck.")
    kinds = [p["kind"] for p in PB.drawn_hangings(plan, sp)["parts"]]
    check("a garland the drawing shows is hung", "garland" in kinds and "lights" not in kinds)
    said.write_text("A wreath of holly hangs over the door, and a string of lights crosses the yard.")
    kinds = [p["kind"] for p in PB.drawn_hangings(plan, sp)["parts"]]
    check("greenery hung up by another name keeps the plan's garland", "garland" in kinds)
    check("lights the drawing shows are strung", "lights" in kinds)
    check("a thing the picture's judge saw counts as shown",
          "garland" in [p["kind"] for p in PB.drawn_hangings(plan, {"_sheet_shows": ["a garland"], "_sheet_png": str(d / "x.png")})["parts"]])


def flock_solids(area, count=12):
    plan = {"schema": WP.SCHEMA, "stage_m": [14, 14, 8], "ground": [{"name": "ground", "material": "earth"}],
            "parts": [{"kind": "flock", "name": "flock of sheep", "area": area, "count": count, "height_m": 0.7,
                       "material": "wool"}]}
    b = WP.build(plan)
    return [s for s in b["structure"] if str(s.get("name")) == "flock of sheep_head"]     # (one head an animal)


def middle(s):
    c = s.get("center") or s.get("at") or s.get("from") or [0, 0, 0]
    return (float(c[0]) ** 2 + float(c[1]) ** 2) ** 0.5


near = flock_solids([[-8, -8], [8, -2]])
check("a flock laid over the stage's front builds no ball animals there", len(near) == 0)
far = flock_solids([[-60, 30], [60, 80]])
check("a flock in the distance is built", len(far) == 12)
check("... every one of them far from the stage", all(middle(s) >= WP.FLOCK_NEAR_M for s in far))
mixed = flock_solids([[-10, 0], [10, 60]], count=10)
check("one that reaches the stage stands only on its far part", bool(mixed) and all(middle(s) >= WP.FLOCK_NEAR_M for s in mixed))
sys.exit(0 if ok else 1)
