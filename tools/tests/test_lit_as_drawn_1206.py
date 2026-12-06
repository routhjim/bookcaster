"""12-06: a room's light is shared as its drawing shows its lights shine. The study's whole light came from the unlit
lamp on its desk (the one thing named a light), its desk top burned white, and its two bright windows gave none.
Run: python tools/tests/test_lit_as_drawn_1206.py"""
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", ""):
    sys.path.insert(0, str(A / sub))
import place_build as PB  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

td = Path(tempfile.mkdtemp())
im = Image.new("RGB", (400, 200), (40, 50, 40))
dr = ImageDraw.Draw(im)
dr.rectangle([300, 20, 340, 120], fill=(250, 250, 250))       # a bright window
dr.rectangle([100, 80, 101, 81], fill=(255, 255, 255))        # a glint on an unlit lamp
im.save(td / "s.png")
boxes = {"s1": [0.74, 0.08, 0.86, 0.62], "s2": [0.22, 0.3, 0.28, 0.6], "s3": [0.4, 0.4, 0.5, 0.5]}
g = PB.bright_areas(td / "s.png", [boxes["s1"], boxes["s2"], None])
assert g[0] > 50 * g[1] > 0 and g[2] == 0.0, g


def room(names, png=td / "s.png"):
    spec = {"_solid_world": {"inside": True, "stage_m": [4.0, 6.0, 2.6]}, "_sheet_png": str(png), "_drawn_boxes": boxes,
            "pieces": [{"id": i, "look": n, "_drawn": True} for i, n in names.items()]}
    lay = {"pieces": [{"id": "s1", "name": "w", "fitted": True, "position": [1.9, 1.0], "z_m": 0.8, "size_m": [0.8, 0.1, 1.4],
                       "facing": [1.0, 0.0]},
                      {"id": "s2", "name": "l", "fitted": True, "position": [-0.5, 0.5], "z_m": 0.76,
                       "size_m": [0.2, 0.2, 0.6], "facing": [0.0, -1.0]}]}
    out = {"size_m": [4.0, 6.0, 2.6], "lights": [{"fill": True, "kelvin": 5200}]}
    return PB.drawn_lights(out, lay, spec), out


got, out = room({"s1": "window, wood frame, white", "s2": "lamp, brass and glass"})
assert [l["of"] for l in got] == ["w"] and got[0]["position"] == [1.55, 1.0, 1.5], got
assert got[0]["lumens"] == round(PB.DRAWN_LM_M2 * 24) and got[0]["kelvin"] == 5200 and not any(l.get("fill") for l in out["lights"])
print("ok the window lights the room, the unlit lamp does not")

# a drawing where nothing shines: its lamps share the light as before, a window gives none
Image.new("RGB", (400, 200), (40, 50, 40)).save(td / "d.png")
got, _ = room({"s1": "window, dark", "s2": "lamp, brass"}, td / "d.png")
assert [l["of"] for l in got] == ["l"] and got[0]["lumens"] == round(PB.DRAWN_LM_M2 * 24), got
# two lit things: by how much each shines
dr.rectangle([88, 60, 111, 100], fill=(255, 240, 200))
im.save(td / "t.png")
got, _ = room({"s1": "window", "s2": "lit oil lamp"}, td / "t.png")
assert [l["of"] for l in got] == ["w", "l"] and got[0]["lumens"] > 3 * got[1]["lumens"] > 0, got
print("ok light shared by what shines")

# a thing of the drawing's own with no fit is left out of a room stood by its fits; the story's pieces stay
ps = [{"id": "s1", "_drawn": True, "source": "a.png"}, {"id": "s3", "_drawn": True, "source": "b.png", "look": "curtain"},
      {"id": "p1", "source": "c.png"}, {"id": "p2"}]
fit = {"things": {"s1": {}, "p1": {}, "s9": {}}}
assert [p["id"] for p in PB.fitted_or_out(ps, fit)] == ["s1", "p1", "p2"]
assert PB.fitted_or_out(ps, None) == ps and PB.fitted_or_out(ps, {"things": {"s1": {}}}) == ps
print("ok an unfitted drawn thing is left out")

# a window or a door the drawing shows, fitted, is built; one only named in words is the building's, as before
import place_layout as L  # noqa: E402
sp = {"pieces": [{"id": "s10", "kind": "work_piece", "look": "window, wood frame, white", "_fitted": True},
                 {"id": "p9", "kind": "work_piece", "look": "window, wood frame, white"}, {"id": "p1", "kind": "desk", "look": "desk"}]}
out, gone = L.take_structure(sp)
assert gone == ["p9"] and [p["id"] for p in out["pieces"]] == ["s10", "p1"], gone
print("ok a fitted window is built")

# another thing a third inside a cut's box is covered in it; one that would cover much of the thing itself is not
sys.path.insert(0, str(A / "scenes"))
import concept as CO  # noqa: E402
bench, stool, rope, cloth = [0.0, 0.604, 0.222, 0.951], [0.187, 0.656, 0.285, 0.856], [0.196, 0.021, 0.252, 0.431], \
    [0.021, 0.02, 0.212, 0.466]
assert CO.others_in(bench, [bench, stool, rope, cloth]) == [stool] and CO.others_in(cloth, [bench, stool, rope, cloth]) == [rope]
assert CO.others_in(stool, [bench, stool]) == [] and CO.others_in([0, 0, 0.4, 0.4], [[0.05, 0.0, 0.4, 0.38]]) == []
print("ok a neighbour partly in a cut is covered")

# the plan's own string of lights goes once the drawing gives its things; the room's beams stay
dr3 = {"drawn": [{"id": f"s{i}", "name": "x", "box": [0, 0, 1, 1]} for i in range(4)]}
pl = {"parts": [{"kind": "room", "name": "r"}, {"kind": "lights", "name": "hanging oil lamps"},
                {"kind": "lantern", "name": "stall lantern"}, {"kind": "pole", "name": "ceiling beam south"}]}
assert [p["name"] for p in PB.plan_less_drawn(pl, dr3, {f"s{i}": 1 for i in range(4)})["parts"]] == ["r", "ceiling beam south"]
print("ok the plan's dressing goes in a drawn room")
