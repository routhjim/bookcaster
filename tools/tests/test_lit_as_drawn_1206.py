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


def room(names, png=td / "s.png", soft=False):
    spec = {"_solid_world": {"inside": True, "stage_m": [4.0, 6.0, 2.6]}, "_sheet_png": str(png), "_drawn_boxes": boxes,
            "pieces": [{"id": i, "look": n, "_drawn": True} for i, n in names.items()]}
    lay = {"pieces": [{"id": "s1", "name": "w", "fitted": True, "position": [1.9, 1.0], "z_m": 0.8, "size_m": [0.8, 0.1, 1.4],
                       "facing": [1.0, 0.0]},
                      {"id": "s2", "name": "l", "fitted": True, "position": [-0.5, 0.5], "z_m": 0.76,
                       "size_m": [0.2, 0.2, 0.6], "facing": [0.0, -1.0]}]}
    out = {"size_m": [4.0, 6.0, 2.6], "lights": [{"fill": True, "kelvin": 5200}]}
    got = PB.drawn_lights(out, lay, spec)
    return (got if soft else [l for l in got if not l.get("soft")]), out


got, out = room({"s1": "window, wood frame, white", "s2": "lamp, brass and glass"})
assert [l["of"] for l in got] == ["w"] and got[0]["position"] == [1.55, 1.0, 1.5], got
assert got[0]["lumens"] == round(PB.DRAWN_LM_M2 * 24) and got[0]["kelvin"] == 5200 and not any(l.get("fill") for l in out["lights"])
print("ok the window lights the room, the unlit lamp does not")

# a drawing where nothing shines: its lamps share the light as before, a window gives none
Image.new("RGB", (400, 200), (40, 50, 40)).save(td / "d.png")
got, _ = room({"s1": "window, dark", "s2": "lamp, brass"}, td / "d.png")
assert [l["of"] for l in got] == ["l"] and got[0]["lumens"] == round(PB.DRAWN_LM_M2 * 24), got   # (no flame: all its own)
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

# a fit on next to none of its outline is no fit: the drawn thing is left out
ps2 = [{"id": "s1", "_drawn": True, "source": "a.png"}, {"id": "s13", "_drawn": True, "source": "b.png", "look": "tool"},
       {"id": "p7", "source": "c.png"}]
f2 = {"things": {"s1": {"iou": 0.7}, "s13": {"iou": 0.165}, "p7": {"iou": 0.1}, "x": {}}}
assert [p["id"] for p in PB.fitted_or_out(ps2, f2)] == ["s1", "p7"]
print("ok a poor fit is no fit")

# a flame's light is a flame's colour, whatever the drawing's
Image.new("RGB", (400, 200), (90, 90, 90)).save(td / "g.png")
got, _ = room({"s1": "window, dark", "s2": "oil lamp, brass with amber flame"}, td / "g.png")
assert got[0]["of"] == "l" and got[0]["kelvin"] == PB.FLAME_K, got
print("ok a flame is warm")

# the drawing's scale by its words: one voice a name
dpt = {"drawn": [{"id": f"w{i}", "name": "window", "said_m": 1.0, "said_dim": "h"} for i in range(4)] +
       [{"id": "t", "name": "throne", "said_m": 1.5, "said_dim": "h"}, {"id": "r", "name": "round table", "said_m": 1.0},
        {"id": "g", "name": "rug", "said_m": 2.0}]}
ftt = {"things": {**{f"w{i}": {"size_m": [0.1, 0.03, 0.3]} for i in range(4)}, "t": {"size_m": [0.8, 0.6, 1.5]},
                  "r": {"size_m": [0.74, 0.74, 0.57]}, "g": {"size_m": [1.3, 0.9, 0.02]}}}
k = PB.said_scale(dpt, ftt)
assert 1.3 < k < 1.6, k
print("ok one voice a name")

# the many of one name are made once, from the largest of their pictures
import tempfile as _tf  # noqa: E402
tdm = Path(_tf.mkdtemp())
srcs = {}
for i in range(4):
    (tdm / f"s{i}.png").write_bytes(b"x")
    srcs[f"s{i}"] = str(tdm / f"s{i}.png")
dm = {"drawn": [{"id": "s0", "name": "hanging lamp", "box": [0.1, 0.1, 0.14, 0.2]}, {"id": "s1", "name": "hanging lamp", "box": [0.2, 0.1, 0.26, 0.24]},
                {"id": "s2", "name": "hanging lamp", "box": [0.3, 0.1, 0.33, 0.18]}, {"id": "s3", "name": "amphora", "box": [0.5, 0.5, 0.6, 0.7]}]}
got = {p["id"]: p["source"] for p in PB.drawn_pieces({"pieces": []}, dm, srcs)}
assert got == {"s0": srcs["s1"], "s1": srcs["s1"], "s2": srcs["s1"], "s3": srcs["s3"]}, got
assert [(t["name"], t["n"]) for t in CO.sheet_inventory(["storage locker; about 12; middle distance; right; about 1 m tall; metal"])] == [("storage locker", 12)]
print("ok the many of one name are made once")

# a flame-lit room: its flames carry half its light, a soft light under the ceiling the rest in the drawing's colour;
# a burning fire lights its room, a cold hearth does not
fi = _I.new("RGB", (400, 200), (60, 60, 60)) if "_I" in globals() else Image.new("RGB", (400, 200), (60, 60, 60))
ImageDraw.Draw(fi).rectangle([300, 60, 330, 90], fill=(230, 90, 30))      # coals
ImageDraw.Draw(fi).rectangle([95, 70, 100, 76], fill=(255, 250, 240))     # a lamp's flame
fi.save(td / "f.png")
got, _ = room({"s1": "stone fireplace with burning fire", "s2": "oil lamp, brass"}, td / "f.png", soft=True)
src = [l for l in got if not l.get("soft")]
assert [l["of"] for l in src] == ["w", "l"] and src[0]["kelvin"] == PB.FIRE_K and all(l.get("flame") for l in src), src
assert src[0]["lumens"] > 3 * src[1]["lumens"] and src[0]["position"][2] < 0.8 + 0.6 * 1.4 + 0.3   # (over its coals)
sof = [l for l in got if l.get("soft")]
assert sof and abs(sum(l["lumens"] for l in sof) - sum(l["lumens"] for l in src)) <= 4 and not sof[0].get("flame")
assert abs(sum(l["lumens"] for l in got) - PB.DRAWN_LM_M2 * 24) <= 6
Image.new("RGB", (400, 200), (60, 60, 60)).save(td / "c.png")
got, _ = room({"s1": "fireplace, marble", "s2": "oil lamp, brass"}, td / "c.png")
assert [l["of"] for l in got] == ["l"], got
print("ok a fire lights its room, flames keep their colour")

# a cold fireplace of pale stone, bright in the drawing, is no fire
pm = Image.new("RGB", (400, 200), (60, 60, 60))
ImageDraw.Draw(pm).rectangle([300, 20, 340, 120], fill=(240, 235, 225))
ImageDraw.Draw(pm).rectangle([95, 70, 100, 76], fill=(255, 250, 240))
pm.save(td / "m.png")
got, _ = room({"s1": "fireplace, marble, cream", "s2": "oil lamp, brass"}, td / "m.png")
assert [l["of"] for l in got] == ["l"], got
print("ok a pale cold fireplace is no fire")

# a burning fire is built where its drawing has it burn: a bed of coals and flames over it, its light over them
r = PB.ember_rect(td / "f.png", boxes["s1"])
assert r and 0.05 < r[0] < r[2] < 0.75 and 0.4 < r[1] < r[3] < 0.75, r
assert PB.ember_rect(td / "c.png", boxes["s1"]) is None
got, out = room({"s1": "stone fireplace with burning fire", "s2": "oil lamp, brass"}, td / "f.png")
st = out["structure"]
bed = [e for e in st if e["kind"] == "ball"]
assert len(bed) == 1 and bed[0]["material"] == "glow_ember" and len([e for e in st if e["kind"] == "cone"]) == PB.TONGUES
assert out["materials"]["glow_ember"]["preset"] == "emissive" and out["materials"]["glow_tongue"]["nits"] > 0
# (the thing faces +x from x 1.9: seen edge on, 0.1 across; up it where the coals are, 0.8 + (1 - 0.54) x 1.4)
assert abs(bed[0]["center"][0] - 1.9) < 0.1 and abs(bed[0]["center"][1] - 1.0) < 0.01 and 1.25 < bed[0]["center"][2] < 1.5, bed
assert got[0]["position"][2] == round(bed[0]["center"][2] + 0.25, 3) and all(e["base"][2] > bed[0]["center"][2] for e in st if e["kind"] == "cone")
got, out = room({"s1": "fireplace, marble", "s2": "oil lamp, brass"}, td / "c.png")
assert not out.get("structure"), out.get("structure")
print("ok a burning fire has its coals and flames, a cold one none")

# a room's light spreads: its lights' bounce and the view's settings, a kit's own kept, SET_POST over all
import os  # noqa: E402
o = {"structure": [{"kind": "ceiling"}], "post": {"bloom": 0.25, "pp": {"lumen_scene_detail": 1.0}}}
p = PB.room_post(o)
assert p["bounce"] == PB.ROOM_POST["bounce"] and p["bloom"] == 0.25 and p["pp"]["lumen_scene_detail"] == 1.0
assert p["pp"]["local_exposure_shadow_contrast_scale"] == PB.ROOM_POST["pp"]["local_exposure_shadow_contrast_scale"]
assert "bounce" not in PB.room_post({"structure": [{"kind": "floor"}]})
os.environ["SET_POST"] = '{"bounce": 4, "pp": {"film_toe": 0.4}}'
p = PB.room_post({"structure": [{"kind": "box", "name": "room_roof"}]})
assert p["bounce"] == 4 and p["pp"]["film_toe"] == 0.4 and "lumen_scene_detail" in p["pp"]
del os.environ["SET_POST"]
print("ok a room's light spreads")
