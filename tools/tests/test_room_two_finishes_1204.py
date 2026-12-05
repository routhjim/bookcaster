"""12-04: the Baker Street study's walls were one texture cut from its stone chimney breast and its floor one cut
from its rug: a room's surfaces were cut from fixed parts of its sheet, whatever stood there, and a wall had one
finish. Now they are cut where the sheet was seen to show them bare, and a wall with panelling under its paper
has a lower band of its own. Run: python tools/tests/test_room_two_finishes_1204.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "", "places", "scenes"):
    sys.path.insert(0, str(A / sub))
import world_parts as WP  # noqa: E402
import world_land as WL  # noqa: E402
import world_plan as WPL  # noqa: E402
sys.path.insert(0, str(A / "sets"))
import place_build as PB  # noqa: E402
import concept as CO  # noqa: E402

# a wall with a lower band: every stretch below 1 m is the band's, above it the wall's; none crosses the line
o = WP._Out()
WP.room(o, {"name": "r", "at": [0, 0, 0], "size_m": [8, 6, 3.2], "wall": "w", "floor": "f", "roof": "none",
            "windows": [{"side": "east", "at_m": 0, "width_m": 1.0, "z_m": 0.8, "height_m": 1.5}],
            "dado": {"material": "low", "height_m": 1.0}})
walls = [b for b in o.structure if "_wall_" in b["name"]]
lows = [b for b in walls if b["material"] == "low"]
highs = [b for b in walls if b["material"] == "w"]
assert lows and highs
assert all(b["base"][2] + b["size_m"][2] <= 1.0 + 1e-6 for b in lows), lows
assert all(b["base"][2] >= 1.0 - 1e-6 for b in highs), highs
# (under the window: the sill's stretch, 0-0.8, is all band)
assert any(abs(b["size_m"][2] - 0.8) < 1e-6 and b["material"] == "low" for b in walls)
# without one: one finish, as before
o2 = WP._Out()
WP.room(o2, {"name": "r", "at": [0, 0, 0], "size_m": [8, 6, 3.2], "wall": "w", "roof": "none"})
assert {b["material"] for b in o2.structure if "_wall_" in b["name"]} == {"w"}

# where the sheet shows them bare: the boxes (x0, y0, x1, y1) become the parts (x0, x1, y0, y1)
p = WL.bare_parts({"wall": [0.05, 0.2, 0.15, 0.4], "low": [0.0, 0.6, 0.1, 0.75], "floor": [0.0, 0.8, 0.2, 0.95],
                   "two": True})
assert p["wall"] == (0.05, 0.15, 0.2, 0.4) and p["low"] == (0.0, 0.1, 0.6, 0.75) and p["floor"] == (0.0, 0.2, 0.8, 0.95)
assert p["roof"] == WL.ROOM_PARTS["roof"]
# no second finish seen: no band; nothing seen: the fixed parts
assert "low" not in WL.bare_parts({"low": [0.0, 0.6, 0.1, 0.75], "two": False})
assert WL.bare_parts(None) == WL.ROOM_PARTS

# the finish takes a band where a lower swatch was cut
plan = {"parts": [{"kind": "room", "name": "r", "at": [0, 0, 0], "size_m": [8, 6, 3.2]}], "ground": []}
f = WL.finish_room(plan, {}, {"wall": "#806040"}, {"wall": {"texture": "w.png", "tile_m": 1.0},
                                                   "low": {"texture": "l.png", "tile_m": 0.8}})
room = f["parts"][0]
assert room["dado"] == {"material": "room_wall_low", "height_m": WL.DADO_M}
assert f["materials"]["room_wall_low"]["texture"] == "l.png"
assert "dado" not in WL.finish_room(plan, {}, {"wall": "#806040"}, {"wall": {"texture": "w.png", "tile_m": 1}})["parts"][0]

# the bare read: its answers as boxes, and whether the walls have two finishes
import tempfile
from PIL import Image
tmpd = Path(tempfile.mkdtemp())
pic = tmpd / "sheet.png"
Image.new("RGB", (800, 450), (180, 160, 120)).save(pic)
ans = {"bare": {"wall": "[50, 200, 400, 600]", "low": "none", "floor": "[0, 700, 500, 990]"}, "two": {"two": "Yes."},
       "wall": {"plain": "Yes"}, "floor": {"plain": "No, a rug."}}
r = CO.read_bare(pic, lambda asks: {a["id"]: ans.get(a["id"].split("|")[0] if "|" in a["id"] and a["id"].split("|")[1] == "0"
                                                       else a["id"], {"plain": "no"}) for a in asks})
# (the wall's patch was seen plain: kept; the floor's was a rug: none; no lower band was found)
assert r["wall"] == [0.05, 0.2, 0.4, 0.6] and r["low"] is None and r["floor"] is None, r
assert r["two"] is True and r["checked"] == CO.BARE_REV
# checked and none: no swatch is cut there
assert "floor" not in WL.bare_parts(r) and "wall" in WL.bare_parts(r)

# no bare patch: the drawing's words name the surface
said = ("Overhead, dark timber beams cross the ceiling. The walls are covered in dark wood paneling, the floor is "
        "polished dark oak, and the roof consists of exposed heavy timber beams.")
assert WL.said_finish(said, "wall") == "timber" and WL.said_finish(said, "floor") == "planks"
assert WL.said_finish("The walls are papered in green, the floor is of stone flags.", "wall") == "plaster"
assert WL.said_finish("The walls are papered in green, the floor is of stone flags.", "floor") == "stone"
g = WL.finish_room(plan, {"said": said, "bare": {"checked": True, "two": False}}, {"wall": "#806040"},
                   {"roof": {"texture": "r.png", "tile_m": 1.0}})
assert g["materials"]["room_wall"]["like"] == "timber" and g["materials"]["room_floor"]["like"] == "planks", g["materials"]
assert "texture" not in g["materials"]["room_wall"] and "color" not in g["materials"]["room_wall"]
# two finishes seen and neither cut: paper above, panelling below
g2 = WL.finish_room(plan, {"said": "", "bare": {"checked": True, "two": True}}, {}, {})
assert g2["parts"][0]["dado"]["material"] == "room_wall_low" and g2["materials"]["room_wall_low"]["like"] == "timber"

# the plan is not asked again for it: the bare boxes are no input of the plan
c = {"shows": ["desk"], "said": "a study"}
assert WPL.inputs_key({}, c, "", "", "") == WPL.inputs_key({}, dict(c, bare={"wall": [0, 0, 1, 1]}), "", "", "")
print("ok")

# a floor cut from the drawing is laid as the material its words name, in the patch's colour, not as the patch
fl = tmpd / "floor.png"
Image.new("RGB", (64, 64), (120, 80, 50)).save(fl)
g3 = WL.finish_room(plan, {"said": said, "bare": {"checked": True}}, {},
                    {"floor": {"texture": str(fl), "tile_m": 0.6}, "wall": {"texture": "w.png", "tile_m": 1.0}})
m3 = g3["materials"]["room_floor"]
assert m3["like"] == "planks" and "texture" not in m3 and m3["color"].startswith("#"), m3
assert g3["materials"]["room_wall"]["texture"] == "w.png"         # (a wall faces the viewer: its patch is laid)
print("ok floor")

# a room's windows are glazed: a pane of daylight in each (dark at night), its sash and bars over it
o3 = WP._Out()
WP.room(o3, {"name": "r", "at": [0, 0, 0], "size_m": [5, 4, 3], "wall": "w", "roof": "none",
             "windows": [{"side": "west", "at_m": 0.5, "width_m": 1.0, "z_m": 0.8, "height_m": 1.5}]})
panes = [b for b in o3.structure if b["name"] == "r_window_west"]
bars = [b for b in o3.structure if b["name"] == "r_window_west_bar"]
assert len(panes) == 1 and panes[0]["material"] == "window_day" and len(bars) == 6, (panes, len(bars))
assert abs(panes[0]["base"][0] - (-2.5 - WP.ROOM_WALL_M / 2)) < 1e-3 and abs(panes[0]["base"][1] - 0.5) < 1e-3
o4 = WP._Out()
o4.night = True
WP.room(o4, {"name": "r", "at": [0, 0, 0], "size_m": [5, 4, 3], "wall": "w", "roof": "none",
             "windows": [{"side": "east", "width_m": 1.0, "z_m": 0.8, "height_m": 1.5}]})
assert next(b for b in o4.structure if b["name"] == "r_window_east")["material"] == "window_dark"
print("ok windows")
# by day each window lets daylight in: a panel of light on it facing into the room; at night none
lw = [l for l in o3.lights if l["type"] == "rect"]
assert len(lw) == 1 and lw[0]["toward"][0] > lw[0]["position"][0] and lw[0]["size_m"] == [1.0, 1.5], lw
assert not [l for l in o4.lights if l["type"] == "rect"]
print("ok daylight")
# a room's finish is read from its statement, not the first sentence naming a wall; with the colour it names
said2 = ("Against the back wall stands a bookcase; to its right, built into the wall, a stone fireplace. The walls "
         "are papered in a dark green pattern, the floor is wide oak boards beneath the rug, and the ceiling is plain "
         "white plaster with a simple cornice moulding.")
assert WL.said_finish(said2, "wall") == "plaster" and WL.said_finish(said2, "floor") == "planks"
assert WL.said_finish(said2, "roof") == "plaster"
c_ = WL.said_colour(said2, "wall")
assert c_ and int(c_[3:5], 16) > int(c_[1:3], 16) and int(c_[3:5], 16) < 120, c_      # (a dark, muted green)
assert WL.said_colour(said2, "floor")                                              # ("oak" is a floor's colour)
g5 = WL.finish_room(plan, {"said": said2, "bare": {"checked": True}}, {}, {})
assert g5["materials"]["room_wall"]["color"] == c_ and g5["materials"]["room_roof"]["like"] == "plaster"
print("ok statement")
# 12-05: a compound colour is both its words: "grey-brown" planks are browner than "grey" ones, and stone "in grey
# and tan" warmer; a dark patch of the named hue is still it (the drawing's light sets its lightness)
gb = WL.said_colour("The walls are bare rough-hewn timber planks, grey-brown, with adze marks.", "wall")
gr = WL.said_colour("The walls are bare timber planks, grey, with adze marks.", "wall")
gt = WL.said_colour("The walls are rough stone in grey and tan.", "wall")
assert gb != gr and int(gb[1:3], 16) > int(gb[5:7], 16), (gb, gr)       # (warmer: more red than blue)
assert int(gt[1:3], 16) > int(gt[5:7], 16), gt
assert WL._lab_dist("#1f1b14", gb, WL.FREE_NEAR_L) <= WL.FREE_NEAR_DE      # (the hall's planks in shadow)
assert WL._lab_dist("#dfd8ce", c_, WL.FREE_NEAR_L) > WL.FREE_NEAR_DE       # (a white window frame is no green paper)
print("ok compound")
# from a step with no pieces table on its path (the world plan's), the colour is still found; a ceiling the words
# call plaster is plaster, in its patch's colour
import subprocess as _sp
code = ("import sys; sys.path.insert(0, %r); import world_land as W; "
        "print(W.said_colour('The walls are papered in a dark green pattern.', 'wall'))" % str(A / "scenes"))
outc = _sp.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
assert outc.startswith("#"), outc
g6 = WL.finish_room(plan, {"said": said2, "bare": {"checked": True}}, {}, {"roof": {"texture": str(fl), "tile_m": 1.0}})
assert g6["materials"]["room_roof"]["like"] == "plaster" and "texture" not in g6["materials"]["room_roof"], g6["materials"]
print("ok path")
# the judge's patch refused (a candlestick in it), an even patch of the wall seen plain: that one is cut
ans3 = {"bare": {"wall": "[50, 200, 400, 600]", "low": "none", "floor": "none"}, "two": {"two": "no"}}
def judge3(asks):
    out = {}
    for a in asks:
        if a["id"] in ans3:
            out[a["id"]] = ans3[a["id"]]
        elif a["id"] == "wall|0":
            out[a["id"]] = {"plain": "No, a candlestick."}
        elif a["id"].startswith("wall|"):
            out[a["id"]] = {"plain": "Yes."}
        else:
            out[a["id"]] = {"plain": "no"}
    return out
r3 = CO.read_bare(pic, judge3)
assert r3["wall"] and r3["wall"] != [0.05, 0.2, 0.4, 0.6] and r3["floor"] is None, r3
print("ok tries")
# a room's wall cut by construction: the evenest patch clear of every box the sheet shows (its pieces, its windows)
from PIL import ImageDraw as _D
wp = tmpd / "wall_sheet.png"
im_ = Image.new("RGB", (1000, 600), (70, 90, 60))                        # (the green paper)
dr_ = _D.Draw(im_)
for x in range(100, 400, 12):                                            # (an unboxed bookcase's dark spines...)
    dr_.rectangle([x, 40, x + 6, 300], fill=(40, 25, 15))
dr_.rectangle([500, 60, 620, 300], fill=(200, 180, 60))                  # (...and a boxed brass thing)
im_.save(wp)
got_ = WL.free_patch(wp, WL.ROOM_PARTS_WALL_BAND, [[0.5, 0.1, 0.62, 0.5]], tmpd / "wf.png")
px_ = Image.open(got_[0]).convert("RGB").resize((8, 8)).getpixel((4, 4))
assert abs(px_[0] - 70) < 15 and abs(px_[1] - 90) < 15, px_                # (the paper, not the books nor the brass)
pw = PB.bare_walls({"parts": [{"kind": "room", "size_m": [5, 4, 3]}], "materials": {"room_wall": {"like": "plaster"}}},
                   {"_sheet_png": str(wp)}, {"boxes": {"p1": [0.5, 0.1, 0.62, 0.5]}})
assert pw["materials"]["room_wall"]["preset"] == "picture" and pw["materials"]["room_wall"]["texture"]
print("ok free wall")
# the floor cut only where it is the colour the drawing's words name for it (not an unboxed curtain's hem)
(tmpd / "world_sheet.said.txt").write_text("A room. The floor is wide oak boards.")
fs = tmpd / "world_sheet.png"
_fi = Image.new("RGB", (1000, 600), (70, 90, 60))
_D.Draw(_fi).rectangle([0, 430, 1000, 600], fill=(110, 20, 30))          # (a burgundy hem across the floor)
_fi.save(fs)
pf = PB.bare_walls({"parts": [{"kind": "room", "size_m": [5, 4, 3]}], "materials": {"room_wall": {"like": "plaster"},
                                                                                    "room_floor": {"like": "planks"}}},
                   {"_sheet_png": str(fs)}, {"boxes": {"p1": [0.5, 0.1, 0.62, 0.5]}})
assert pf["materials"]["room_floor"] == {"like": "planks"}, pf["materials"]["room_floor"]
_D.Draw(_fi).rectangle([0, 430, 1000, 600], fill=(150, 120, 90))         # (oak boards: taken)
_fi.save(fs)
pf = PB.bare_walls({"parts": [{"kind": "room", "size_m": [5, 4, 3]}], "materials": {"room_wall": {"like": "plaster"},
                                                                                    "room_floor": {"like": "planks"}}},
                   {"_sheet_png": str(fs)}, {"boxes": {"p1": [0.5, 0.1, 0.62, 0.5]}})
assert pf["materials"]["room_floor"].get("texture"), pf["materials"]["room_floor"]
print("ok free floor")
# the wall cut only where it is the colour its words name: not an unboxed window's pale glass at the picture's edge
(tmpd / "world_sheet.said.txt").write_text("A room. The walls are papered in a dark green pattern.")
_wi = Image.new("RGB", (1000, 600), (60, 80, 50))
_dw = _D.Draw(_wi)
for x in range(0, 880, 9):                                                # (the paper's pattern: uneven)
    _dw.rectangle([x, 0, x + 3, 600], fill=(40, 60, 35))
_dw.rectangle([880, 0, 1000, 600], fill=(230, 228, 222))                 # (the pale window: the evenest patch)
_wi.save(fs)
pw2 = PB.bare_walls({"parts": [{"kind": "room", "size_m": [5, 4, 3]}], "materials": {"room_wall": {"like": "plaster"}}},
                    {"_sheet_png": str(fs)}, {"boxes": {"p1": [0.5, 0.1, 0.62, 0.5]}})
_px = Image.open(pw2["materials"]["room_wall"]["texture"]).convert("RGB").resize((8, 8)).getpixel((4, 4))
assert _px[1] < 120, _px                                                  # (the green paper, not the window)
print("ok free wall near its colour")
# a ceiling finished "as the walls" wears the walls' material
(tmpd / "world_sheet.said.txt").write_text("A room. The floor is wide oak boards. The ceiling is low, finished in the same grey wood as the walls.")
pr = PB.bare_walls({"parts": [{"kind": "room", "size_m": [5, 4, 3]}], "materials": {"room_wall": {"like": "plaster"},
                    "room_floor": {"like": "planks"}, "room_roof": {"like": "plaster", "color": "#463c28"}}},
                   {"_sheet_png": str(fs)}, {"boxes": {"p1": [0.5, 0.1, 0.62, 0.5]}})
assert pr["materials"]["room_roof"] == pr["materials"]["room_wall"], pr["materials"]
print("ok roof as walls")
# the cut wall tile is brought to the lightness of the bare wall of its own hue (a lamp's glow on it taken off)
lw = tmpd / "lit_sheet.png"
_li = Image.new("RGB", (1000, 600), (90, 90, 88))                          # (grey walls...)
_ld = _D.Draw(_li)
_ld.rectangle([600, 40, 760, 200], fill=(150, 148, 140))                   # (...one patch lit by a sconce)
for x in range(60, 300, 12):
    _ld.rectangle([x, 40, x + 6, 300], fill=(60, 35, 20))                  # (and an unboxed bookcase's spines)
_li.save(lw)
import random as _r
_px = _li.load()
for _ in range(60000):                                                     # (a little grain: the lit patch is the evenest)
    x_, y_ = _r.randrange(1000), _r.randrange(600)
    if not (600 <= x_ <= 760 and 40 <= y_ <= 200):
        c_ = _px[x_, y_]; _px[x_, y_] = tuple(max(0, min(255, v + _r.randint(-25, 25))) for v in c_)
_li.save(lw)
gl = WL.free_patch(lw, WL.ROOM_PARTS_WALL_BAND, [[0.5, 0.6, 0.55, 0.65]], tmpd / "lit.png")
pc_ = WL.patch_colour(gl[0])
assert int(pc_[1:3], 16) < 120, pc_                                         # (not the sconce's 150)
print("ok wall middle")
# a doorway has its door in it, closed, in the wall's material (an open one does not)
od = WP._Out()
WP.room(od, {"name": "r", "at": [0, 0, 0], "size_m": [4, 7, 2.6], "wall": "w", "roof": "none",
             "doors": [{"side": "north", "at_m": 1.2, "width_m": 0.8, "height_m": 2.0},
                       {"side": "east", "at_m": 0, "width_m": 1.0, "height_m": 2.0, "open": True}]})
leaves = [b for b in od.structure if "_door_" in b["name"]]
assert len(leaves) == 1 and leaves[0]["name"].endswith("north") and leaves[0]["material"] == "w", leaves
print("ok door leaf")
# 12-05: a wall's patch is not cut from deep shadow (the forge's stone walls were cut from its doorway's dark)
from PIL import Image as _Im, ImageDraw as _Dr  # noqa: E402
import tempfile as _tf  # noqa: E402
_d = Path(_tf.mkdtemp())
_im = _Im.new("RGB", (800, 450), (150, 140, 125))
_dr = _Dr.Draw(_im)
for _y in range(0, 450, 9):                       # (a stony grain on the lit wall: less even than the dark)
    _dr.line((0, _y, 800, _y + 4), fill=(135, 126, 112))
_dr.rectangle((40, 30, 200, 250), fill=(12, 11, 10))          # (a doorway's dark, perfectly even)
_im.save(_d / "s.png")
_g = WL.free_patch(_d / "s.png", WL.ROOM_PARTS_WALL_BAND, [], _d / "w.png", near="#848484")
assert _g and sum(_Im.open(_g[0]).convert("L").resize((1, 1)).getpixel((0, 0)) for _ in [0]) > 60, _g
print("ok not shadow")
