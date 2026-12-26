"""A surface drawn as a seamless tile is worn as it is drawn: the engine's break of a cut patch's repeat (the
picture read again larger, mixed in by half) is not laid over it. (12-26: the stable's wall, drawn as rubble
stone and laid as a tile, stood in the engine as brown blotches with no stone: every drawn room's walls and floor.)"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(HERE / "sets"))
sys.path.insert(0, str(HERE / "scenes"))
import place_build as PB   # noqa: E402
import presets as PR       # noqa: E402

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


from PIL import Image  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    png = d / "world_sheet.png"
    Image.new("RGB", (640, 360), (120, 100, 80)).save(png)
    sw = d / "world_sheet_swatches"
    sw.mkdir()
    plan = {"inside": True, "parts": [{"kind": "room", "size_m": [5, 4, 3]}],
            "materials": {"room_wall": {"preset": "plaster", "color": "#755733"},
                          "room_floor": {"preset": "plaster", "color": "#c79959"}}}
    sp = {"_sheet_png": str(png)}
    depth = {"boxes": {"p1": [0.4, 0.5, 0.6, 0.9]}}
    # a room with no drawn tile: a cut patch (or its plan's finish), mixed as before
    got = PB.bare_walls(plan, sp, depth)
    check("a wall with no drawn tile carries no mix of its own", "mix" not in got["materials"]["room_wall"])
    check("a floor with no drawn tile carries no mix of its own", "mix" not in got["materials"]["room_floor"])
    for k in ("wall", "floor"):
        Image.new("RGB", (64, 64), (90, 90, 90)).save(sw / f"{k}_tile.png")
    got = PB.bare_walls(plan, sp, depth)
    w, f = got["materials"]["room_wall"], got["materials"]["room_floor"]
    check("the drawn wall tile is worn", w.get("texture", "").endswith("wall_tile.png"))
    check("... unmixed", w.get("mix") == 0.0)
    check("the drawn floor tile is worn", f.get("texture", "").endswith("floor_tile.png"))
    check("... unmixed", f.get("mix") == 0.0)
    r = PR.resolve(w)
    check("the engine is told", r.get("mix") == 0.0 and r["master"] == "picture" and r["tile_m"] == PB.SURFACE_TILE_M)
    r2 = PR.resolve({"preset": "picture", "texture": str(png), "tile_m": 1.2})
    check("a cut patch says nothing: the engine's own mix", "mix" not in r2)
    # in the open: a material drawn as a surface
    Image.new("RGB", (64, 64), (90, 90, 90)).save(sw / "mat_stone_tile.png")
    out = PB.drawn_materials({"stone": {"preset": "plaster", "color": "#888888"}, "wood": {"preset": "plaster"}},
                             str(png), {"inside": False})
    check("a material drawn as a tile in the open is worn unmixed", out["stone"].get("mix") == 0.0)
    check("one not drawn is as it was", "mix" not in out["wood"])

src = (HERE / "sets" / "ue" / "set_materials.py").read_text()
check("the picture master's mix is a parameter", 'parameter_name="Mix"' in src and "MaterialExpressionConstant, -1300, 700" not in src)
check("... set on each instance", '"Mix", float(mix)' in src)
check("the masters are built again", "MASTER_VERSION = 10" in src)
bsrc = (HERE / "sets" / "ue" / "set_build.py").read_text()
check("the build hands a picture's mix on", 'm.get("mix", mats.PICTURE_MIX)' in bsrc)
sys.exit(0 if ok else 1)
