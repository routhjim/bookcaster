"""12-05: a drawn room's walls and floor wear surfaces drawn from its drawing. Cut straight from the drawing, a
surface was a patch a few dozen pixels across smeared over the walls (a hall of dark hewn timber stood in pale
plaster). The image model draws each surface alone with the drawing as its reference (story_keys sheet_surfaces);
the set wears that tile where there is one, and the cut patch as before where there is none.
Run: python tools/tests/test_drawn_surfaces_1205.py"""
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", "sets", "places", ""):
    sys.path.insert(0, str(A / sub))
sys.path.insert(0, str(A.parent))
import place_build as PB  # noqa: E402
import story_keys as SK  # noqa: E402
from PIL import Image  # noqa: E402

pr = SK.surface_prompt("wall", "the walls are of rough-hewn\n timber planks, dark brown.")
assert "surface of the walls of the room in the reference picture" in pr
assert "(the walls are of rough-hewn timber planks, dark brown)" in pr and "no furniture" in pr, pr
assert "surface of the floor" in SK.surface_prompt("floor", "") and "()" not in SK.surface_prompt("floor", "")
print("ok the words a surface is drawn by")

d = Path(tempfile.mkdtemp())
png = d / "world_sheet.png"
Image.new("RGB", (640, 360), (70, 60, 50)).save(png)
plan = {"parts": [{"kind": "room", "size_m": [4.0, 6.0, 2.5]}],
        "materials": {"room_wall": {"preset": "plaster", "color": "#ddd"}, "room_floor": {"preset": "wood", "color": "#864"}}}
sp, depth = {"_sheet_png": str(png)}, {"boxes": {"p1": [0.4, 0.5, 0.6, 0.8]}}
cutm = PB.bare_walls(plan, sp, depth)["materials"]
assert "wall_free" in cutm["room_wall"]["texture"] and cutm["room_wall"]["tile_m"] < 3, cutm["room_wall"]   # (as before)
sw = d / "world_sheet_swatches"
Image.new("RGB", (64, 64), (40, 30, 20)).save(sw / "wall_tile.png")
m = PB.bare_walls(plan, sp, depth)["materials"]
assert m["room_wall"] == {"preset": "picture", "texture": str(sw / "wall_tile.png"), "tile_m": PB.SURFACE_TILE_M, "mix": PB.TILE_MIX}, m["room_wall"]
assert "floor_free" in m["room_floor"]["texture"]                     # (its floor not drawn: the cut patch)
Image.new("RGB", (64, 64), (40, 30, 20)).save(sw / "floor_tile.png")
m = PB.bare_walls(plan, sp, depth)["materials"]
assert m["room_floor"]["texture"] == str(sw / "floor_tile.png") and m["room_floor"]["tile_m"] == PB.SURFACE_TILE_M
print("ok the set wears the drawn surfaces")

# 12-06: a drawn surface with something on it is no surface; dark corners are evened out
from PIL import Image as _I, ImageDraw as _D  # noqa: E402
import story_keys as _SK  # noqa: E402
flat = _I.new("RGB", (256, 256), (120, 110, 100))
im2, sp = _SK.even_surface(flat)
assert sp < 0.05 and abs(im2.getpixel((128, 128))[0] - 120) <= 4, (sp, im2.getpixel((128, 128)))
rug = flat.copy()
_D.Draw(rug).rectangle([50, 20, 180, 220], fill=(40, 25, 20))
assert _SK.even_surface(rug)[1] > _SK.SURFACE_UNEVEN
vig = _I.new("RGB", (256, 256))
vig.putdata([(int(140 - 60 * (((x - 128) / 128) ** 2 + ((y - 128) / 128) ** 2) / 2),) * 3 for y in range(256) for x in range(256)])
raw = list(vig.convert("L").resize((4, 4), _I.BOX).getdata())
ev = list(_SK.even_surface(vig)[0].convert("L").resize((4, 4), _I.BOX).getdata())
assert (max(ev) - min(ev)) / (sum(ev) / 16) < 0.4 * (max(raw) - min(raw)) / (sum(raw) / 16)
assert "no rug" in _SK.surface_prompt("floor", "")
print("ok a drawn surface is even, with nothing on it")

# a floor's covering is the floor (12-26: told "no straw", the stable's straw-strewn earth floor stood bare sand)
_f = _SK.surface_prompt("floor", "the floor is packed earth covered in straw")
assert "no straw" not in _f and "strewn or spread all over it" in _f and "packed earth covered in straw" in _f
assert "no rug" in _f and "no furniture" in _f
assert _SK.ROOM_SURFACE_REV["floor"] > _SK.ROOM_SURFACE_REV["wall"] == _SK.SURFACE_REV   # (walls drawn stay drawn)
print("ok a floor keeps what is strewn over it")
