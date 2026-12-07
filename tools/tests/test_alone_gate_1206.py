"""12-06: a thing drawn alone from its cut is looked at for other things, and drawn again when one came with it. The
study's desk was drawn with the chair behind it and the forge's hearth with the bench before it, each shaped as one
model. Run: python tools/tests/test_alone_gate_1206.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("places", "scenes", ""):
    sys.path.insert(0, str(A / sub))
import generate as G  # noqa: E402
import concept as CO  # noqa: E402

assert G.cut_of(["x", "--desc", "One single object, alone: desk, oak; 1883.", "--recipe", "cut", "--seed", "{seed}"]) == "desk"
assert G.cut_of(["x", "--desc", "desk", "--recipe", "sheet"]) == ""


class R:
    def __init__(self, rc):
        self.returncode = rc


calls = []
assert G.not_alone("d", "p.png", "desk", lambda a: (calls.append(a), R(1))[1])
assert "--alone" in calls[0] and calls[0][-1] == "desk"
assert not G.not_alone("d", "p.png", "desk", lambda a: R(0))
assert not G.not_alone("d", "p.png", "desk", lambda a: R(2))        # (not judged: the drawing stands)
assert "desk" in CO.ALONE_ASK.format(n="desk") and "yes or no" in CO.ALONE_ASK
print("ok a thing drawn with another is known")

# what came with it is covered in the cut for the next drawing, and named
import json  # noqa: E402
import tempfile  # noqa: E402
from PIL import Image  # noqa: E402
sys.path.insert(0, str(A / "refs"))
import ref_draw as RD  # noqa: E402
td = Path(tempfile.mkdtemp())
Image.new("RGB", (100, 100), (200, 30, 30)).save(td / "p2.png")
d = CO.alone_fix(td / "p2.png", "wooden bench", [0.5, 0.6, 0.9, 0.9])
d = CO.alone_fix(td / "p2.png", "wooden bench", [0.5, 0.6, 0.9, 0.9])
assert d == {"names": ["wooden bench"], "boxes": [[0.5, 0.6, 0.9, 0.9]]}, d
assert CO.alone_fix(td / "p2.png", "wall", [0.0, 0.0, 1.0, 1.0])["boxes"] == [[0.5, 0.6, 0.9, 0.9]]   # (most of the cut: not covered)
Image.open(td / "p2.png").save(td / "copy.png")
assert RD._hide(td / "p2.png", td / "copy.png") == ["wooden bench", "wall"]
im = Image.open(td / "copy.png")
assert im.getpixel((70, 75)) == RD.HIDE_GREY and im.getpixel((10, 10)) == (200, 30, 30)
assert Image.open(td / "p2.png").getpixel((70, 75)) == (200, 30, 30)        # (the cut itself is as it was)
assert RD._hide(td / "none.png", td / "copy.png") == []
calls.clear()
G.not_alone("d", "p.png", "desk", lambda a: (calls.append(a), R(1))[1], "/x/p1.png")
assert calls[0][-1] == "/x/p1.png" and calls[0][-2] == "desk"
print("ok what came with it is covered for the next drawing")

# a thing in the library from before is looked at once where it is
G.REFS = td / "refs"
(G.REFS / "desk_gen_1").mkdir(parents=True)
Image.new("RGB", (8, 8)).save(G.REFS / "desk_gen_1" / "three_quarter.png")
req = {"asset_id": "desk_gen_1_tr", "plan": {"draw_id": "desk_gen_1", "steps": [
    {"step": "draw", "argv": ["x", "--desc", "desk, oak", "--recipe", "cut", "--sources", str(td / "p2.png")]}]}}
n = []
assert not G.checked_alone(req, lambda a: (n.append(a), R(1))[1]) and not G.alone_mark("desk_gen_1").exists()
assert G.checked_alone(req, lambda a: (n.append(a), R(0))[1]) and G.alone_mark("desk_gen_1").exists()
assert G.checked_alone(req, lambda a: (n.append(a), R(1))[1]) and len(n) == 2          # (not asked again)
req2 = {"asset_id": "s_tr", "plan": {"draw_id": "s", "steps": [{"step": "draw", "argv": ["x", "--desc", "d", "--recipe", "sheet"]}]}}
assert G.checked_alone(req2, lambda a: R(1))
print("ok a thing made before is looked at once")

# a thing with no drawing step (a rug laid as a slab from its own picture) goes through its try: nothing to look at
glb = td / "rug.glb"
glb.write_bytes(b"glb")
G.wait_record = lambda *a, **k: False
ran = []
req3 = {"asset_id": "rug_gen_1_tr", "kind": "rug", "plan": {"draw_id": "rug_gen_1", "max_redraws": 1, "steps": [
    {"step": "spec", "spec": {"made_as": "relief", "relief_glb": str(glb), "size_m": [2.0, 1.3, 0.02]}},
    {"step": "shape", "argv": ["shape", "rug_gen_1"]}]}}
out = G._try(req3, td / "lib", 11, lambda a: (ran.append(a), R(0))[1])
assert out["ok"] is False and "no library record" in out["why"], out
assert ran == [["shape", "rug_gen_1"]], ran                 # (shaped; no judge was asked)
out = G.make(req3, td / "lib", 11, lambda a: (ran.append(a), R(0))[1])
assert out["ok"] is False and "no library record" in out["why"], out
print("ok a thing with no drawing step is made")
