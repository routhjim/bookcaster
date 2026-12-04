"""12-04: the study's rug, shaped from its picture at a slant, came out 3 cm across, then a board. A flat thing is a
slab of its size with its own picture over its top. Run: python tools/tests/test_flat_slab_1204.py"""
import json
import struct
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("places", ""):
    sys.path.insert(0, str(A / sub))
import piece_parts as PP  # noqa: E402
import pieces as PC  # noqa: E402
import story_keys as SK  # noqa: E402
from PIL import Image  # noqa: E402

d = Path(tempfile.mkdtemp())
im = Image.new("RGB", (100, 100), (200, 0, 0))
im.paste((0, 0, 200), (0, 0, 100, 50))                  # (its top half blue: the far end of the rug)
im.save(d / "p.png")
m = PP.flat_mesh([2.4, 1.6, 0.02], d / "p.png")
xs, ys, zs = zip(*m["v"])
assert (max(xs) - min(xs), max(ys) - min(ys), round(max(zs) - min(zs), 3)) == (2.4, 1.6, 0.02)
top = [(v, uv) for v, nn, uv in zip(m["v"], m["n"], m["uv"]) if nn == (0, 0, 1)]
assert len(top) == 4
for v, uv in top:                                      # (the whole picture over the top; its top edge at the back)
    assert abs(uv[0] - (0.5 + v[0] / 2.4)) < 1e-6 and abs(uv[1] - (0.5 - v[1] / 1.6)) < 1e-6
PP.write_glb(m, d / "rug.glb")
b = (d / "rug.glb").read_bytes()
n = struct.unpack("<I", b[12:16])[0]
j = json.loads(b[20:20 + n])
assert j["samplers"][0]["magFilter"] == 9729 and j["accessors"][0]["max"][0] == 1.2
# which kinds are flat: a rug is, a table is not
K = PC.kinds()
flat = lambda k: K[k].get("placement") == "floor" and K[k]["size_m"][2] < SK.FLAT_K * max(K[k]["size_m"][:2])  # noqa
assert flat("rug") and not flat("writing_desk") and not flat("bookcase")
assert "seen from straight above" in SK.FLAT_WORDS
print("ok")
