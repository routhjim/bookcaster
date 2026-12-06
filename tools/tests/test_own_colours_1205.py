"""12-05: a thing made from its own picture of its place's drawing has that picture's materials and colours. A
study's fireplace, drawn dark wood round pale stone and planned as "fireplace, stone, grey", was drawn alone again
with those words beside its picture, came out all grey stone, was tinted grey after, and stood white in its room.
The redraw names the thing and describes nothing; a thing made from its picture takes no tint from words.
Run: python tools/tests/test_own_colours_1205.py"""
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("refs", "places", ""):
    sys.path.insert(0, str(A / sub))
sys.path.insert(0, str(A.parent))
import pieces as P  # noqa: E402
import ref_draw as R  # noqa: E402
from PIL import Image  # noqa: E402

D = ("One single object, alone: fireplace, stone, grey; Victorian England (London and rural Surrey), in 1883. "
     "The whole object in view on a plain floor, nothing else in the picture.")
assert R.cut_name(D) == "fireplace" and R.cut_name("One single curtain, a single panel, burgundy") == "curtain"
assert R.cut_name("bunk bed with two mattresses") == "bunk bed with two mattresses" and R.cut_name("") == "object"
pr = R.cut_prompt(D, "")
assert "of the fireplace that the reference picture shows" in pr and "grey;" not in pr and "stone, grey" not in pr, pr
assert "materials and colours as the reference picture has them" in pr
print("ok named, not described")

d = Path(tempfile.mkdtemp())
Image.new("RGB", (200, 200), (60, 40, 30)).save(d / "w1.png")
piece = {"id": "w1", "kind": "work_piece", "look": "fireplace, stone, grey", "_own_words": True, "_sheet_said": True,
         "longest_m": 1.5}
worded = P.generation_request(dict(piece))
cutp = P.generation_request(dict(piece, source=str(d / "w1.png"), _drawn_fit="natural"))
import json  # noqa: E402
assert '"tint_rgb"' in json.dumps(worded) and '"tint_rgb"' not in json.dumps(cutp), "a thing made from its picture is not tinted"
assert worded["asset_id"] != cutp["asset_id"]
print("ok no tint from words")
