"""12-04: the study's desk was cut from its sheet with its chair, candlestick and books inside the cut, and shaped
from it as one thing: the group fitted into a desk's box, the desk itself at two thirds of its size, its top at a
chair seat's height. A cut with another of the place's things inside it is not used: the piece is drawn from its
words. Run: python tools/tests/test_sheet_cut_alone_1204.py"""
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", ""):
    sys.path.insert(0, str(A / sub))
import concept as CO  # noqa: E402
from PIL import Image  # noqa: E402

d = Path(tempfile.mkdtemp())
pic = d / "sheet.png"
Image.new("RGB", (1000, 600), (120, 100, 80)).save(pic)
spec = {"pieces": [{"id": "p1", "kind": "writing_desk", "look": "a large mahogany desk"},
                   {"id": "p2", "kind": "desk_chair", "look": "a wooden chair"},
                   {"id": "p6", "kind": "bookcase", "look": "a tall bookcase"}]}
boxes = {"p1": "[300, 400, 650, 600]", "p2": "[420, 380, 520, 560]", "p6": "[50, 100, 250, 500]"}
ans = lambda asks: {a["id"]: {"seen": "yes", "box": boxes[a["id"]]} for a in asks}   # noqa: E731
got = CO.sheet_props(pic, spec, ans, d / "cuts")
assert "p1" not in got, got                  # (the desk's cut holds the chair: drawn from its words)
assert "p2" not in got, got                  # (the chair's cut shows much of the desk too)
assert "p6" in got, got                      # (the bookcase stands alone in its own)
assert CO.inside_share([420, 380, 520, 560], [300, 400, 650, 600]) > CO.HOLDS_K
# a thing barely touching the cut's edge does not spoil it
assert CO.inside_share([640, 100, 900, 600], [300, 400, 650, 600]) < CO.HOLDS_K
print("ok")
