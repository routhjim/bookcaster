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
ans = lambda asks: {a["id"]: {"seen": "yes" if a["id"] in boxes else "no", "box": boxes.get(a["id"], "")}  # noqa: E731
                    for a in asks}
got = CO.sheet_props(pic, spec, ans, d / "cuts")
assert "p1" not in got, got                  # (the desk's cut holds the chair: drawn from its words)
assert "p2" not in got, got                  # (the chair's cut shows much of the desk too)
assert "p6" in got, got                      # (the bookcase stands alone in its own)
assert CO.inside_share([420, 380, 520, 560], [300, 400, 650, 600]) > CO.HOLDS_K
# a thing barely touching the cut's edge does not spoil it
assert CO.inside_share([640, 100, 900, 600], [300, 400, 650, 600]) < CO.HOLDS_K
# the room's windows are asked for too, each once, kept for measuring
import json as _j
boxes.update({"_win_left": "[0, 50, 80, 500]", "_win_right": "[920, 50, 1000, 500]", "_win_back": "[0, 52, 80, 500]"})
CO.sheet_props(pic, spec, ans, d / "cuts2")
seen = _j.loads((d / "cuts2" / "boxes.json").read_text())["seen"]
assert len(seen) == 2 and all(w["kind"] == "window" for w in seen), seen     # (the back one is the left one again)
print("ok")
# a box inside another (a lamp on a desk, a desk on a rug) is no shared box: both are measured
boxes2 = {"p1": "[300, 400, 650, 600]", "w7": "[560, 380, 600, 460]", "p8": "[50, 380, 900, 990]",
          "p2": "[135, 497, 298, 822]", "p7": "[135, 497, 298, 820]"}
spec2 = {"pieces": [{"id": "p1", "kind": "writing_desk", "look": "desk"}, {"id": "w7", "kind": "lamp", "look": "lamp"},
                    {"id": "p8", "kind": "rug", "look": "rug"}, {"id": "p2", "kind": "desk_chair", "look": "chair"},
                    {"id": "p7", "kind": "armchair", "look": "armchair"}]}
ans2 = lambda asks: {a["id"]: {"seen": "yes" if a["id"] in boxes2 else "no", "box": boxes2.get(a["id"], "")}  # noqa: E731
                     for a in asks}
CO.sheet_props(pic, spec2, ans2, d / "cuts3")
kept2 = _j.loads((d / "cuts3" / "boxes.json").read_text())["spec"]
assert {"p1", "w7", "p8"} <= set(kept2) and "p2" not in kept2 and "p7" not in kept2, sorted(kept2)
print("ok shared iou")
# a room's sheet is asked whether it is seen straight on
got_ = CO.read_sheet(pic, lambda asks: {a["id"]: ({"frontal": "No."} if a["id"] == "frontal" else
                                                  {"shows": "desk; 1; centre; 1.5; wood"} if a["id"] == "shows" else {})
                                        for a in asks}, inside=True)
assert got_["frontal"] is False and "frontal" not in CO.read_sheet(pic, lambda asks: {}, inside=False)
print("ok frontal")
# several of one name are each asked for by their place among them from the left, as the plan stands them
nm = CO.asked_names([{"id": "p6", "kind": "bookcase", "at_xy": [-1.5, 3]}, {"id": "w3", "kind": "bookcase", "at_xy": [1.5, 3]},
                     {"id": "p1", "kind": "writing_desk", "at_xy": [0, 1]}])
assert nm == {"p6": "bookcase furthest to the left", "w3": "bookcase furthest to the right", "p1": "writing desk"}, nm
n3 = CO.asked_names([{"id": f"c{i}", "kind": "chair", "at_xy": [float(i), 0]} for i in range(3)])
assert n3["c1"] == "second chair from the left"
print("ok ordinals")
