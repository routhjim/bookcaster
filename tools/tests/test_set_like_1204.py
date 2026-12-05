"""12-04: the quarters' fold-down table on a wall bracket was built as a trestle table, and only the user saw it. Each
piece is set beside the model made for it; one unlike its drawing gets the drawing's own words for its shape, and the
next build makes it again from them. Run: python tools/tests/test_set_like_1204.py"""
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", "sets", ""):
    sys.path.insert(0, str(A / sub))
sys.path.insert(0, str(A.parent))
import concept as CO  # noqa: E402
import place_build as PB  # noqa: E402
from PIL import Image  # noqa: E402

d = Path(tempfile.mkdtemp())
sheet = d / "sheet.png"
Image.new("RGB", (1000, 600), (90, 90, 90)).save(sheet)
st = d / "table_medium.png"
Image.new("RGB", (400, 300), (120, 120, 120)).save(st)
blocks = {"p6": {"name": "table_p6", "box": [0.6, 0.4, 0.9, 0.8]}, "p1": {"name": "bed", "box": [0.0, 0.4, 0.3, 0.9]},
          "p9": {"name": "cup", "box": [0.5, 0.5, 0.52, 0.52]}}
asked = []


def judge(items):
    asked.extend(items)
    out = {}
    for it in items:
        if "like" in it["ask"]:
            out[it["id"]] = {"like": "No. The drawing shows a shelf on a wall bracket." if it["id"] == "p6" else "Yes."}
        else:
            out[it["id"]] = {"look": "A plank shelf fixed to the wall on a metal bracket."}
    return out


res = CO.set_like(sheet, blocks, {"p6": str(st), "p1": str(st), "p9": str(st)}, judge, d / "like")
assert set(res) == {"p6", "p1"}, res                          # (the cup's box is too small to judge)
assert res["p6"]["like"] is False and res["p1"]["like"] is True
assert res["p6"]["look"] == "A plank shelf fixed to the wall on a metal bracket" and "look" not in res["p1"]
assert [it["images"][1] for it in asked if it["id"] == "p6" and "images" in it][0] == str(st)      # (beside the model's own still)
assert CO.like_name("table_p6") == "table" and CO.like_name("bed_2") == "bed"
# the next build: its words replace the look's first part, its period kept, its sheet picture dropped
ps = PB.with_looks([{"id": "p6", "kind": "table", "look": "small fold-down table; Far-future", "source": "/x.png"},
                    {"id": "p1", "kind": "bed", "look": "bunk"}], {"p6": res["p6"]["look"]})
assert ps[0]["look"] == "A plank shelf fixed to the wall on a metal bracket; Far-future" and "source" not in ps[0]
assert ps[1] == {"id": "p1", "kind": "bed", "look": "bunk"}
print("ok")
# 12-05: a look the drawing's words gave is drawn without its kind's gloss ("one seat for one person" put a backrest
# on the forge's plank workbench); a plan's own look keeps it
import pieces as PC  # noqa: E402
_b = {"id": "p4", "kind": "bench", "look": "Long flat wooden plank top on vertical legs"}
_with = PC.generation_request(_b)
_drawn = PC.generation_request(PB.with_looks([_b], {"p4": "Long flat wooden plank top on vertical legs"})[0])
_txt = lambda r: " ".join(str(x) for x in r.get("argv") or r.get("cmd") or [r])   # noqa: E731
assert "one seat for one person" in _txt(_with) and "one seat for one person" not in _txt(_drawn), _txt(_drawn)[:300]
print("ok drawn look no gloss")
assert _with["asset_id"] != _drawn["asset_id"]          # (not the backed bench already made under the same words)
_t = {"id": "p6", "kind": "table", "look": "a plank table"}
assert PC.generation_request(_t)["asset_id"] == PC.generation_request(dict(_t, _look_drawn=True))["asset_id"]
print("ok drawn look own id")
