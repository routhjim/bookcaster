"""The words kept for pieces a set check found unlike their drawing are that drawing's and those pieces' only
(story_keys looks_kept). 12-07: kept by piece id alone, the quarters' words outlived their drawing: the new drawing's
bed, fitted at 0.90, was to be made again and left out of the set, and its chair, given an old locker's words, was
matched to the drawing's door and stood there as a closet."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets"))
sys.path.insert(0, str(ROOT / "tools" / "assets" / "scenes"))
sys.path.insert(0, str(ROOT))
import story_keys as SK  # noqa: E402
import concept as CO  # noqa: E402

S = next(c for c in vars(SK).values() if isinstance(c, type) and "looks_kept" in vars(c))
SK.log = lambda *a, **k: None
d = Path(tempfile.mkdtemp())
(d / "world_sheet.png").write_bytes(b"the new drawing")
(d / "place_spec.json").write_text(json.dumps({"pieces": [{"id": "p1", "kind": "bed"}, {"id": "p6", "kind": "chair"}]}))
me = NS(d=lambda p: d)
me.spec_pieces = lambda p: S.spec_pieces(me, p)
lk = d / "world_sheet_looks.json"

lk.write_text(json.dumps({"p6": "A wall-mounted metal cabinet with a hinged door", "p1": "A mattress on a low frame"}))
assert S.looks_kept(me, "Q") == {} and not lk.exists() and (d / "world_sheet_looks.old.json").exists()
print("ok words kept before drawings were marked are set aside")

mark = CO.picture_mark(d / "world_sheet.png")
lk.write_text(json.dumps({"p1": "A mattress on a low frame", "_picture": "another", "_kinds": {"p1": "bed"}}))
assert S.looks_kept(me, "Q") == {} and not lk.exists()
print("ok another drawing's words are set aside")

lk.write_text(json.dumps({"p1": "A mattress on a low frame", "p6": "A wall-mounted metal cabinet",
                          "_picture": mark, "_kinds": {"p1": "bed", "p6": "locker"}}))
got = S.looks_kept(me, "Q")
assert got["p1"] == "A mattress on a low frame" and "p6" not in got and "p6" not in json.loads(lk.read_text()), got
print("ok this drawing's words are kept, but not for a piece that is another kind of thing now")

sys.path.insert(0, str(ROOT / "tools" / "assets" / "sets"))
import place_build as PB  # noqa: E402
out = PB.with_looks([{"id": "p1", "kind": "bed", "look": "bunk; far future"}], got)
assert out[0]["look"].startswith("A mattress on a low frame;") and len(out) == 1
print("ok the kept words' own marks are no piece's words")
