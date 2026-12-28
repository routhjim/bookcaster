"""12-05: a place's drawing is kept through a rebuild of its spec (the set is measured against it); only
`--rebuild sheet` draws it again. Run: python tools/tests/test_sheet_kept_1205.py"""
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
from tts_reader import bookcaster as BC  # noqa: E402

d = Path(tempfile.mkdtemp())
png, js = d / "world_sheet.png", d / "world_sheet.json"
assert not SK.sheet_kept(png, js, False)                     # nothing drawn yet: drawn
png.write_bytes(b"x")
js.write_text(json.dumps({"shows": ["a bed"], "said": "a bed by the wall", "land_read": SK.SHEET_LAND_READ,
                          "back_yaw_deg": 0.0, "bare": {"checked": None}}))
assert SK.sheet_kept(png, js, False)                         # drawn and read: kept
assert not SK.sheet_kept(png, js, True)                      # asked again: drawn again
assert BC.REBUILD_REDO["sets"] == ("spec",) and "sheet" in BC.REBUILD_REDO["sheet"]
assert BC.REBUILD_UNTIL["sheet"] == "set"

# the kept sheet is not drawn again, its said words are given back for the build to read
import concept as CO  # noqa: E402
js.write_text(json.dumps(dict(json.loads(js.read_text()), bare={"checked": CO.BARE_REV})))
calls = []
me = NS(d=lambda p: d, places={"Q": {"slug": "q"}}, sheet_yaw=lambda *a: calls.append("yaw"),
        sheet_surfaces=lambda *a: None)       # (its surfaces are another step's: tests of their own)
SK.line = lambda *a, **k: calls.append(a)
out = SK.StoryKeys.sheet_read(me, "Q", png, js, True) if hasattr(SK, "StoryKeys") else \
    next(c for c in vars(SK).values() if isinstance(c, type) and "sheet_read" in vars(c)).sheet_read(me, "Q", png, js, True)
assert out == js and calls == [] and (d / "world_sheet.said.txt").read_text() == "a bed by the wall"

# asked to be drawn again, a drawing whose words have not changed is drawn again all the same (12-27: `--rebuild
# sheet` passed the first keep and was held by the second, the words' own, and the set was built from the old one)
src = (ROOT / "tools/assets/story_keys.py").read_text() if "ROOT" in dir() else open(SK.__file__).read()
assert 'if again or not (png.exists() and js.exists()' in src and 'sheet_kept(png, js, again)' in src
print("ok sheet kept")
