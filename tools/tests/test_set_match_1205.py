"""12-05: a built set is set beside its drawing by numbers (sets/set_match.py): the still from the drawing's own eye
against the drawing, whole and thing by thing. The same picture scores full; one with a thing gone, or turned
dark where the drawing is light, scores less and names that thing first; a still much lighter costs the score.
Run: python tools/tests/test_set_match_1205.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import set_match as SM  # noqa: E402


def room(table=True, lamp="light", wall=(90, 80, 70)):
    im = Image.new("RGB", (640, 360), wall)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 250, 640, 360], fill=(60, 50, 40))
    if table:
        d.rectangle([100, 200, 300, 220], fill=(150, 110, 70))
        d.rectangle([110, 220, 125, 300], fill=(120, 90, 60))
        d.rectangle([275, 220, 290, 300], fill=(120, 90, 60))
    d.ellipse([450, 60, 520, 130], fill=(250, 230, 160) if lamp == "light" else (10, 10, 10))
    d.rectangle([440, 130, 530, 150], fill=(40, 40, 40) if lamp == "light" else (230, 230, 230))
    return im


things = [{"id": "s1", "name": "table", "box": [0.14, 0.52, 0.48, 0.86]},
          {"id": "s2", "name": "lamp", "of": "p4", "box": [0.67, 0.14, 0.84, 0.44]}]
same = SM.match(room(), room(), things)
assert same["score"] > 99 and same["whole"] == {"light": 0.0, "colour": 0.0, "shape": 1.0, "ev": 0.0}, same
gone = SM.match(room(), room(table=False), things)
# (a thing gone leaves what stood behind it, which the drawing has there too: it counts less alike, not unlike)
assert gone["worst"][0] == "s1" and gone["things"]["s1"]["shape"] < 0.9 and gone["things"]["p4"]["shape"] > 0.99
assert gone["score"] < same["score"] - 8, gone["score"]
turned = SM.match(room(), room(lamp="dark"), things)
assert turned["worst"][0] == "p4" and turned["things"]["p4"]["shape"] < 0 and turned["things"]["p4"]["name"] == "lamp"
pale = SM.match(room(), room(wall=(230, 225, 220)), things)
assert pale["whole"]["light"] > 20 and pale["score"] < same["score"] - 5, pale
# (a still of another shape is drawn onto the drawing's; nothing to compare: the whole picture's shape)
assert SM.match(room(), room().resize((800, 400)), things)["score"] > 95
assert SM.match(room(), room(), [])["score"] > 99
# by how many stops it is lighter: a picture half as bright (in light, not in its numbers) is one stop down
half = Image.fromarray((np.asarray(room(), dtype=np.float64) * 0.5 ** (1 / 2.2)).astype(np.uint8))
assert -1.2 < SM.ev_off(room(), half) < -0.6, SM.ev_off(room(), half)
assert pale["whole"]["ev"] > 1.0
print("ok set beside its drawing by numbers")

# the set's exposure follows what the measure found: kept for the next build, moved again while it is still off,
# never past its bound, and left alone within half a stop
import json  # noqa: E402
import tempfile  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import story_keys as SK  # noqa: E402
SK.log = lambda *a, **k: None
tmp = Path(tempfile.mkdtemp())
(tmp / "set").mkdir()
(tmp / "set" / "spec.json").write_text(json.dumps({"exposure_ev100": 5.0}))


class Stub:
    def d(self, place):
        return tmp

    def set_dir(self, place):
        return tmp / "set"


cls = next(c for c in vars(SK).values() if isinstance(c, type) and hasattr(c, "set_light"))
st, ev = Stub(), lambda: json.loads((tmp / "set" / "spec.json").read_text())["exposure_ev100"]
assert not cls.set_light(st, "p", None) and ev() == 5.0                 # (nothing found yet)
assert not cls.set_light(st, "p", 0.3) and ev() == 5.0                  # (near enough)
assert cls.set_light(st, "p", 1.86) and ev() == 6.86                    # (two stops too light: exposed down)
assert cls.set_light(st, "p", -0.6) and ev() == 6.26                    # (the next measure: back a little)
(tmp / "set" / "spec.json").write_text(json.dumps({"exposure_ev100": 5.0}))   # (the next build writes its spec anew)
assert cls.set_light(st, "p", None) and ev() == 6.26                    # (... and starts from what was found)
assert cls.set_light(st, "p", 9.0) and ev() == 8.0 and not cls.set_light(st, "p", 9.0)   # (its bound)
print("ok exposure follows the drawing")

# 12-06: and its lights' colour: a still warmer than its drawing is lit cooler, kept beside the exposure's shift
(tmp / "set" / "spec.json").write_text(json.dumps({"exposure_ev100": 5.0, "lights": [
    {"type": "sky"}, {"type": "point", "kelvin": 3400}, {"type": "point", "kelvin": 6000}]}))
kel = lambda: [l.get("kelvin") for l in json.loads((tmp / "set" / "spec.json").read_text())["lights"]]  # noqa: E731
assert not cls.set_colour(st, "p", None) and not cls.set_colour(st, "p", 1.08) and kel() == [None, 3400, 6000]
assert cls.set_colour(st, "p", 1.96) and kel() == [None, 4760, 8400]    # (half the way, in ratio: 1.4)
assert cls.set_colour(st, "p", 0.9) is False                           # (near enough now)
assert cls.set_colour(st, "p", 0.64) and [abs(a - b) <= 2 for a, b in zip(kel()[1:], (3808, 6720))] == [True, True]   # (from what each was built at: 1.4 x 0.8)
kept = json.loads((tmp / "set_light.json").read_text())
assert kept["kelvin_mul"] == 1.12 and kept["ev_shift"] == 3.0, kept    # (both kept)
(tmp / "set" / "spec.json").write_text(json.dumps({"lights": [{"type": "point", "kelvin": 3400}]}))
assert cls.set_colour(st, "p", None) and abs(kel()[0] - 3808) <= 2
from PIL import Image as _I  # noqa: E402
_I.new("RGB", (64, 36), (200, 150, 100)).save(tmp / "w.png")
assert abs(SK.warmth(tmp / "w.png") - 201 / 101) < 0.02
print("ok lights' colour follows the drawing")
