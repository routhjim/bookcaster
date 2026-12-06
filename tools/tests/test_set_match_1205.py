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
assert same["score"] > 99 and same["whole"] == {"light": 0.0, "colour": 0.0, "shape": 1.0}, same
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
print("ok set beside its drawing by numbers")
