"""A figure the staging stood up on a set thing is said on it in the drawing's words, and a made piece nobody named
goes by its look's first words (12-26: the 3D frame had the creature on the thing; the drawing kept the creature at
its height and left the thing out, so it hung in the air)."""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "redraw"))
import redraw as RD  # noqa: E402

fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


shot = {"people": {"a": {"box": [0.7, 0.4, 0.9, 1.0], "area": 0.1, "head_to_camera_deg": 10.0},
                   "b": {"box": [0.2, 0.3, 0.3, 0.45], "area": 0.01, "head_to_camera_deg": 5.0}},
        "things": [{"name": "shelf_2", "words": "the tall shelf (shelf; oak)", "box": [0.15, 0.45, 0.35, 0.9]}]}
ppl = RD.people(shot, {"_on": {"b": "shelf_2"}})
post = {p[0]: p[3] for p in ppl}
check("the figure on a thing is said up on top of it", post["b"] == "standing up on top of the tall shelf (shelf; oak)")
check("nobody else is", post["a"] == "standing")
ppl = RD.people(shot, {"_on": {"b": "cupboard"}})
check("a thing out of the frame is not said", {p[0]: p[3] for p in ppl}["b"] == "standing")
check("no staging on a thing: as before", [p[3] for p in RD.people(shot, {})] == ["standing", "standing"])

cast = {"a": {"noun": "woman", "trigger": "chr_a"}, "b": {"noun": "cat", "trigger": "chr_b", "creature": True}}
ppl = RD.people(shot, {"_on": {"b": "shelf_2"}})
words = RD.people_words(ppl, False, cast, None, shot)
check("the creature's words say it on the thing", "It is up on top of the tall shelf" in words and "feet rest" in words)
check("and only the creature's", words.count("up on top of") == 1)

check("a creature is not counted as a person", words.startswith("One person and one creature are in the picture, "
                                                             "and nobody else: "))
two = RD.people_words(RD.people(shot, {}), False, {"a": {"noun": "woman", "trigger": "x"},
                                                  "b": {"noun": "man", "trigger": "y"}}, None, shot)
check("two people are still two different people", two.startswith("Two different people are in the picture: "))

with tempfile.TemporaryDirectory() as td:
    sd = Path(td)
    (sd / "job.json").write_text(json.dumps({"characters": {}, "figures": {"b": {"id": "none", "on": "shelf_2"}}}))
    check("the scene's job carries it", (RD.scene_poses(sd).get("_on") or {}) == {"b": "shelf_2"})

sys.exit(1 if fails else 0)
