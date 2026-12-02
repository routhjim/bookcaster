"""Someone the book's own staging puts in has a reference sheet whatever the planner's cast (video.ref_prompts, 12-01)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tts_reader import video as V  # noqa: E402


class _R:
    def __init__(self, book, looks):
        self.book, self.L = book, looks
        self.vd = book / "work" / "video"
        self.vd.mkdir(parents=True, exist_ok=True)

    def person(self, name, default=None, narrator=True):
        return name if name in self.L else default

    def look(self, name):
        return self.L.get(name, "")

    def same(self, a, b):
        return a == b

    def looks(self, names, chars):
        return dict(chars)

    def place_look(self, n):
        return ""

    def ref_style(self, *a):
        return "photo"


def test_put_person_gets_a_sheet(tmp_path):
    (tmp_path / "put.json").write_text(json.dumps({"put": [{"who": "The Angel", "at": "high above"},
                                                           {"who": "Nobody Known", "at": "here"}]}))
    R = _R(tmp_path, {"Mary": "a woman of about 17", "The Angel": "a man of about 25, with great white wings"})
    plan = {"look": {"characters": {"Mary": "a woman of about 17"}}, "pictures": [{"who": ["Mary"], "prompt": "x"}]}
    pr = V.ref_prompts(plan, "photo", R)
    assert "The Angel" in pr and "Mary" in pr and "Nobody Known" not in pr
    assert "wings" in pr["The Angel"][0]
