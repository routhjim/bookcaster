"""12-03 user: "make it smarter so it doesn't remake things unless there's something new". A place's world plan
is cached by what it is written from, not the prompt's words: reworded, the plan made before is kept (and checked
by today's rules); a changed spec asks again. Run: python tools/tests/test_keep_same_inputs_1203.py"""
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", "sets", ""):
    sys.path.insert(0, str(A / sub))
import world_plan as W  # noqa: E402

cache = Path(tempfile.mkdtemp())
spec = {"place": "Study", "kind": "study", "pieces": [{"id": "p1", "kind": "desk"}], "_prompt_sha": "a"}
ink = W.inputs_key(spec, None, "morning")
asked = []
real_urlopen = W.urlopen


class R:
    def __init__(self, txt):
        self.t = txt

    def read(self):
        import json
        return json.dumps({"choices": [{"message": {"content": self.t}}]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def fake(req, timeout=0):
    asked.append(1)
    return R('{"parts": [], "spots": {}}')


W.urlopen = fake
a1 = W.ask("http://x", "prompt words v1", cache, inputs=ink)
a2 = W.ask("http://x", "prompt words v2, reworded", cache, inputs=ink)          # same inputs, other words: kept
assert a1 == a2 and len(asked) == 1, asked
# a spec field of its own changed: asked again; a private field (its prompt's hash) does not count
assert W.inputs_key(dict(spec, _prompt_sha="b"), None, "morning") == ink
ink2 = W.inputs_key(dict(spec, pieces=[{"id": "p1", "kind": "desk"}, {"id": "p2", "kind": "chair"}]), None, "morning")
assert ink2 != ink
W.ask("http://x", "prompt words v2, reworded", cache, inputs=ink2)
assert len(asked) == 2
# a re-ask after faults is its own entry
W.ask("http://x", "prompt words v2, reworded\nfaults", cache, inputs=ink, follow="\nfaults")
assert len(asked) == 3
# an answer cached by the words before (no inputs key yet) is kept under the inputs
old_cache = Path(tempfile.mkdtemp())
W.ask("http://x", "same words", old_cache)                                     # (cached the old way)
W.ask("http://x", "same words", old_cache, inputs=ink)
assert len(asked) == 4
W.urlopen = real_urlopen
print("ok")
