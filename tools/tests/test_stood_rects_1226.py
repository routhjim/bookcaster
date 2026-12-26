"""The redraw's strength mask holds a figure stood up on a set thing together with that thing, down to the floor
(12-26: at the room's share the thing was left out of the drawing and the figure hung in the air)."""
import json
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
for n in ("cv2", "torch", "torch.nn", "torch.nn.functional", "numpy"):      # (the function under test is plain python)
    try:
        __import__(n)
    except ImportError:
        m = types.ModuleType(n)
        m.Tensor = m.ndarray = object
        sys.modules[n] = m
sys.path.insert(0, str(HERE.parent / "assets" / "redraw"))
import guides as G  # noqa: E402

fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


cam = {"position": [0.0, -4.0, 1.5], "target": [0.0, 0.0, 1.0], "focal_mm": 28}
things = [{"name": "shelf", "center": [0.0, 0.0, 1.5], "half": [0.3, 0.2, 0.25]},
          {"name": "table", "center": [1.5, 0.0, 0.4], "half": [0.5, 0.4, 0.4]}]
people = {"a": {"box": [0.7, 0.3, 0.9, 1.0]}, "b": {"box": [0.47, 0.2, 0.53, 0.3]}}
with tempfile.TemporaryDirectory() as td:
    sd = Path(td)
    (sd / "job.json").write_text(json.dumps({"figures": {"b": {"on": "shelf"}}, "characters": {"a": {}}}))
    r = G.stood_rects(sd, things, cam, people)
    check("only the figure stood on a thing", list(r) == ["b"])
    x0, y0, x1, y1 = r["b"]
    top = G.framing.project(cam, [0.0, 0.0, 1.75])
    floor = G.framing.project(cam, [0.0, 0.0, 0.0])
    check("the thing's width, about the frame's middle", x0 < 0.5 < x1 and x1 - x0 < 0.4)
    check("from the thing's top", y0 <= top[1] + 0.02)
    check("down to the floor under it", y1 >= floor[1] - 0.02 and y1 > y0)
    (sd / "job.json").write_text(json.dumps({"figures": {"b": {}}}))
    check("no figure on a thing: nothing", G.stood_rects(sd, things, cam, people) == {})
    (sd / "job.json").write_text(json.dumps({"figures": {"b": {"on": "shelf"}}}))
    check("out of the frame: nothing", G.stood_rects(sd, things, cam, {"b": {"box": None}}) == {})
    check("no set things known: nothing", G.stood_rects(sd, None, cam, people) == {})

sys.exit(1 if fails else 0)
