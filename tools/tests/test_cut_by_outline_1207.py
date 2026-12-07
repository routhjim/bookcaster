"""A thing's cut is covered where the other things' outlines lie, never where its own does (scenes/concept.py recut).
12-07: the study's desk, the boxes of the two chairs behind it painted grey over its left end and its middle, was
made a small square table; the forge's stump was made with the anvil whose foot showed in its cut."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import concept as C  # noqa: E402

H, W = 100, 200
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    pic = np.zeros((H, W, 3), np.uint8)
    pic[:] = (10, 200, 10)                                   # the room
    desk = np.zeros((H, W), bool); desk[50:90, 40:160] = True          # a desk across the front
    chair = np.zeros((H, W), bool); chair[20:50, 80:120] = True        # the chair behind it: what shows over its top
    pic[desk] = (200, 10, 10)
    pic[chair] = (10, 10, 200)
    Image.fromarray(pic).save(d / "sheet.png")
    cuts = d / "cuts"
    cuts.mkdir()
    # (the chair's BOX runs down behind the desk, as a judge boxes a whole chair: half the desk's own box)
    spec = {"p1": {"box": [0.2, 0.5, 0.8, 0.9]}, "p2": {"box": [0.4, 0.2, 0.6, 0.9]}}
    (cuts / "boxes.json").write_text(json.dumps({"spec": spec}))
    for k in spec:
        Image.new("RGB", (4, 4)).save(cuts / f"{k}.png")
    mk = {"p1": desk, "p2": chair}
    np.savez_compressed(cuts / "outlines.npz", shape=np.array([H, W]), ids=np.array(list(mk)),
                        **{f"m_{i}": np.packbits(m) for i, m in enumerate(mk.values())})
    assert C.recut(d / "sheet.png", cuts) == 2
    a = np.asarray(Image.open(cuts / "p1.png").convert("RGB"))
    grey = (a == C.HIDE_GREY).all(-1)
    red = (a[..., 0] > 150) & (a[..., 1] < 60)
    assert red.sum() == desk.sum(), (red.sum(), desk.sum())            # the whole desk is in its cut
    assert not ((a[..., 2] > 150) & (a[..., 0] < 60)).any()             # and none of the chair
    b = np.asarray(Image.open(cuts / "p2.png").convert("RGB"))
    assert ((b[..., 2] > 150) & (b[..., 0] < 60)).sum() == chair.sum()  # the chair's own cut keeps the chair
    assert not ((b[..., 0] > 150) & (b[..., 1] < 60)).any()             # with the desk before it covered
    assert grey.sum() < desk.sum()
print("ok a cut is covered by the other things' outlines, not their boxes")
