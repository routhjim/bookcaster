"""A thing shaped from one picture is one body: faces on the lesser side of a plane that cuts through the shape
touching none of it are dropped (tools/assets/img3d/model_img3d.py lesser_side). A mooring post came with its cap hung
a hand above its stump, and the harness's floating-part check, by pieces' boxes, passed it, 12-15."""
import re
from pathlib import Path

import numpy as np

SRC = (Path(__file__).resolve().parents[1] / "assets" / "img3d" / "model_img3d.py").read_text()
NS = {}
exec(re.search(r"# --- one body ---\n(.*?)# --- one body end ---", SRC, re.S).group(1), NS)
lesser_side = NS["lesser_side"]


def box(x0, y0, z0, x1, y1, z1, n=6):
    """A box's surface as small faces: (lo, hi, area) rows."""
    lo, hi, ar = [], [], []
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        mn, mx = [x0, y0, z0], [x1, y1, z1]
        for end in (mn[ax], mx[ax]):
            for i in range(n):
                for j in range(n):
                    a, b = [0.0] * 3, [0.0] * 3
                    a[ax] = b[ax] = end
                    for k, t in zip(o, (i, j)):
                        w = (mx[k] - mn[k]) / n
                        a[k], b[k] = mn[k] + t * w, mn[k] + (t + 1) * w
                    lo.append(a); hi.append(b)
                    ar.append(np.prod([b[k] - a[k] for k in o]))
    return np.array(lo), np.array(hi), np.array(ar)


def join(*bs):
    return tuple(np.concatenate([b[i] for b in bs]) for i in range(3))


def test_a_cap_hung_above_its_stump_is_dropped():
    stump, cap = box(0, 0, 0, 0.3, 0.3, 1.0), box(0, 0, 1.15, 0.3, 0.3, 1.3)
    lo, hi, ar = join(stump, cap)
    d = lesser_side(lo, hi, ar)
    n = len(stump[2])
    assert not d[:n].any() and d[n:].all()


def test_one_body_and_things_that_touch_are_left():
    assert not lesser_side(*box(0, 0, 0, 0.3, 0.3, 1.0)).any()
    table = join(box(0, 0, 0.7, 1, 1, 0.75), *[box(x, y, 0, x + 0.05, y + 0.05, 0.7) for x in (0, 0.95) for y in (0, 0.95)])
    assert not lesser_side(*table).any()                         # (legs under a top: no plane passes through air only)
    lamp = join(box(0, 0, 0, 0.2, 0.2, 0.3), box(0.09, 0.09, 0.3, 0.11, 0.11, 0.6))      # (a chain from a lantern)
    assert not lesser_side(*lamp).any()


def test_two_things_of_a_size_are_left_and_a_small_one_beside_goes():
    twins = join(box(0, 0, 0, 0.3, 0.3, 1.0), box(0.6, 0, 0, 0.9, 0.3, 1.0))
    assert not lesser_side(*twins).any()                         # (neither is clearly the lesser: nothing is guessed)
    a, b = box(0, 0, 0, 0.5, 0.5, 1.0), box(0.8, 0, 0, 0.9, 0.1, 0.1)
    d = lesser_side(*join(a, b))
    assert not d[:len(a[2])].any() and d[len(a[2]):].all()
    tiny = join(box(0, 0, 0, 0.3, 0.3, 1.0), box(0, 0, 1.005, 0.3, 0.3, 1.1))            # (a hair's gap: one body)
    assert not lesser_side(*tiny).any()


def test_a_made_model_in_pieces_is_made_again(tmp_path):
    import sys
    A = Path(__file__).resolve().parents[1] / "assets"
    sys.path[:0] = [str(A / "places"), str(A / "img3d"), str(A)]
    import one_body as OB
    import piece_parts as PP
    import pieces as PC
    post = [{"shape": "box", "name": "stump", "at": [0, 0, 0], "size_m": [0.3, 0.3, 1.0], "yaw_deg": 0, "material": "timber"}]
    cap = [{"shape": "box", "name": "cap", "at": [0, 0, 1.15], "size_m": [0.3, 0.3, 0.15], "yaw_deg": 0, "material": "timber"}]
    whole, broken = tmp_path / "a" / "whole.glb", tmp_path / "b" / "broken.glb"
    for f, parts in ((whole, post), (broken, post + cap)):
        f.parent.mkdir()
        PP.write_glb(PP.mesh(parts), f)
    assert not OB.in_pieces(whole) and OB.in_pieces(broken)
    rec = {"asset_id": "x", "source": "generated", "tags": ["img3d", "trellis2"], "_glb": str(broken),
           "size_m": [0.3, 0.3, 1.3], "dims_m": [0.3, 0.3, 1.3]}
    assert PC.in_pieces(rec) and PC.shrunk(rec)
    assert (broken.parent / "one_body.json").exists()                          # (judged once, kept beside it)
    assert not PC.shrunk(dict(rec, _glb=str(whole)))
    assert not PC.in_pieces(dict(rec, piece_kind="terrain"))                   # (a place's land is in many parts)
    assert not PC.in_pieces(dict(rec, source="scripted")) and not PC.in_pieces(dict(rec, _glb=None))
