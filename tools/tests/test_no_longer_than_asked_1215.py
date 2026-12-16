"""A made thing is no longer than it was asked, whichever way up it came (12-15: a rigging rope asked 2.66 m tall
was made lying and scaled by its height: 30 m long, 2 m thick, across a ship's deck)."""
import ast
from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "assets" / "img3d" / "model_img3d.py").read_text()


def fn():
    ns = {}
    for node in ast.parse(SRC).body:
        if (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "BOX_MOST") or (
                isinstance(node, ast.FunctionDef) and node.name == "no_longer_than_asked"):
            exec(compile(ast.Module([node], []), "m", "exec"), ns)
    return ns["no_longer_than_asked"], ns["BOX_MOST"]


def test_a_rope_made_lying_is_not_thirty_metres():
    f, k = fn()
    h, span = 0.0874, 1.0                       # (the mesh as made: long and lying)
    w = f(2.656, h, span, [0.228, 0.228, 2.656])
    assert abs(span * w / h - k * 2.656) < 1e-6 and w < 0.5


def test_a_thing_near_its_asked_size_is_left():
    f, _ = fn()
    assert f(0.8, 0.8, 1.3, [1.0, 0.5, 0.8]) == 0.8        # (a table a little wider than asked)
    assert f(2.0, 1.0, 0.3, [0.4, 0.4, 2.0]) == 2.0        # (an upright thing made upright)
    assert f(1.0, 1.0, 5.0, []) == 1.0                     # (no asked box: nothing to hold it to)


def test_one_made_swollen_before_is_made_again():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "places"))
    import pieces as P
    rope = {"source": "generated", "size_m": [0.228, 0.228, 2.656], "dims_m": [30.39, 1.98, 2.656]}
    assert P.swollen(rope)
    assert not P.swollen({"source": "generated", "size_m": [0.6, 0.45, 1.75], "dims_m": [3.2, 2.92, 1.75]})
    assert not P.swollen({"source": "library", "size_m": [1, 1, 1], "dims_m": [9, 1, 1]})
