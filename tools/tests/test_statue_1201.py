"""Statues (12-01): a newborn and a winged being are made as plain-mesh figures, laid on a bed's top or staged aloft,
and said so to the redraw (tools/assets/story_keys.py STATUE, scenes/lying.py, redraw/redraw.py)."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "scenes"), str(A / "redraw")]

import lying  # noqa: E402
import redraw  # noqa: E402
import story_keys as SK  # noqa: E402


def _keys(looks):
    k = object.__new__(SK.Keys) if hasattr(SK, "Keys") else None
    if k is None:
        k = object.__new__(next(v for v in vars(SK).values() if isinstance(v, type) and hasattr(v, "statue_of")))
    k.look = {"characters": looks}
    return k


def test_who_is_a_statue():
    k = _keys({"Baby Jesus": "a boy of about 0, wispy black hair, wrapped snugly in white linen swaddling clothes",
               "The Angel": "a man of about 25, long fair hair, wearing a white robe, with great feathered wings",
               "Mary": "a woman of about 17, wearing a blue mantle"})
    b, a = k.statue_of("Baby Jesus"), k.statue_of("The Angel")
    assert b["kind"] == "lying" and b["longest_m"] == SK.STATUE_BABY_M and "newborn" in b["look"]
    assert a["kind"] == "aloft" and a["aloft_m"] == SK.ALOFT_M and "wings spread" in a["look"]
    assert k.statue_of("Mary") is None


def test_a_lying_statue_is_laid_on_the_bed_top(tmp_path):
    lib = tmp_path / "library"
    d = lib / "prop" / "manger_x"
    d.mkdir(parents=True)
    (d / "asset.json").write_text(json.dumps({"size_m": [0.7, 1.2, 0.8], "supports": [{
        "posture": "lying", "box": {"x_m": [-0.3, 0.3], "y_m": [-0.5, 0.5], "top_z_m": 0.62}}]}))
    s = lib / "set" / "stable_x"
    s.mkdir(parents=True)
    (s / "spec.json").write_text(json.dumps({"fixtures": [{"asset": "manger_x", "name": "manger", "position": [2.0, 1.0],
                                                          "facing": [0, -1]}], "props": []}))
    spec = {"set": "stable_x", "characters": {"e": {"asset": "baby_x", "statue": "lying", "lie_on": True,
                                                    "position": [1.5, 1.2], "facing": [1, 0]}}}
    lying.plan(spec, lib)
    c = spec["characters"]["e"]
    assert c["position"] == [2.0, 1.0] and c["z_m"] == 0.62 and "lie_on" not in c and c["_lie"]["bed"] == "manger"


def test_redraw_says_a_statue_lies_or_hovers():
    ppl = [("e", [0.4, 0.5, 0.5, 0.6], 0.0, "standing", 0.0, None),
           ("f", [0.3, 0.0, 0.7, 0.4], 0.0, "standing", 0.0, None)]
    w = redraw.people_words(ppl, cast={"e": {"noun": "baby", "statue": "lying"},
                                       "f": {"noun": "man", "statue": "aloft"}})
    assert "tiny newborn lying on its back" in w
    assert "high in the air above the ground, hovering" in w


def test_a_creature_with_no_rig_is_a_standing_statue():
    k = _keys({"Old Eli's Dog": "a shaggy grey sheepdog with a simple rope collar"})
    d = k.statue_of("Old Eli's Dog", beast=True)
    assert d["kind"] == "standing" and d["longest_m"] == 1.0 and "standing on all its feet" in d["look"]
    assert k.statue_of("Old Eli's Dog") is None
