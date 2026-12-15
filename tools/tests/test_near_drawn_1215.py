"""A place in the open holds what its drawing shows near, each thing made from its own cut and stood where measured,
as a room does; what is far stays the land's (tools/assets/sets/place_build.py near_drawn). Of twelve things a
harbour's drawing was read, cut and measured for, none stood in its set, 12-15."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402


def test_near_things_are_made_and_far_ones_vessels_and_parts_of_others_are_not(tmp_path):
    cuts = {}
    for k in ("s2", "s5", "s7", "s9", "s20", "s30", "s31"):
        (tmp_path / f"{k}.png").write_bytes(b"x")
        cuts[k] = str(tmp_path / f"{k}.png")
    depth = {"drawn": [
        {"id": "s2", "name": "wooden mooring post", "box": [0.37, 0.31, 0.42, 0.75], "words": "wood, grey-brown", "said_m": 1.5},
        {"id": "s3", "name": "wooden mooring post", "box": [0.44, 0.38, 0.47, 0.62], "of": "p2"},
        {"id": "s5", "name": "rope coil", "box": [0.39, 0.55, 0.43, 0.75], "said_m": 0.8},
        {"id": "s7", "name": "lantern", "box": [0.41, 0.42, 0.43, 0.52], "said_m": 0.4},
        {"id": "s9", "name": "evergreen garland", "box": [0.0, 0.0, 0.6, 0.6]},              # (misboxed: not measured)
        {"id": "s20", "name": "sailing boat", "box": [0.5, 0.2, 0.7, 0.8]},
        {"id": "s30", "name": "church spire", "box": [0.8, 0.3, 0.82, 0.4]},
        {"id": "s31", "name": "barrel", "box": [0.1, 0.4, 0.2, 0.5]}]}                         # (no measure of it)
    measured = {"s2": {"_drawn_xy": [-0.5, 1.5], "at_xy": [-0.5, 1.5]}, "s5": {"_drawn_xy": [-0.4, 1.5], "at_xy": [-0.4, 1.5]},
                "s7": {"_drawn_xy": [-0.6, 3.4], "at_xy": [-0.6, 3.4], "at_z": 0.7},
                "s20": {"_drawn_xy": [4.0, 6.0], "at_xy": [4.0, 6.0], "_vessel": True},
                "s30": {"_drawn_xy": [60.0, 140.0], "at_xy": [6.7, 6.7]}, "p2": {"_drawn_xy": [0, 3], "at_xy": [0, 3]}}
    sp = {"pieces": [{"id": "p2", "kind": "landmark", "look": "A mooring post"}], "period_words": "1820s"}
    got = PB.near_drawn(sp, depth, cuts, measured, {"stage_m": [14, 14, 10]})
    assert [q["id"] for q in got] == ["s2", "s5", "s7"]
    assert got[0]["source"] == cuts["s2"] and got[0]["_drawn"] and got[0]["look"].startswith("wooden mooring post, wood")
    assert PB.near_drawn(sp, depth, {}, measured, {"stage_m": [14, 14, 10]}) == []            # (no cuts: none made)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(Path(__import__("tempfile").mkdtemp()))
    print("ok")


def test_the_plans_guess_of_a_drawn_thing_goes_and_the_rest_stays():
    own = [{"id": "s13", "look": "wooden barrel, brown; 1820s"}, {"id": "s7", "look": "lantern, brass"}]
    plan = {"stage_m": [14, 14, 10], "parts": [
        {"kind": "block", "name": "cobblestone quay", "at": [0, 0, -0.5]},
        {"kind": "block", "name": "wooden crate", "at": [-4, 3, 0]},
        {"kind": "barrel", "name": "wooden barrel", "at": [-5, 3, 0]},
        {"kind": "barrel", "name": "deck barrel", "at": [2, -3, 0]},
        {"kind": "lantern", "name": "hanging lantern", "at": [1.6, 3, 1.0]},
        {"kind": "lantern", "name": "harbour lantern", "at": [60, 3, 1.0]},
        {"kind": "pole", "name": "mooring piling", "at": [1.6, 3, 0], "to": [1.6, 3, 1.2]},
        {"kind": "garland", "name": "evergreen garland", "from": [1.6, 8, 1.3], "to": [1.6, 3, 1.0]},
        {"kind": "building", "name": "stone warehouse", "at": [-7, 5, 0]},
        {"kind": "rise", "name": "barrel", "_land": True, "at": [0, 5, 0]}]}
    out = [p["name"] for p in PB.open_plan_less_drawn(plan, own)["parts"]]
    assert out == ["cobblestone quay", "wooden crate", "harbour lantern", "mooring piling", "evergreen garland",
                   "stone warehouse", "barrel"]
    assert PB.open_plan_less_drawn(plan, []) is plan


def test_openings_and_what_is_strung_are_not_made_from_a_cut(tmp_path):
    cuts = {}
    for k in ("s1", "s2", "s3"):
        (tmp_path / f"{k}.png").write_bytes(b"x")
        cuts[k] = str(tmp_path / f"{k}.png")
    depth = {"drawn": [{"id": "s1", "name": "wooden door", "box": [0, 0, 0.1, 0.1]},
                       {"id": "s2", "name": "evergreen garland", "box": [0, 0, 0.1, 0.1]},
                       {"id": "s3", "name": "rope coil", "box": [0, 0, 0.1, 0.1]}]}
    m = {k: {"_drawn_xy": [0, 1], "at_xy": [0, 1]} for k in cuts}
    assert [q["id"] for q in PB.near_drawn({"pieces": []}, depth, cuts, m, {"stage_m": [14, 14, 10]})] == ["s3"]
