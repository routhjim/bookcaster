"""The plan's rows of uprights that reach out over the water of a shore taken from its drawing are laid along that
shore's edge, with what the plan hung on them, and a drawn board to walk on is a flat plank across the edge
(tools/assets/sets/place_build.py row_along_shore, boards_laid). A harbour's pilings, garlands and lanterns stood in the
water and behind the eye, and its ramp to the ship was a square table in the middle of the quay, 12-15."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402

SHORE = {"way": "x", "edge_m": 2.0}


def plan():
    posts = [{"kind": "pole", "name": "piling", "at": [x, -3, 0], "to": [x, -3, 1.4]} for x in (8, 3, -2, -7)]
    return {"parts": posts + [
        {"kind": "lantern", "name": "lantern", "at": [8, -3, 1.2]},
        {"kind": "garland", "name": "garland", "at": [8, -3, 1.3], "from": [8, -3, 1.3], "to": [3, -3, 1.0]},
        {"kind": "garland", "name": "wreath", "at": [-7, 2.5, 2], "from": [-7, 2.5, 2], "to": [-7, 2.5, 2]},
        {"kind": "barrel", "name": "barrel", "at": [-5, 3, 0]},
        {"kind": "ship", "name": "brig", "at": [5, -3, -1]},
        {"kind": "pole", "name": "spar", "at": [0, 5, 3], "to": [2, 5, 3]}],
        "spots": {"p1": {"at": [6.7, -3]}, "p4": {"at": [-6.7, 1.9]}}}


def test_a_row_out_over_the_water_lies_along_the_shore_with_what_hangs_on_it():
    p = plan()
    r = PB.row_along_shore(p, SHORE)
    assert r["rows"] == 1
    x = SHORE["edge_m"] - PB.ROW_IN_M
    assert [q["at"][:2] for q in p["parts"][:4]] == [[x, 8], [x, 3], [x, -2], [x, -7]]
    assert [q["to"][:2] for q in p["parts"][:4]] == [[x, 8], [x, 3], [x, -2], [x, -7]]
    assert p["parts"][0]["to"][2] == 1.4
    assert p["parts"][4]["at"] == [x, 8, 1.2]                                     # (the lantern on its post)
    assert p["parts"][5]["from"] == [x, 8, 1.3] and p["parts"][5]["to"] == [x, 3, 1.0]
    assert p["parts"][6]["at"] == [-7, 2.5, 2] and p["parts"][7]["at"] == [-5, 3, 0]   # (what stood elsewhere stays)
    assert p["parts"][8]["at"] == [5, -3, -1] and p["parts"][9]["at"] == [0, 5, 3]
    assert p["spots"]["p1"]["at"][0] <= SHORE["edge_m"] - PB.ROW_IN_M and p["spots"]["p4"]["at"] == [-6.7, 1.9]


def test_a_row_on_the_land_and_no_shore_are_left():
    p = plan()
    for q in p["parts"][:4]:
        q["at"][0] -= 10
        q["to"][0] -= 10
    assert PB.row_along_shore(p, SHORE) is None
    assert PB.row_along_shore(plan(), None) is None
    p = plan()
    p["parts"] = p["parts"][:2]                                                   # (two posts are no row)
    assert PB.row_along_shore(p, SHORE) is None


def test_a_shore_the_other_way():
    p = plan()
    for q in p["parts"]:
        for k in ("at", "to", "from"):
            if k in q:
                q[k][0] = -q[k][0]
    PB.row_along_shore(p, {"way": "-x", "edge_m": 2.0})
    assert [q["at"][:2] for q in p["parts"][:4]] == [[-1.6, -8], [-1.6, -3], [-1.6, 2], [-1.6, 7]]


def test_board_heads():
    assert PB.board_head("A heavy wooden hinged ramp connecting the quay to the deck of the moored vessel")
    assert PB.board_head("gangplank, weathered") and PB.board_head("a narrow gang-plank to the ship")
    assert not PB.board_head("a barrel beside the gangplank") and not PB.board_head("a table of rough planks")
    assert not PB.board_head("A mooring post")


def test_a_drawn_ramp_is_a_plank_across_the_shore():
    m = {"p3": {"at_xy": [-0.3, 0.5], "_seen_size_m": [1.8, 1.8, 0.73], "at_z": 0.4},
         "p2": {"at_xy": [-0.5, 3.1], "_seen_size_m": [0.4, 0.4, 2.0]}}
    w = {"p3": "A heavy wooden hinged ramp connecting the quay to the deck", "p2": "A mooring post"}
    assert PB.boards_laid(m, w, SHORE) == ["p3"]
    L = m["p3"]["_seen_size_m"][1]
    assert m["p3"]["_seen_size_m"] == [PB.BOARD_M[0], L, PB.BOARD_M[1]] and 2.4 <= L <= 2.6 and m["p3"]["_board"]
    assert abs(m["p3"]["at_xy"][0] + L / 2 - (2.0 + PB.BOARD_PAST_M)) < 0.01 and m["p3"]["at_xy"][1] == 0.5
    assert m["p3"]["facing_xy"] == [1.0, 0.0] and "at_z" not in m["p3"]
    assert m["p2"]["_seen_size_m"] == [0.4, 0.4, 2.0]
    m = {"p3": {"at_xy": [-0.3, 0.5]}}
    assert PB.boards_laid(m, w, None) == ["p3"] and m["p3"]["at_xy"] == [-0.3, 0.5]
    assert m["p3"]["_seen_size_m"][1] == PB.BOARD_L_M[0]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")
