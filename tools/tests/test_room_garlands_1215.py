"""The plan's garlands stay in a drawn room where no drawn garland stands as a piece, and hang under the ceiling the
room is measured to (tools/assets/sets/place_build.py garlands_kept, hung_in_room). A cabin's three garlands along its
beams were taken out for the drawing's one, whose model had no fit, and stood above its 2.1 m ceiling, 12-15."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402

G = [{"kind": "garland", "name": "evergreen garland", "from": [-2.0, y, 2.2], "to": [2.0, y, 2.2], "thick_m": 0.2}
     for y in (-1.5, 0.0, 1.5)]
ROOM = {"kind": "room", "name": "cabin", "at": [0, 0, 0], "size_m": [4.05, 4.52, 2.11]}


def test_the_plans_garlands_come_back_when_no_drawn_one_stands():
    plan = {"parts": [ROOM]}
    out = PB.garlands_kept(plan, G, [{"id": "s1", "kind": "table", "look": "wooden table"}])
    assert [p["kind"] for p in out["parts"]] == ["room", "garland", "garland", "garland"]
    # (a drawn garland or wreath that stands as a piece is the room's own)
    for pc in ({"kind": "work_piece", "look": "evergreen garland with red bows"}, {"kind": "wreath", "look": "x"},
               {"kind": "work_piece", "called": "Christmas wreath", "look": ""}):
        assert PB.garlands_kept(plan, G, [pc]) is plan
    assert PB.garlands_kept(plan, [], []) is plan
    has = {"parts": [ROOM, G[0]]}
    assert PB.garlands_kept(has, G, []) is has


def test_garlands_hang_under_the_measured_ceiling_within_the_walls():
    out = PB.hung_in_room({"parts": [ROOM] + G})
    top = 2.11 - PB.HUNG_UNDER_M - 0.1
    for p in out["parts"][1:]:
        assert abs(p["from"][2] - top) < 1e-6 and abs(p["to"][2] - top) < 1e-6
        assert abs(p["from"][0] + (4.05 / 2 - PB.HUNG_IN_M)) < 1e-3 and abs(p["to"][0] - (4.05 / 2 - PB.HUNG_IN_M)) < 1e-3
    assert G[0]["from"] == [-2.0, -1.5, 2.2]                                   # (the plan's own is not changed)
    low = {"parts": [ROOM, dict(G[0], **{"from": [-1, 0, 1.5], "to": [1, 0, 1.5]})]}
    assert PB.hung_in_room(low)["parts"][1]["from"] == [-1, 0, 1.5]
    assert PB.hung_in_room({"parts": G}) == {"parts": G}                       # (no room: in the open, as written)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")
