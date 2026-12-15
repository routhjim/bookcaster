"""What the plan builds that its drawing shows only far off stands in the far ring, and a town with no roofs of its
own is roofed as the place's buildings (tools/assets/scenes/world_land.py far_as_drawn, town_roofs). A harbour's
"distant town", drawn on a headland across the water, stood 70 m from the quay under orange tiles, 12-15."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import world_land as WL  # noqa: E402

READ = {"shows": ["Stone building with wreathed door; 1; middle distance; left; about 6 m tall; grey stone.",
                  "Stone building; 1; middle distance; left; about 7 m tall; grey stone.",
                  "Distant town buildings; 1; far; right; about 50 m across; pale stone.",
                  "Church spire; 1; far; right; about 20 m tall; pale stone.",
                  "Wooden barrel; 1; middle distance; left; about 0.8 m tall; brown wood."]}


def parts():
    return [{"kind": "building", "name": "stone warehouse", "at": [-7, 5, 0], "roof_material": "slate"},
            {"kind": "building", "name": "second stone building", "at": [-7, 10, 0], "roof_material": "slate"},
            {"kind": "town", "name": "distant town", "at": [40, 60, 0], "size_m": [50, 30]},
            {"kind": "building", "name": "church spire", "at": [45, 65, 0], "roof_material": "slate"},
            {"kind": "barrel", "name": "wooden barrel", "at": [-5, 3, 0]}]


def test_what_is_drawn_far_stands_far_along_its_bearing():
    out = WL.far_as_drawn(parts(), READ, 7.0)
    least = 7.0 + WL.RINGS["far"][0] + WL.FAR_PAST_M
    for i in (2, 3):
        a0, a1 = parts()[i]["at"], out[i]["at"]
        assert abs(math.hypot(a1[0], a1[1]) - least) < 0.05 and a1[2] == 0
        assert abs(math.atan2(a1[1], a1[0]) - math.atan2(a0[1], a0[0])) < 1e-3
    assert [p["at"] for p in out[:2]] == [[-7, 5, 0], [-7, 10, 0]] and out[4]["at"] == [-5, 3, 0]   # (near ones stay)


def test_one_already_far_and_a_sheet_not_read_are_left():
    p = parts()
    p[2]["at"] = [300, 200, 0]
    assert WL.far_as_drawn(p, READ, 7.0)[2]["at"] == [300, 200, 0]
    assert WL.far_as_drawn(parts(), {}, 7.0) == parts()


def test_a_town_is_roofed_as_the_places_buildings():
    out = WL.town_roofs(parts())
    assert out[2]["roof_material"] == "slate"
    p = parts()
    p[2]["roof_material"] = "thatch"
    assert WL.town_roofs(p)[2]["roof_material"] == "thatch"
    assert "roof_material" not in WL.town_roofs([parts()[2]])[0]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")
