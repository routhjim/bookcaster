"""11-29: the land of a solid world is laid from its drawn sheet: its rolling and what grows, by rule, from tiles
built once and cloned. Made-up places only."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "places", "scenes", ""):
    sys.path.insert(0, str(A / sub))
import concept as CC  # noqa: E402
import world_land as WL  # noqa: E402
import world_parts as WP  # noqa: E402

PLAN = {"schema": "world/1", "stage_m": [12, 8, 6], "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
        "parts": [{"kind": "building", "name": "pump house", "at": [0, 14, 0], "size_m": [4, 4, 3]},
                  {"kind": "hill", "name": "far ridge", "at": [0, 300, 0], "size_m": [400, 150, 40]}],
        "spots": {"p1": {"at": [3, 1]}}}
LAND = [{"row": r, "col": c, "cover": cv, "thick": t, "lies": l} for r, c, cv, t, l in [
    ("near", "left", "short grass", "thin", "level"), ("near", "centre", "grain", "thick", "level"),
    ("near", "right", "bushes", "thick", "rising"), ("middle", "left", "bushes", "thin", "low hill"),
    ("middle", "centre", "bare earth", "none", "level"), ("middle", "right", "stones", "thin", "rising"),
    ("far", "left", "trees", "thin", "high hill"), ("far", "centre", "short grass", "thin", "high hill"),
    ("far", "right", "sand", "none", "level")]]
COLS = {(c["row"], c["col"]): "#402010" for c in LAND}


def test_the_sheets_land_is_read_part_by_part():
    said = ("near left; short grass; thin; level\\nNear centre: grain; thick; level\\n3. near right; bushes; thick; rising\\n"
            "middle left; tall grass; none; low hill\\nfar centre; bare earth; none; high hill\\nnonsense line")
    got = CC.land_of(said.replace("\\n", "\n"))
    assert [(c["row"], c["col"]) for c in got] == [("near", "left"), ("near", "centre"), ("near", "right"),
                                                   ("middle", "left"), ("far", "centre")]
    assert got[1] == {"row": "near", "col": "centre", "cover": "grain", "thick": "thick", "lies": "level"}
    assert got[3]["cover"] == "tall grass" and got[3]["thick"] == "none" and got[4]["lies"] == "high hill"


def test_the_land_rolls_and_grows_as_the_sheet_shows_and_keeps_the_stage():
    plan = WL.lay(json.loads(json.dumps(PLAN)), {"land": LAND}, COLS)
    kinds = [p["kind"] for p in plan["parts"]]
    assert "hill" not in kinds and "building" in kinds                 # (the land's rises stand for the far hills)
    rises = [p for p in plan["parts"] if p["kind"] == "rise"]
    covers = [p for p in plan["parts"] if p["kind"] == "cover"]
    assert rises and covers and kinds.index("rise") < kinds.index("cover")
    # (what lies behind the sheet's camera is laid as what lies before it)
    assert any(p["name"].endswith("_back") for p in covers) and any("_back_" in p["name"] for p in rises)
    for p in rises:                        # no rise stands as a dome
        assert p["size_m"][2] <= min(p["size_m"][:2]) / 5 + 0.01
    assert not any(p["name"].startswith("cover_far") for p in covers)   # (the far ring: colour and rise alone)
    assert plan["materials"]["land_near_centre_crop"] == {"like": "crop", "color": "#462311", "color2": "#462311"}
    w = WP.build(plan)
    o = WP._Out()
    for p in rises:
        WP.rise(o, p)
    # the stage stays level; the land stands high somewhere beyond it
    assert all(WP.land_z(o, x, y) == 0 for x in (-6, 0, 6) for y in (-4, 0, 4))
    assert max(WP.land_z(o, p["at"][0], p["at"][1]) for p in rises) > 5
    assert all(e["material"] in w["materials"] for e in w["structure"])
    grown = [e for e in w["structure"] if e.get("name", "").startswith("cover_")]
    assert 200 < len(grown) < 4000
    # on the stage and by a spot nothing stands high; nothing grows in the pump house
    for e in grown:
        if e["kind"] != "ball":
            assert not (abs(e["base"][0]) < 6 and abs(e["base"][1]) < 4)     # (no bed of grain under the people)
            continue
        x, y, z = e["center"]
        if abs(x) <= 6 and abs(y) <= 4:
            assert e["size_m"][2] <= WP.LOW_M * 1.4 + 1e-6
        assert not (abs(x) < 1.9 and abs(y - 14) < 1.9)
    # what grows on a rise stands on it
    assert max(e["center"][2] for e in grown if e["kind"] == "ball") > 1.0
    assert WP.build(plan)["structure"] == w["structure"]               # (the same world every time)


def test_a_sheet_without_its_land_leaves_the_plan_as_it_was():
    assert WL.lay(PLAN, {"land": LAND[:3]}, COLS) is PLAN and WL.lay(PLAN, {}, COLS) is PLAN
