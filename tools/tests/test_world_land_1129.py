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
    ("near", "right", "bushes", "thick", "slope"), ("middle", "left", "bushes", "thin", "low hills"),
    ("middle", "centre", "bare earth", "none", "level"), ("middle", "right", "stones", "thin", "slope"),
    ("far", "left", "trees", "thin", "high hills"), ("far", "centre", "short grass", "thin", "high hills"),
    ("far", "right", "sand", "none", "level")]]
COLS = {(c["row"], c["col"]): "#402010" for c in LAND}


def test_the_sheets_land_is_read_part_by_part(tmp_path):
    from PIL import Image
    pic = tmp_path / "sheet.png"
    Image.new("RGB", (300, 200), (90, 60, 30)).save(pic)
    seen = []

    def ask(jobs):
        seen.extend(jobs)
        return {j["id"]: {"cover": "Straw.", "thick": "Most", "lies": "low hills" if j["id"].startswith("far") else "Level ground", "also": "Stones."}
                for j in jobs if j["id"] != "middle_centre"}
    got = CC.read_land(pic, ask, 0.25)
    assert len(seen) == 9 and all(Path(j["image"]).exists() and set(j["ask"]) == {"cover", "thick", "lies", "also"} for j in seen)
    assert len(got) == 8 and ("middle", "centre") not in [(c["row"], c["col"]) for c in got]
    far = next(c for c in got if c["row"] == "far")
    assert far == {"row": "far", "col": far["col"], "cover": "straw", "thick": "thick", "lies": "low hills", "also": "stones"}
    # a far part is cut with its sky; the near parts are the picture's foot
    assert Image.open(tmp_path / "sheet_land" / "near_left.png").size[1] < 200 * 0.45
    assert Image.open(tmp_path / "sheet_land" / "far_left.png").size[1] > Image.open(pic).size[1] * 0.75 * 0.2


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
    # (the far ring: colour, rise, and scrub as few large masses)
    assert all(p["form"] == "bush" and p["tile_m"] > 30 for p in covers if p["name"].startswith("cover_far"))
    assert plan["materials"]["land_near_centre_crop"] == {"like": "crop", "color": "#462311", "color2": "#462311"}
    assert plan["materials"]["stone"]["panel_m"] == [0, 0, 0] and plan["materials"]["stone"]["color"].startswith("#")
    w = WP.build(plan)
    o = WP._Out()
    for p in rises:
        WP.rise(o, p)
    # the stage stays level; the land stands high somewhere beyond it
    assert all(WP.land_z(o, x, y) == 0 for x in (-6, 0, 6) for y in (-4, 0, 4))
    assert max(WP.land_z(o, p["at"][0], p["at"][1]) for p in rises) > 5
    assert all(e["material"] in w["materials"] for e in w["structure"])
    grown = [e for e in w["structure"] if e.get("name", "").startswith("cover_")]
    assert 200 < len(grown) < 9000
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


def test_straw_lies_flat_grass_stands_in_blades_and_far_land_carries_scrub():
    land = [dict(c, cover="straw", thick="thick", also="bushes") if c["row"] == "near" else
            dict(c, cover="dry grass", thick="thick") for c in LAND]
    plan = WL.lay(json.loads(json.dumps(PLAN)), {"land": land}, COLS)
    w = WP.build(plan)
    straw = [e for e in w["structure"] if e.get("name", "").startswith("cover_near")]
    # strewn straw: flat patches and stalks lying on the ground, nothing standing
    assert {e["kind"] for e in straw} == {"pole"}            # (stalks alone: a flat patch under them stood as a plate)
    assert all(abs(e["to"][2] - e["from"][2]) < 0.15 for e in straw if e["kind"] == "pole")
    grass = [e for e in w["structure"] if e.get("name", "").startswith("cover_middle")]
    blades = [e for e in grass if e.get("up")]
    assert len(blades) >= len(grass) / 2 and all(e["size_m"][2] > 1.5 * e["size_m"][0] for e in blades)
    # what stands scattered in it is its own cover, thin, in its own colour
    also = [e for e in w["structure"] if e.get("name", "").startswith("also_near")]
    assert also and all(e["material"].startswith("also_") and e["material"].endswith("_scrub") for e in also) \
        and len(also) < len(straw)          # (their own material, of the drawing's colour there, 12-13)
    far = [e for e in w["structure"] if e.get("name", "").startswith("cover_far")]
    assert far and all(e["size_m"][0] > 1 for e in far) and all(e["material"].endswith("scrub") for e in far)


def test_a_field_has_its_sheaves_carts_jars_and_bushes():
    sys.path.insert(0, str(A / "sets"))
    import layout as LY
    w = WP.build({"schema": "world/1", "parts": [
        {"kind": "sheaf", "name": "sheaf", "at": [3, 2, 0], "height_m": 1.6},
        {"kind": "stack", "name": "heap", "at": [-5, 4, 0], "diameter_m": 2.0, "height_m": 1.8},
        {"kind": "cart", "name": "cart", "at": [6, 6, 0], "size_m": [2.4, 1.3, 1.2], "load": "jars", "yaw_deg": 30},
        {"kind": "jars", "name": "pots", "at": [-3, 5, 0], "count": 5, "height_m": 0.8},
        {"kind": "trees", "name": "scrub", "area": [[8, 8], [14, 14]], "count": 4, "height_m": [0.5, 0.9]}]})
    kinds = {e["name"]: set() for e in w["structure"]}
    for e in w["structure"]:
        kinds[e["name"]].add(e["kind"])
    assert kinds["sheaf"] == {"cone", "pole", "ball"} and kinds["heap"] == {"ball", "cone"}
    down = [e for e in w["structure"] if e["name"] == "sheaf" and e.get("up") == [0, 0, -1]]
    assert len(down) == 1 and down[0]["base"][2] == 1.6                # (its head spreads upward to its full height)
    assert sum(e["name"] == "cart_wheel" for e in w["structure"]) == 2 and "cart_jar" in kinds
    assert kinds["scrub"] == {"ball"} and not any(e["material"] == "timber" for e in w["structure"] if e["name"] == "scrub")
    assert sorted(round(s[5], 2) for s in w["solids"]) == [0.8, 1.2, 1.8, 1.84]      # (bushes stop nobody)
    ex = LY.expand({"size_m": [12, 6, 8], "structure": w["structure"], "lights": [], "fixtures": [], "props": []}, {})
    cones = [p for p in ex["prims"] if p["m"] == "cone"]
    assert len(cones) == 3 and all("z" in p for p in cones)


def test_a_far_town_stands_up_its_own_slope_lit_and_large_enough_to_see_on_the_land():
    plan = WL.lay(json.loads(json.dumps(PLAN)), {"land": LAND}, COLS)
    plan["parts"].insert(0, {"kind": "town", "name": "far town", "at": [60, 240, 0], "size_m": [30, 20], "count": 20})
    plan["parts"].insert(0, {"kind": "rock", "name": "far stone", "at": [-150, 200, 0], "size_m": 2.0})
    w = WP.build(plan)
    houses = [e for e in w["structure"] if e["kind"] == "box" and e["name"].startswith("far town_") and "window" not in e["name"]]
    lit = [e for e in w["structure"] if e["name"].endswith("_window")]
    assert len(houses) == WP.TOWN_LEAST and len(lit) > 10 and {e["material"] for e in lit} == {"glow_warm"}
    xs = [e["base"][0] for e in houses]
    assert max(xs) - min(xs) > 0.2 * 247                    # (wide enough for how far off it is)
    tops = sorted(e["base"][2] + e["size_m"][2] for e in houses)
    assert tops[-1] - tops[0] > 8                           # (its back stands over its front)
    # written on level ground, a thing stands on the land that rises under it
    o = WP._Out()
    for p in plan["parts"]:
        if p["kind"] == "rise":
            WP.rise(o, p)
    stone = next(e for e in w["structure"] if e["name"] == "far stone")
    # (on the nearest of the land's rises to it: 12-13 rises are narrower, WL.RISE_WIDE_MOST_M)
    r_ = min((p for p in plan["parts"] if p["kind"] == "rise"),
             key=lambda p: (p["at"][0] + 150) ** 2 + (p["at"][1] - 200) ** 2)
    plan["parts"][plan["parts"].index(next(p for p in plan["parts"] if p["name"] == "far stone"))]["at"] = list(r_["at"])
    w = WP.build(plan)
    stone = next(e for e in w["structure"] if e["name"] == "far stone")
    assert WP.land_z(o, *r_["at"][:2]) > 1 and stone["center"][2] > WP.land_z(o, *r_["at"][:2]) - 0.01
