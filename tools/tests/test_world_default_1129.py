"""A place in the open is built as a solid world by default: its own written plan, or the book's own world."""
import json
import math
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "places", "scenes", ""):
    sys.path.insert(0, str(A / sub))
import story_keys as SK  # noqa: E402
import world_plan as WQ  # noqa: E402

PLAN = {"schema": "world/1", "stage_m": [16, 8, 6], "night": False,
        "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
        "parts": [{"kind": "building", "name": "pump house", "at": [4, 2, 0], "size_m": [3, 3, 2.5]}],
        "spots": {"p1": {"at": [4, 2], "facing": [0, -1]}}}
SPEC = {"place": "Meadow (outside)", "kind": "outdoors", "pieces": [{"id": "p1", "kind": "landmark", "look": "a hand pump"}]}


def test_a_spot_in_a_solid_is_told_where_to_go():
    f = WQ.faults(PLAN, SPEC)
    assert len(f) == 1 and 'spot "p1"' in f[0] and "[4, 2]" in f[0]
    to = WQ.clear_of([4.2, 2.0], [4, 2, 1.5, 1.5, 0, 2.5, 0])
    assert to == [6.1, 2.0]                                   # (out of the nearest side, clear of it)
    good = json.loads(json.dumps(PLAN))
    good["spots"]["p1"]["at"] = WQ.clear_of([4, 2], [4, 2, 1.5, 1.5, 0, 2.5, 0])
    assert WQ.faults(good, SPEC) == []


class _S(SK.Story):
    def __init__(self, book, work):
        self.book, self.work = book, work

    def d(self, place):
        return self.work


def test_which_world_a_place_is_built_from(tmp_path):
    s = _S(tmp_path, tmp_path / "w")
    (tmp_path / "w").mkdir()
    assert s.world_args("Meadow (outside)") == []
    (tmp_path / "w" / "world_plan.json").write_text(json.dumps(PLAN))
    assert s.world_args("Meadow (outside)") == ["--world-plan", tmp_path / "w" / "world_plan.json"]
    (tmp_path / "world.json").write_text(json.dumps({"places": {"Meadow (outside)": {}}}))
    assert s.world_args("Meadow (outside)") == ["--world", tmp_path / "world.json"]       # (the book's own first)
    assert s.world_args("Jetty (outside)")[0] == "--world-plan"


def test_the_plan_is_asked_to_dress_the_place_and_hills_stand_far():
    """Every dressing kind the builder has is offered to the plan's writer, and a hill is far land."""
    import world_plan as WPL
    import world_parts as WP
    spec = {"place": "Meadow (outside)", "kind": "outdoors", "room": "a meadow by a jetty", "pieces": []}
    t = WPL.prompt(spec, None, "night")
    for k in WP.KINDS:
        assert f'"{k}"' in t or k in WP.LAND_KINDS, k
    plan = {"schema": "world/1", "stage_m": [20, 20, 8], "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
            "parts": [{"kind": "hill", "name": "near hill", "at": [60, 0, 0], "size_m": [80, 200, 30], "material": "grass"},
                      {"kind": "garland", "name": "swag", "from": [-4, 6, 2.2], "to": [4, 6, 2.2], "sag_m": 0.3},
                      {"kind": "lantern", "name": "lantern", "at": [5, 5, 1.8]},
                      {"kind": "bench", "name": "bench", "at": [-5, 5, 0], "size_m": [1.6, 0.4, 0.45]}],
            "spots": {}}
    f = WPL.faults(plan, spec)
    assert len(f) == 1 and "near hill" in f[0] and "far land" in f[0], f
    plan["parts"][0]["at"] = [200, 0, 0]
    assert WPL.faults(plan, spec) == []
    w = WP.build(plan)
    rises = [e for e in w["structure"] if e.get("name") == "near hill"]
    # rounded rises, never boxes: each a flattened ball standing on the ground, as high as the hill at most
    for e in rises:
        top = e["center"][2] + e["size_m"][2] / 2
        assert e["kind"] == "ball" and 0 < top <= 80 / WP.HILL_FLAT + 1e-6 and e["center"][2] < 0   # a low cap, sunk


def test_the_makers_mood_is_said_and_the_dressing_is_kept_small():
    import world_plan as WPL
    spec = {"place": "Meadow (outside)", "kind": "outdoors", "room": "a meadow by a jetty", "pieces": []}
    assert "feeling" not in WPL.prompt(spec, None, "night")
    assert "this feeling in how the place is built and dressed: quiet and wintry" in WPL.prompt(spec, None, "night", "quiet and wintry")
    plan = {"schema": "world/1", "stage_m": [20, 20, 8], "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
            "parts": [{"kind": "block", "name": f"pebble {i}", "at": [5 + i * 0.1, 5, 0], "size_m": [0.2, 0.2, 0.1],
                       "material": "stone"} for i in range(5)]
            + [{"kind": "lantern", "name": f"lantern {i}", "at": [6, -8 + i * 0.4, 1.8]} for i in range(WPL.MAX_DRESSING + 1)],
            "spots": {}}
    f = WPL.faults(plan, spec)
    assert any("dressing parts: at most" in x for x in f) and any("too small to be parts" in x for x in f), f
    # an answer that ran on until it was cut off is told so
    said = []

    def ask(url, text, cache):
        said.append(text)
        return '{"schema": "world/1", "parts": [' + '{"kind": "block"},' * 200
    WPL.write(spec, None, "night", "", None, log=lambda m: None, ask_=ask)
    assert "cut off before its end" in said[1]


def _meadow(parts, night=True):
    return {"schema": "world/1", "stage_m": [20, 20, 8], "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
            "parts": parts, "spots": {}, "night": night}


FULL = [{"kind": "trees", "name": "copse", "area": [[20, -20], [60, 20]], "count": 9, "height_m": [4, 7]},
        {"kind": "wall", "name": "field wall", "from": [-30, 14], "to": [30, 14], "height_m": 1.0},
        {"kind": "rocks", "name": "boulders", "area": [[-10, 15], [10, 40]], "count": 5, "size_m": [0.6, 1.5]},
        {"kind": "fence", "name": "paddock fence", "from": [-16, -20], "to": [-16, 20], "height_m": 1.1},
        {"kind": "flock", "name": "herd", "area": [[-50, -15], [-20, 15]], "count": 7, "height_m": 0.7},
        {"kind": "tent", "name": "tent", "at": [0, -16, 0], "size_m": [2.4, 3, 1.9]},
        {"kind": "stack", "name": "rick", "at": [6, -18, 0], "diameter_m": 2.5, "height_m": 2.0},
        {"kind": "fire", "name": "campfire", "at": [4, 4, 0]},
        {"kind": "lantern", "name": "lantern a", "at": [-5, 5, 1.8]}, {"kind": "lantern", "name": "lantern b", "at": [5, -5, 1.8]},
        {"kind": "tree", "name": "old tree", "at": [-7, 8, 0], "height_m": 7, "form": "bare"},
        {"kind": "rock", "name": "boulder", "at": [8, 8, 0], "size_m": 1.2},
        {"kind": "stars", "name": "stars", "at": [0, 0, 0], "count": 120},
        {"kind": "hill", "name": "far ridge", "at": [0, 400, 0], "size_m": [600, 200, 50], "material": "grass"}]


def test_a_bare_world_is_asked_again_and_a_full_one_is_not():
    import world_plan as WPL
    spec = {"place": "Meadow (outside)", "kind": "outdoors", "room": "a meadow by a jetty", "pieces": []}
    assert WPL.faults(_meadow(FULL), spec) == [] and WPL.thin(_meadow(FULL)) == []
    bare = _meadow([{"kind": "building", "name": "hut", "at": [6, 4, 0], "size_m": [4, 3, 2.5]},
                    {"kind": "hill", "name": "far ridge", "at": [0, 400, 0], "size_m": [600, 200, 50]}])
    assert WPL.faults(bare, spec) == []
    t = WPL.thin(bare)
    assert len(t) == 3 and "bare to the" in t[0] and "west" in t[0] and "by the people" in t[1] and "night" in t[2], t
    assert len(WPL.thin(dict(bare, night=False))) == 2
    # asked again with what it lacks; a later answer that breaks a rule does not lose the world already written
    said, answers = [], [json.dumps(bare), "{}", "{}"]

    def ask(url, text, cache):
        said.append(text)
        return answers[len(said) - 1]
    plan, fl, n = WPL.write(spec, None, "night", "", None, log=lambda m: None, ask_=ask)
    assert "bare to the" in said[1] and plan == dict(bare, posts=True) and fl == [] and n == WPL.MAX_ASKS
    answers[1] = json.dumps(_meadow(FULL))
    said.clear()
    plan, fl, n = WPL.write(spec, None, "night", "", None, log=lambda m: None, ask_=ask)
    assert n == 2 and fl == [] and len(plan["parts"]) == len(FULL)


def test_the_country_kinds_are_built_at_their_size_and_keep_off_the_stage():
    import world_parts as WP
    w = WP.build(_meadow(FULL))
    by = {}
    for e in w["structure"]:
        by.setdefault(e.get("name"), []).append(e)
    # many at once: every tree of the copse inside its area and off the stage, the same at every build
    trunks = [e for e in by["copse"] if e["kind"] == "pole"]
    assert len(trunks) == 9 and all(20 <= e["from"][0] <= 60 and -20 <= e["from"][1] <= 20 for e in trunks)
    assert all(4 * 0.5 <= e["to"][2] <= 7 for e in trunks)
    assert WP.build(_meadow(FULL))["structure"] == w["structure"]
    strewn = _meadow([{"kind": "rocks", "name": "strewn", "area": [[-9, -9], [9, 9]], "count": 30}])
    strewn["spots"] = {"p1": {"at": [6, 6], "facing": [0, -1]}}
    on = [e["center"] for e in WP.build(strewn)["structure"] if e["kind"] == "ball"]
    assert len(on) == 30 and all(math.hypot(c[0], c[1]) >= WP.SCATTER_MID_M for c in on)       # the people's middle
    assert all(math.hypot(c[0] - 6, c[1] - 6) >= WP.SCATTER_SPOT_M for c in on)                  # and the spot
    assert by["field wall"][0]["size_m"][:1] == [60] and by["field wall"][0]["size_m"][2] == 1.0
    # the fire and the stars give light of their own; the fire lights the place
    assert w["materials"]["glow_fire"]["preset"] == "emissive" and w["materials"]["glow_star"]["preset"] == "emissive"
    assert any(l["position"][:2] == [4, 4] for l in w["lights"])
    stars = by["stars"]
    assert len(stars) == 120 and all(e["center"][2] > 0 and abs(math.dist(e["center"], [0, 0, 0]) - WP.STAR_R_M) < 1 for e in stars)
    # the far ridge: rounded rises side by side, none of them a box
    assert len(by["far ridge"]) == WP.HILL_DOMES and all(e["kind"] == "ball" and e.get("size_m") for e in by["far ridge"])
    # the herd: each beast its real height, people cannot walk through them
    assert max(e["center"][2] + e["diameter_m"] / 2 for e in by["herd"] + by["herd_head"]) <= 0.7 * 1.15
    assert len(w["solids"]) >= 9 + 7 + 3


def test_a_hung_thing_nothing_holds_gets_a_post():
    import world_parts as WP
    plan = _meadow([{"kind": "building", "name": "hut", "at": [6, 6, 0], "size_m": [4, 3, 2.5]},
                    {"kind": "garland", "name": "swag", "from": [4.2, 4.3, 2.2], "to": [-6, 4.3, 2.2]},
                    {"kind": "lantern", "name": "hung", "at": [-6, -6, 1.8]},
                    {"kind": "lantern", "name": "stood", "at": [3, -6, 0.3]}])
    assert not [e for e in WP.build(plan)["structure"] if e.get("name") == "post"]      # (only where the plan asks)
    w = WP.build(dict(plan, posts=True))
    posts = [e["from"][:2] for e in w["structure"] if e.get("name") == "post"]
    # the swag's far end and the hung lantern; the end at the hut's wall hangs from the hut, the low lantern stands
    assert sorted(posts) == [[-6, -6], [-6, 4.3]], posts


def test_a_heap_is_one_mass_and_a_star_no_sheet():
    import world_parts as WP
    w = WP.build(_meadow([{"kind": "stack", "name": "rick", "at": [6, -8, 0], "diameter_m": 2.5, "height_m": 2.0},
                          {"kind": "star", "name": "hung star", "at": [3, 3, 2.5], "diameter_m": 0.5},
                          {"kind": "hill", "name": "knoll", "at": [0, 300, 0], "size_m": [120, 100, 30]}]))
    rick = [e for e in w["structure"] if e["name"] == "rick"]
    # (one mass from the ground: a rounded body drawn up to a blunt point at the heap's own height)
    body, top = [e for e in rick if e["kind"] == "ball"], [e for e in rick if e["kind"] == "cone"]
    assert len(rick) == 2 and body[0]["center"][2] - body[0]["size_m"][2] / 2 < 0
    assert abs(top[0]["base"][2] + top[0]["height_m"] - 2.0) < 1e-6 and top[0]["base"][2] < body[0]["center"][2] + body[0]["size_m"][2] / 2
    assert not [e for e in w["structure"] if e["kind"] == "box"]                 # (no flat sheet behind the star)
    assert len([e for e in w["structure"] if e["name"] == "hung star_ray"]) == 5
    # a rise meets the ground at its stated width, at a slope
    k = next(e for e in w["structure"] if e["name"] == "knoll")
    a, c = k["size_m"][0] / 2, k["size_m"][2] / 2
    assert abs(a * math.sqrt(1 - (k["center"][2] / c) ** 2) - 60) < 0.5


def test_a_world_is_written_from_what_its_drawn_sheet_shows():
    """The place's sheet is read line by line and the world's writer is told to build every line of it."""
    import concept as CO
    import world_plan as WPL
    asked = []

    def judge(items):
        asked.extend(items)
        return {"shows": {"shows": "1. a stool; 3; near, left; 0.5 m; pale wood\n- a pump; 1; middle distance, right; "
                                   "1.5 m; green iron\n\n* a cot; 1; far, centre; 2 m; grey canvas"},
                "surf": {"light": "A lamp on the pump, warm yellow.", "far": "Low woods", "floor": "trodden grass"},
                "around": {"around": "land"}}
    got = CO.read_sheet(Path("sheet.png"), judge)
    assert got["shows"] == ["a stool; 3; near, left; 0.5 m; pale wood", "a pump; 1; middle distance, right; 1.5 m; green iron",
                            "a cot; 1; far, centre; 2 m; grey canvas"]
    assert got["light"] == "A lamp on the pump, warm yellow" and got["ground"] == "trodden grass" and got["around"] == "land"
    assert all(i["image"] == "sheet.png" for i in asked)
    spec = {"place": "Meadow (outside)", "kind": "outdoors", "room": "a meadow by a jetty", "pieces": []}
    t = WPL.prompt(spec, got, "night")
    assert "that drawing built whole" in t and "- a pump; 1; middle distance, right; 1.5 m; green iron" in t
    assert "its left is west (-x)" in t and "Build EVERY thing of it" in t and "its ground: trodden grass" in t
    assert "DRAWN" not in WPL.prompt(spec, None, "night")
    # a place's older picture reading keeps its own words
    assert "A picture of the place shows" in WPL.prompt(spec, {"around": "land", "far": "low woods"}, "night")


def test_the_sheet_is_drawn_from_the_set_described_thing_by_thing():
    import world_plan as WPL
    import world_sheet as WS
    spec = {"place": "Meadow (outside)", "kind": "outdoors", "room": "a meadow by a jetty",
            "pieces": [{"id": "p1", "kind": "landmark", "look": "an iron pump; painted green"}]}
    t = WS.prompt(spec, "night", "quiet and wintry", "a made-up age")
    assert "a meadow by a jetty" in t and "an iron pump" in t and "The hour: night." in t
    assert "The feeling the film's maker asks for: quiet and wintry." in t and "The period: a made-up age." in t
    assert "Never write a\nword for a feeling" in t and "No people" in t
    assert "feeling" not in WS.prompt(spec)
    # an answer that is no paragraph is none
    assert WS.clean("**A stool** " + "stands by the pump " * 12) .startswith("A stool stands")
    assert WS.clean("a stool, a pump") == "" and WS.clean("word " * 900) == ""
    # the description goes to the world's writer beside what was read off the drawing
    got = {"shows": ["a stool; 1; near, left; 0.5 m; pale wood"], "said": "A stool of pale wood stands near the pump."}
    assert "names its things more exactly: A stool of pale wood stands near the pump." in WPL.prompt(spec, got, "night")
    src = (A / "story_keys.py").read_text()
    assert "SHEET_SAID).format(" in src and '"world_sheet.py"' in src


def test_an_unknown_surface_or_one_wrong_part_does_not_lose_the_world(monkeypatch):
    good = json.loads(json.dumps(PLAN))
    good["spots"] = {"p1": {"at": [6.5, 2.0]}}
    good["parts"] += [{"kind": "block", "name": "trough", "at": [-5, 2, 0], "size_m": [1, 1, 1], "material": "glazed clay"},
                      {"kind": "block", "name": "slab", "at": [-5, -2, 0], "size_m": [1, 1, 1], "material": "Dry Grass"},
                      {"kind": "block", "name": "cot", "at": [5, -2, 0], "size_m": [1, 1, 1], "material": "zzz"}]
    did = WQ.mend(good)
    by = {p["name"]: p for p in good["parts"]}
    assert by["trough"]["material"] == "tile" and by["slab"]["material"] == "dry_grass" and "material" not in by["cot"]
    assert len(did) == 3 and WQ.faults(good, SPEC) == []
    bad = json.loads(json.dumps(good))
    bad["parts"].append({"kind": "mast", "name": "stub", "at": [3, -3, 0], "height_m": 0.2})
    fl = WQ.faults(bad, SPEC)
    assert fl and all(x.startswith("stub: ") for x in fl)
    less = WQ.without_faulty(bad, fl, SPEC)
    assert less and "stub" not in [p["name"] for p in less["parts"]] and len(less["parts"]) == len(bad["parts"]) - 1
    assert WQ.without_faulty(bad, fl + ["the stage is too wide"], SPEC) is None      # (a fault of the whole plan stays one)
    bad["parts"].append({"kind": "block", "name": "stool", "at": [0.5, 0.5, 0], "size_m": [1, 1, 1]})
    monkeypatch.setattr(WQ, "thin", lambda plan: [])
    plan, left, n = WQ.write(SPEC, None, "", "", None, ask_=lambda *a: json.dumps(bad))
    # (written in the people's middle, a thing that stands alone is moved out of it, not lost)
    stool = next(p for p in plan["parts"] if p["name"] == "stool")
    assert max(abs(stool["at"][0]), abs(stool["at"][1])) > 1.5
    assert left == [] and n == WQ.MAX_ASKS and "stub" not in [p["name"] for p in plan["parts"]]


def test_a_place_whose_land_is_drawn_is_not_filled_and_writes_no_hills():
    import world_plan as WQ
    land = [{"row": r, "col": c, "cover": "short grass", "thick": "thin", "lies": "level"}
            for r in ("near", "middle", "far") for c in ("left", "centre", "right")]
    spec = {"place": "Meadow (outside)", "pieces": []}
    drawn = {"shows": ["a pump; 1; left; 1.2; iron"], "land": land}
    assert "FILL THE WORLD" in WQ.prompt(spec, {"shows": drawn["shows"]}, "day")
    p = WQ.prompt(spec, drawn, "day")
    assert "FILL THE WORLD" not in p and "Add no sort of thing it does not show" in p and 'write no "hill"' in p
    answer = {"schema": "world/1", "stage_m": [10, 8, 5], "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
              "parts": [{"kind": "block", "name": "pump", "at": [-3, 2, 0], "size_m": [0.5, 0.5, 1.2], "material": "iron"},
                        {"kind": "hill", "name": "near hill", "at": [0, 30, 0], "size_m": [40, 30, 10]}], "spots": {}}
    asked = []

    def ask(url, text, cache):
        asked.append(text)
        return json.dumps(answer)
    plan, fl, n = WQ.write(spec, drawn, "day", "", None, log=lambda m: None, ask_=ask)
    # one ask: the hill too near is no fault (the land's rises stand for it), and a bare side is not asked about
    assert n == 1 and fl == [] and [q["kind"] for q in plan["parts"]] == ["block"]


def test_a_spot_in_a_solid_loses_that_solid_and_a_part_is_found_by_its_own_solid():
    import world_plan as WQ
    bad = json.loads(json.dumps(PLAN))
    # (three things of one name: only the one that stands in the way goes)
    bad["parts"] += [{"kind": "block", "name": "trough", "at": [3, -3, 0], "size_m": [1, 1, 1], "material": "stone"},
                     {"kind": "block", "name": "trough", "at": [5, -3, 0], "size_m": [1, 1, 1], "material": "stone"},
                     {"kind": "cart", "name": "dray", "at": [0.8, -0.5, 0], "size_m": [2.4, 1.3, 1.2], "yaw_deg": 20}]
    bad["spots"] = {"p1": {"at": [3, -3]}}
    spec = dict(SPEC, pieces=[{"id": "p1", "kind": "pump"}])
    fl = WQ.faults(bad, spec)
    assert any(x.startswith('spot "p1"') for x in fl) and any(x.startswith("a solid at") for x in fl)
    less = WQ.without_faulty(bad, fl, spec)
    assert [p["at"][0] for p in less["parts"] if p["name"] == "trough"] == [5]
    assert "dray" not in [p["name"] for p in less["parts"]] and WQ.faults(less, spec) == []


def test_one_small_thing_written_many_times_is_kept_a_few_times():
    import world_plan as WQ
    plan = json.loads(json.dumps(PLAN))
    n0 = len(plan["parts"])
    plan["parts"] += [{"kind": "sheaf", "name": "sheaf", "at": [x, y, 0], "height_m": 1.0} for x in range(3, 7) for y in range(-6, -2)]
    plan["parts"] += [{"kind": "rock", "name": "stone", "at": [-6, y, 0], "size_m": 0.5} for y in (3, 5)]
    did = WQ.mend(plan)
    assert len(plan["parts"]) == n0 + WQ.SAME_MOST + 2 and any("16 of them" in d for d in did)
    kept = [p["at"][:2] for p in plan["parts"] if p["kind"] == "sheaf"]
    assert len({x for x, _ in kept}) > 2                    # (spread through them, not the first row)


def test_a_plan_that_ran_on_and_was_cut_off_is_asked_again_another_way_and_its_whole_parts_kept():
    import world_plan as WQ
    good = json.loads(json.dumps(PLAN))
    good["spots"] = {"p1": {"at": [6.5, 2.0]}}
    head = json.dumps({k: v for k, v in good.items() if k not in ("parts", "spots")})[:-1]
    run_on = head + ', "parts": [' + ", ".join(json.dumps(p) for p in good["parts"]) + ", " + ", ".join(
        json.dumps({"kind": "stack", "name": f"heap {i}", "at": [6 + i % 3, -6, 0], "diameter_m": 1.0, "height_m": 0.8})
        for i in range(60)) + ', {"kind": "stack", "name": "heap 6' + "x" * 2000
    cut = WQ.parse_cut(run_on)
    assert cut["_cut"] and len(cut["parts"]) == len(good["parts"]) + 60 and cut["stage_m"] == good["stage_m"]
    WQ.mend(cut)
    assert sum(p["kind"] == "stack" and p["name"].startswith("heap") for p in cut["parts"]) == WQ.SAME_MOST
    asked = []

    def ask(url, text, cache):
        asked.append(text)
        return run_on if len(asked) == 1 else json.dumps(good)
    monkey = WQ.thin
    WQ.thin = lambda plan, drawn=False: []
    try:
        plan, fl, n = WQ.write(SPEC, None, "", "", None, log=lambda m: None, ask_=ask)
    finally:
        WQ.thin = monkey
    assert n == 2 and fl == [] and "ran on in one long list" in asked[1] and not plan.get("_cut")
    # ... and when no whole answer ever comes, what was written whole is built
    WQ.thin = lambda plan, drawn=False: []
    try:
        plan, fl, n = WQ.write(SPEC, None, "", "", None, log=lambda m: None, ask_=lambda *a: run_on)
    finally:
        WQ.thin = monkey
    assert fl == [] and plan["_cut"] and len(plan["parts"]) == len(good["parts"]) + WQ.SAME_MOST
