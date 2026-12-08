"""11-30: a place indoors is built as a solid world too: its shell one "room" seen through its open side, what
stands in it from the kit, the beasts each one. What a baby is laid in is a piece a baby lies in. Made-up places."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "places", "scenes", ""):
    sys.path.insert(0, str(A / sub))
import layout as LY  # noqa: E402
import place_build as PB  # noqa: E402
import world_parts as WP  # noqa: E402
import world_plan as WQ  # noqa: E402
import world_sheet as WS  # noqa: E402

SPEC = {"place": "Byre (inside)", "kind": "cottage_room", "size": "medium", "room": "A byre of rough stone.",
        "pieces": [{"id": "p1", "kind": "cradle", "look": "a cot of withies", "phrases": ["in the cot"], "against": "free"}],
        "named_places": {"in the cot": "p1"}, "_lying_phrases": ["in the cot"], "relations": []}
PLAN = {"schema": "world/1", "stage_m": [8, 6, 2.8], "ground": [{"name": "earth", "material": "earth", "z_m": 0}],
        "parts": [{"kind": "room", "name": "byre", "at": [0, 0, 0], "size_m": [8, 6, 2.8], "wall": "stone",
                   "doors": [{"side": "north", "at_m": 1.0, "width_m": 1.2, "height_m": 2.0}],
                   "windows": [{"side": "east", "at_m": 0, "width_m": 0.6, "z_m": 1.3, "height_m": 0.6}]},
                  {"kind": "beast", "name": "ox", "at": [-2.5, 2, 0], "height_m": 1.4, "lying": True},
                  {"kind": "beast", "name": "ass", "at": [2.5, 2, 0], "height_m": 1.1, "yaw_deg": 180},
                  {"kind": "lantern", "name": "lamp", "at": [-3.5, 0, 1.8]}, {"kind": "lantern", "name": "lamp 2", "at": [3.5, 0, 1.8]},
                  {"kind": "lantern", "name": "lamp 3", "at": [0, 2.7, 1.8]}],
        "spots": {"p1": {"at": [1.5, 0.5]}}, "night": True}


def test_a_room_is_its_walls_its_doorway_its_timbers_and_a_roof_that_shades_nobody():
    w = WP.build(PLAN)
    by = {}
    for e in w["structure"]:
        by.setdefault(e["name"], []).append(e)
    # (12-08: the side it is seen through is a wall too, with a door: tests/test_fourth_wall_1208.py)
    assert {"byre_wall_south", "byre_wall_north", "byre_wall_east", "byre_wall_west", "byre_floor"} <= set(by)
    north = by["byre_wall_north"]                           # a doorway: wall to each side and over it
    assert len(north) == 3 and any(abs(e["base"][2] - 2.0) < 1e-6 for e in north)
    assert not any(abs(e["base"][0] - 1.0) < 0.6 and e["base"][2] == 0 for e in north)
    assert len(by["byre_wall_east"]) == 4                   # a window: under it and over it too
    assert len(by["byre_beam"]) >= 3 and by["byre_roof"][0]["shadow"] is False
    ex = LY.expand({"size_m": [8, 6, 2.8], "structure": w["structure"], "lights": [], "fixtures": [], "props": []}, {})
    assert sum(1 for p in ex["prims"] if p.get("ns")) >= 1
    # the beasts: one lying low, one standing on four legs; each stops a person
    assert "ox_leg" not in by and len(by["ass_leg"]) == 4
    tops = sorted(round(s[5], 2) for s in w["solids"] if s[5] < 2)
    assert tops[0] < 0.7 and 1.1 in tops


def test_a_place_indoors_is_asked_for_as_a_room_and_kept_to_one():
    p = WQ.prompt(SPEC, {"shows": ["a rack; 1; back wall; 2; wood"], "land": []}, "night")
    assert "This place is INDOORS" in p and "FILL THE WORLD" not in p and "add no sort of thing it lacks" in p
    assert "This place is INDOORS" not in WQ.prompt(dict(SPEC, kind="outdoors"), None, "night")
    assert WQ.faults(json.loads(json.dumps(PLAN)), SPEC) == [] and WQ.thin(PLAN, True) == []
    none = dict(PLAN, parts=[q for q in PLAN["parts"] if q["kind"] != "room"])
    assert any("exactly one" in x for x in WQ.faults(none, SPEC))
    assert any("in the open" in x for x in WQ.faults(json.loads(json.dumps(PLAN)), dict(SPEC, kind="outdoors")))


def test_its_stage_is_said_indoors_and_its_cameras_stay_by_it():
    sp = PB.with_world(dict(SPEC, period="not stated", size="small", openings=[]), dict(PLAN, inside=True))
    sp["_time"] = "night"
    out = {"structure": [], "materials": {}, "exposure_ev100": 5.0, "lights": [], "words": ""}
    PB.solid_world_stage(out, sp)
    assert out["words"].startswith("Indoors at night") and out["world"]["inside"] and out["world"]["camera_r_m"] == 7.0
    # lit as a room is: no sun, almost no sky, its own lamps and a soft warm fill under the roof
    kinds = [l["type"] for l in out["lights"]]
    assert "sun" not in kinds and out["lights"][0] == {"type": "sky", "intensity": PB.INSIDE_SKY}
    assert sum(l["type"] == "point" and l.get("kelvin") == PB.INSIDE_FILL_K for l in out["lights"]) >= 4 and out["post"]["vignette"] > 0
    assert any(l["type"] == "fog" and l.get("volumetric") for l in out["lights"])       # (haze: lamp light is seen in the air)


def test_the_art_director_dresses_a_room_by_its_walls_and_names_its_beasts():
    p = WS.prompt(SPEC, "night", "", "long ago")
    assert "INDOORS" in p and "back wall" in p and "beasts kept there" in p and "sky" not in p.split("INDOORS")[1]
    assert "several buildings" in WS.prompt(dict(SPEC, kind="outdoors"), "night")


def test_what_a_baby_is_laid_in_is_no_reason_for_a_bed():
    assert PB.with_beds(SPEC) is SPEC
    other = json.loads(json.dumps(SPEC))
    other["pieces"][0]["kind"] = "work_piece"
    assert any(q["kind"] == "bed" for q in PB.with_beds(other)["pieces"])


def test_the_rooms_shell_written_again_is_left_out_and_a_named_doorway_is_the_floor():
    plan = json.loads(json.dumps(PLAN))
    plan["parts"] += [{"kind": "block", "name": "back wall", "at": [0, 3, 1.4], "size_m": [8, 0.4, 2.8]},
                      {"kind": "block", "name": "ceiling", "at": [0, 0, 2.6], "size_m": [8, 6, 0.3]},
                      {"kind": "block", "name": "rack", "at": [-2, 2.6, 0], "size_m": [2, 0.5, 1.5]}]
    assert WQ.mend_inside(plan) == ["back wall", "ceiling"] and "rack" in [p["name"] for p in plan["parts"]]
    spec = dict(SPEC, period="not stated", size="small", openings=[{"id": "o1", "kind": "door", "wall": "north"}],
                named_places={"in the cot": "p1", "by the door": "o1", "in the middle": "floor"})
    sp = PB.with_world(spec, dict(PLAN, inside=True))
    assert sp["named_places"] == {"in the cot": "p1", "by the door": "floor", "in the middle": "floor"}


def test_a_block_written_by_its_middle_stands_on_the_ground_and_the_shell_shades_nothing():
    plan = json.loads(json.dumps(PLAN))
    plan["parts"] += [{"kind": "block", "name": "rack", "at": [-2, 2.6, 0.75], "size_m": [2, 0.5, 1.5], "material": "timber"},
                      {"kind": "block", "name": "shelf", "at": [2, 2.6, 1.6], "size_m": [2, 0.4, 0.1], "material": "timber"}]
    WQ.mend(plan)
    by = {p["name"]: p for p in plan["parts"]}
    assert by["rack"]["at"][2] == 0 and by["shelf"]["at"][2] == 1.6
    w = WP.build(plan)
    assert all(e.get("shadow") is False for e in w["structure"] if e["name"].startswith("byre_") and e["name"] != "byre_floor")


def test_the_books_time_and_country_is_told_to_every_step_that_writes_a_place():
    import place_spec as PS
    p = PS.prompt("Byre (inside)", ["by the pump"], ["she works the pump"], "A byre.", "a made-up age and land")
    assert p.startswith("The story's time and country: a made-up age and land.") and "what that time and country had in its place" in p
    assert "The story's time and country:" not in PS.prompt("Byre (inside)", ["by the pump"], ["she works the pump"], "A byre.")
    assert "build what it had in its place" in WQ.prompt(SPEC, None, "night", "", "a made-up age and land")
    assert "never\nthat thing" in WS.prompt(SPEC, "night", "", "a made-up age").replace("never that thing", "never\nthat thing")
    src = (A / "story_keys.py").read_text()
    assert src.count("self.period_args()") >= 2


def test_a_places_period_is_plain_words_and_the_kit_is_worked_out_not_asked():
    import place_spec as PS
    p = PS.prompt("Byre (inside)", ["by the pump"], ["she works the pump"], "A byre.")
    assert "PERIODS" not in p and "time and country in a few plain words" in p
    for words, kit in (("a far land, c. 4 BC", "rural_traditional"), ("the 3rd century BC", "rural_traditional"),
                       ("northern lands around 1000 AD", "medieval"), ("London, 1888", "victorian"),
                       ("the 18th century", "georgian"), ("a starship in the far future", "far_future"),
                       ("1962", "modern"), ("medieval", "medieval"), ("far future", "far_future"),
                       ("a time of legend", "not stated"), ("", "not stated")):
        assert PS.kit_period(words) == kit, (words, PS.kit_period(words))
    spec = PS.of_its_time({"period": "an age of bronze", "place": "Byre"}, "")
    assert spec["period_words"] == "an age of bronze" and spec["period"] == "not stated"
    spec = PS.of_its_time({"period": "medieval"}, "a far land, c. 4 BC")        # (the book's own goes before the writer's)
    assert spec == {"period": "rural_traditional", "period_words": "a far land, c. 4 BC"}
    assert PS.period_words({"period": "far_future"}) == "far future" and PS.period_words({"period": "not stated"}) == ""
    assert PS.period_words(spec) == "a far land, c. 4 BC"


def test_each_thing_is_asked_whether_it_could_have_stood_there_then(tmp_path, monkeypatch):
    import place_spec as PS
    spec = {"pieces": [{"id": "p1", "kind": "work_piece", "look": "Pump, of cast iron, painted green", "phrases": ["by the pump"]},
                       {"id": "p2", "kind": "bench", "look": "Bench, a plank on two stones", "phrases": []}]}
    asked = []

    def ask(url, text, cache):
        asked.append(text)
        return json.dumps({"p1": {"then": False, "instead": "Well, a ring of rough stones with a rope and a skin bucket"},
                           "p2": {"then": True, "instead": ""}})
    monkeypatch.setattr(PS, "ask", ask)
    assert PS.things_of_then(spec, "an age of stone", "", tmp_path, log=lambda m: None) == 1
    assert "an age of stone" in asked[0] and "- p1: Pump, of cast iron" in asked[0]
    assert spec["pieces"][0]["look"].startswith("Well, a ring") and spec["pieces"][0]["_was"].startswith("Pump")
    assert spec["pieces"][0]["phrases"] == ["by the pump"] and spec["pieces"][1]["look"].startswith("Bench")
    assert PS.things_of_then(spec, "", "", tmp_path) == 0
    monkeypatch.setattr(WS, "ask", lambda url, text, cache: "A well of rough stones stands by the back wall, " + "and a bench of planks " * 12)
    assert WS.of_then("A pump of iron stands there.", "an age of stone", "", None).startswith("A well of rough stones")
    told = []
    monkeypatch.setattr(WS, "ask", lambda url, text, cache: told.append(text) or "no")
    WS.of_then("A pump of iron stands there.", "an age of stone", "", None, spec)
    assert "- Pump: instead, Well, a ring of rough stones" in told[0]
    import story_keys as SK
    new = json.loads(json.dumps(spec))
    old = {"pieces": [{"id": "p1", "kind": "work_piece", "look": "Pump, of cast iron, painted green", "phrases": ["by the pump"]}]}
    SK.keep_looks(old, new)
    assert new["pieces"][0]["look"].startswith("Well")           # (not changed back to the look it first had)
    monkeypatch.setattr(WS, "ask", lambda url, text, cache: "no")
    assert WS.of_then("A pump of iron stands there.", "an age of stone", "", None) == "A pump of iron stands there."


def test_under_a_roof_a_lantern_hangs_from_the_timbers_and_no_sky_stands_in_a_room():
    plan = json.loads(json.dumps(PLAN))
    plan["posts"] = True
    plan["parts"] += [{"kind": "lantern", "name": "mid lamp", "at": [0, 0, 2.2]}, {"kind": "stars", "name": "sky", "at": [0, 0, 0]},
                      {"kind": "block", "name": "peg", "at": [2, 2, 0], "size_m": [0.1, 0.1, 0.1]}]
    assert any("left out" in d for d in WQ.mend(plan)) and "sky" in WQ.mend_inside(plan)
    w = WP.build(plan)
    assert not any(e["name"] == "post" for e in w["structure"]) and any(e["name"] == "cord" for e in w["structure"])
    assert WQ.faults(plan, SPEC) == []                      # (no post in the people's middle)


def test_a_spot_by_the_rooms_wall_is_moved_and_the_room_stays_and_a_low_lamp_is_a_lantern():
    plan = json.loads(json.dumps(PLAN))
    plan["parts"].append({"kind": "lamp", "name": "dish lamp", "at": [3, 2, 0.9], "height_m": 0.1})
    assert any("set down as a lantern" in d for d in WQ.mend(plan))
    plan["spots"] = {"p1": {"at": [-3.9, 1.5]}}             # (in the west wall's own thickness)
    fl = WQ.faults(plan, SPEC)
    assert fl and all(x.startswith('spot "p1"') for x in fl)
    less = WQ.without_faulty(plan, fl, SPEC)
    assert less and any(p["kind"] == "room" for p in less["parts"]) and WQ.faults(less, SPEC) == []
    assert less["spots"]["p1"]["at"] != [-3.9, 1.5]


def test_a_room_is_finished_rough_in_its_sheets_own_colours_and_the_keys_are_told_to_paint_it_so():
    import world_land as WL
    plan = WL.finish_room(json.loads(json.dumps(PLAN)), {}, {"wall": "#806040", "floor": "#403020", "roof": "#201810"})
    room = next(p for p in plan["parts"] if p["kind"] == "room")
    assert (room["wall"], room["floor"], room["roof_material"]) == ("room_wall", "room_floor", "room_roof")
    assert plan["materials"]["room_wall"]["like"] == "rough_wall" and plan["materials"]["room_wall"]["panel_m"] == [0, 0, 0]
    assert plan["materials"]["room_wall"]["color"] == "#806040"
    assert plan["materials"]["room_floor"]["color"] == "#5a432d"        # (lit: a drawing's night shadow would stand black)
    w = WP.build(plan)
    assert w["materials"]["room_wall"]["panel_m"] == [0, 0, 0] and w["materials"]["room_wall"]["preset"] == "worn_concrete"
    assert all(e["material"] == "room_wall" for e in w["structure"] if "_wall_" in e["name"])
    assert WP.MATERIALS["rough_wall"]["panel_m"] == [0, 0, 0]            # (no joints: a room is not laid of clean blocks)
    sp = PB.with_world(dict(SPEC, period="not stated", size="small", openings=[]),
                       dict(plan, inside=True, finish="The walls are of rough stone and the floor is strewn."))
    sp["_time"] = "night"
    out = {"structure": [], "materials": {}, "exposure_ev100": 5.0, "lights": [], "words": ""}
    PB.solid_world_stage(out, sp)
    assert "finished as the place's own drawing shows it" in out["surfaces_words"] and "strewn" in out["surfaces_words"]
    assert "keeps one material" not in out["surfaces_words"]
    import story_keys as SK
    assert SK.SHEET_BG_INSIDE > SK.SHEET_BG > SK.ROOM_BG


def test_a_room_wears_swatches_cut_from_its_sheet(tmp_path):
    import presets as PR
    import world_land as WL
    from PIL import Image, ImageDraw
    pic = tmp_path / "sheet.png"
    im = Image.new("RGB", (600, 400), (150, 110, 70))
    d = ImageDraw.Draw(im)
    d.rectangle((250, 60, 300, 160), fill=(20, 20, 20))               # (a thing against the back wall)
    d.rectangle((0, 330, 600, 400), fill=(180, 150, 90))
    im.save(pic)
    sw = WL.room_swatches(pic, 3.0, tmp_path / "sw")
    assert set(sw) == {"wall", "floor", "roof"} and all(Path(v["texture"]).exists() and v["tile_m"] >= 0.6 for v in sw.values())
    wall = Image.open(sw["wall"]["texture"])
    assert wall.size == (WL.SWATCH_PX, WL.SWATCH_PX)
    assert min(wall.resize((8, 8)).getdata(), key=sum)[0] > 100      # (the patch with nothing standing against it)
    edge = [sum(abs(p - q) for p, q in zip(wall.getpixel((0, y)), wall.getpixel((WL.SWATCH_PX - 1, y)))) for y in range(0, WL.SWATCH_PX, 8)]
    assert sum(edge) / len(edge) < 12                                 # (it repeats without a seam: its edges meet)
    plan = WL.finish_room(json.loads(json.dumps(PLAN)), {"sheet": str(pic)}, {"wall": "#806040"})
    m = plan["materials"]["room_wall"]
    assert m["preset"] == "picture" and m["texture"].endswith("wall.png") and m["like"] == "rough_wall"
    w = WP.build(plan)
    r = PR.resolve(w["materials"]["room_wall"])
    assert r == {"master": "picture", "texture": m["texture"], "tile_m": m["tile_m"], "cpd": []}
    assert PR.resolve(w["materials"]["timber"])["master"] == "surface"


def test_a_row_of_stalls_is_built_whole_and_a_room_is_held_to_its_storys_size():
    plan = json.loads(json.dumps(PLAN))
    plan["parts"].append({"kind": "stalls", "name": "stalls", "from": [-4, 3, 0], "to": [2, 3, 0], "front": [0, 0], "count": 3, "depth_m": 1.3})
    assert WQ.faults(plan, SPEC) == []
    w = WP.build(plan)
    by = {}
    for e in w["structure"]:
        by.setdefault(e["name"], []).append(e)
    assert len(by["stalls_partition"]) == 4 and len(by["stalls_post"]) == 4 and len(by["stalls_door"]) == 3
    assert len(by["stalls_trough"]) == 3 and len(by["stalls_straw"]) == 3 and len(by["stalls_rail"]) == 1
    assert all(e["base"][1] < 3 for e in by["stalls_door"])            # (they open toward the stage, off the wall)
    assert all(abs(e["base"][1] - 1.7) < 0.01 for e in by["stalls_door"])
    p = WQ.prompt(dict(SPEC, size="small"), None, "night")
    assert "about 6 m wide (x) and 5 m deep (y)" in p and "the story's place is small" in p
    assert any("too large for a small place" in x for x in WQ.faults(plan, dict(SPEC, size="small")))


def test_a_cradle_is_planned_as_solids_with_a_babys_lying_top():
    import piece_parts as PP
    K = PP.kinds()
    assert PP.lie_min({"kind": "bed"}, K) == PP.LIE_MIN_M
    w, l = PP.lie_min({"kind": "cradle"}, K)
    assert w < 0.5 and l < 0.8
    assert f"at least {w:g} by {l:g} m" in PP.prompt({"id": "p1", "kind": "cradle", "look": "a cot of withies", "phrases": []}, K)


def test_a_thing_a_step_too_near_the_middle_is_moved_out_and_a_spot_is_stood_on_the_stage():
    plan = json.loads(json.dumps(PLAN))
    plan["stage_m"] = [6, 5, 3]
    plan["parts"][0]["size_m"] = [6, 5, 3]
    plan["parts"] = [plan["parts"][0], {"kind": "stack", "name": "heap", "at": [0, 0.9, 0], "diameter_m": 1.0, "height_m": 0.8},
                     {"kind": "block", "name": "pail", "at": [0.4, -0.8, 0], "size_m": [0.3, 0.3, 0.4]}]
    plan["spots"] = {"p1": {"at": [3.4, 1.0]}}
    assert WQ.clear_r(plan) == 1.0 and WQ.clear_r({"stage_m": [14, 12, 6]}) == WQ.CLEAR_R_M
    spec = dict(SPEC, size="small")
    assert len(WQ.faults(json.loads(json.dumps(plan)), spec)) == 3
    did = WQ.settle(plan)
    assert len(did) == 3 and plan["spots"]["p1"]["at"] == [2.7, 1.0]
    by = {p["name"]: p["at"] for p in plan["parts"] if p.get("at")}
    assert by["heap"][0] == 0 and by["heap"][1] > 1.4 and by["pail"][1] < -1.0       # (straight out from the middle)
    assert WQ.faults(plan, spec) == []


def test_the_things_of_a_world_are_real_props_made_a_few_at_a_time_their_solids_standing_meanwhile(monkeypatch):
    import pieces as P
    plan = json.loads(json.dumps(PLAN))
    plan["parts"] += [{"kind": "block", "name": "rack", "at": [-3, 2, 0], "size_m": [1.5, 0.5, 1.8], "material": "timber"},
                      {"kind": "block", "name": "mat", "at": [1, -1, 0], "size_m": [1.5, 1.0, 0.05]},
                      {"kind": "stack", "name": "sacks", "at": [3, -1.5, 0], "height_m": 0.6},
                      {"kind": "block", "name": "shelf", "at": [3, 2.5, 1.2], "size_m": [1.0, 0.3, 0.6]}]
    spec = dict(SPEC, period="not stated", period_words="a made-up age", size="medium", openings=[])
    pieces, less = PB.world_props(spec, plan, records=[])
    names = {p["look"].split(";")[0] for p in pieces}
    # the animals, the rack and the heap are made; a thing up on the wall stays as it is; a mat on the floor is a
    # thing of a known kind (a rug, 12-04): a piece of that kind, its solid gone
    assert len(pieces) == 5 and {"rack, of timber", "a heap of sacks"} <= names and any("lying down" in n for n in names)
    assert any(p["kind"] == "rug" for p in pieces)
    assert all(p["_real"] and p["look"].endswith("a made-up age") for p in pieces)
    assert all(p["kind"] == "work_piece" for p in pieces if p["kind"] != "rug")
    assert len(less["parts"]) == len(plan["parts"]) - 1             # (none else is ready: those solids still stand)
    monkeypatch.setattr(PB, "PROPS_NEW", 2)
    assert len(PB.world_props(spec, plan, records=[])[0]) == 3      # (a few new ones a build, the nearest first; and the rug)
    K = P.kinds()
    rack = next(p for p in pieces if p["look"].startswith("rack"))
    have = [{"asset_id": P.generation_request(rack, K)["asset_id"]}]
    pieces2, less2 = PB.world_props(spec, plan, records=have)
    assert "rack" not in [q["name"] for q in less2["parts"]] and len(less2["parts"]) == len(plan["parts"]) - 2   # (and the rug's)
    assert rack["at_xy"] == [-3.0, 2.0] and any(p["look"] == rack["look"] for p in pieces2)
    assert "nothing over it" in json.dumps(P.generation_request({"id": "p1", "kind": "cradle", "look": "a cot of withies"}, K))


def test_a_prop_is_shaped_from_its_own_picture_in_the_places_sheet(tmp_path):
    import concept as CC
    import pieces as P
    from PIL import Image
    pic = tmp_path / "sheet.png"
    Image.new("RGB", (400, 300), (120, 90, 60)).save(pic)
    spec = {"pieces": [{"id": "p1", "kind": "cradle", "look": "a cot of withies"},
                       {"id": "w3", "kind": "work_piece", "look": "rack, of timber"},
                       {"id": "w4", "kind": "work_piece", "look": "pail, of timber"},
                       {"id": "w5", "kind": "work_piece", "look": "loft, of timber"}]}

    def ask(jobs):
        ans = {"p1": {"seen": "Yes.", "box": "[100, 400, 400, 800]"}, "w3": {"seen": "yes", "box": "[600, 200, 800, 700]"},
               "w4": {"seen": "No", "box": "[10, 10, 200, 200]"}, "w5": {"seen": "yes", "box": "[0, 0, 1000, 1000]"}}
        assert all("in this picture" in j["ask"]["seen"] for j in jobs)
        return {j["id"]: ans.get(j["id"], {"seen": "no"}) for j in jobs}      # (no windows in it)
    got = CC.sheet_props(pic, spec, ask, tmp_path / "cut")
    assert set(got) == {"p1", "w3"} and all(Path(v).exists() for v in got.values())      # (unseen, or the whole picture: none)
    plan = json.loads(json.dumps(PLAN))
    plan["parts"].append({"kind": "block", "name": "rack", "at": [-3, 2, 0], "size_m": [1.5, 0.5, 1.8], "material": "timber"})
    i = len(plan["parts"]) - 1
    sp = PB.with_world(dict(SPEC, period="not stated", size="medium", openings=[]), plan,
                       sources={"p1": got["p1"], f"w{i}": got["w3"]})
    by = {p["id"]: p for p in sp["pieces"]}
    assert by["p1"]["source"] == got["p1"] and by[f"w{i}"]["source"] == got["w3"]
    K = P.kinds()
    plain = dict(by[f"w{i}"])
    plain.pop("source")
    assert P.generation_request(by[f"w{i}"], K)["asset_id"] != P.generation_request(plain, K)["asset_id"]
