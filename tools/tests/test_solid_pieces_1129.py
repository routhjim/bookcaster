"""Pieces built from plain solids (places/piece_parts.py), the place builder's --solid-pieces, the ready-shape
request of such a piece, and a solid world's light at night. Made-up fixtures only."""
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in ("assets", "assets/places", "assets/sets", "assets/scenes", "assets/img3d"):
    sys.path.insert(0, str(HERE.parent / p))
import piece_parts as PP  # noqa: E402
import pieces as P  # noqa: E402
import place_build as PB  # noqa: E402

K = P.kinds()
STOOL = {"id": "p1", "kind": "stool", "look": "a plain wooden stool", "called": "stool"}
PUMP = {"id": "p2", "kind": "work_piece", "look": "an iron hand pump on a stone base", "longest_m": 1.2, "called": "pump"}
COT = {"id": "b1", "kind": "single_bed", "look": "a narrow cot"}


def legs(h, w=0.17):
    return [{"shape": "pole", "name": f"leg {i}", "from": [x, y, 0], "to": [x, y, h], "diameter_m": 0.04, "material": "timber"}
            for i, (x, y) in enumerate(((-w, -w), (w, -w), (w, w), (-w, w)))]


def stool(top_z=0.41):
    return {"schema": PP.SCHEMA, "parts": legs(top_z) + [
        {"shape": "box", "name": "seat", "at": [0, 0, top_z], "size_m": [0.4, 0.4, 0.04], "material": "timber"}]}


def test_a_good_plan_has_no_faults():
    assert PP.faults(stool(), STOOL, K) == []


def test_a_floating_part_is_a_fault():
    pl = stool()
    pl["parts"].append({"shape": "ball", "name": "knob", "at": [0, 0, 1.2], "diameter_m": 0.05, "material": "brass"})
    f = PP.faults(pl, STOOL, K)
    assert any("knob" in x and "touch" in x for x in f), f


def test_a_wrong_size_is_a_fault():
    pl = {"schema": PP.SCHEMA, "parts": [{"shape": "box", "name": "body", "at": [0, 0, 0], "size_m": [0.3, 0.3, 3.0],
                                          "material": "iron"}]}
    assert any("longest side" in x for x in PP.faults(pl, PUMP, K))
    pl["parts"][0]["size_m"] = [0.3, 0.3, 1.2]
    assert PP.faults(pl, PUMP, K) == []


def test_a_seat_needs_a_top_to_sit_on():
    f = PP.faults(stool(top_z=0.2), STOOL, K)
    assert any("nothing to sit on" in x for x in f), f


def test_a_bed_is_open_over_its_top():
    base = {"shape": "box", "name": "frame", "at": [0, 0, 0], "size_m": [0.95, 2.0, 0.45], "material": "timber"}
    head = {"shape": "box", "name": "headboard", "at": [0, 0.98, 0], "size_m": [0.95, 0.04, 1.1], "material": "timber"}
    assert PP.faults({"schema": PP.SCHEMA, "parts": [base, head]}, COT, K) == []
    roof = {"shape": "box", "name": "upper tier", "at": [0, 0, 1.0], "size_m": [0.95, 2.0, 0.1], "material": "timber"}
    post = {"shape": "pole", "name": "post", "from": [0.45, 0.95, 0], "to": [0.45, 0.95, 1.05], "diameter_m": 0.05, "material": "timber"}
    f = PP.faults({"schema": PP.SCHEMA, "parts": [base, post, roof]}, COT, K)
    assert any("upper tier" in x and "open to the ceiling" in x for x in f), f


def test_unknown_shape_and_material_are_said():
    f = PP.faults({"schema": PP.SCHEMA, "parts": [{"shape": "cone", "name": "a"},
                                                   {"shape": "ball", "name": "b", "at": [0, 0, 0.1], "diameter_m": 0.2,
                                                    "material": "jelly"}]}, PUMP, K)
    assert any("unknown shape" in x for x in f) and any("unknown material" in x for x in f)


def test_the_mesh_stands_on_the_floor_about_its_middle(tmp_path):
    pl = stool()
    for p in pl["parts"]:                                   # (planned off the origin: the shape is centred all the same)
        for k in ("at", "from", "to"):
            if k in p:
                p[k] = [p[k][0] + 3.0, p[k][1] - 2.0, p[k][2]]
    m = PP.mesh(pl["parts"])
    xs, ys, zs = zip(*m["v"])
    assert abs(min(zs)) < 1e-6 and abs(min(xs) + max(xs)) < 1e-6 and abs(min(ys) + max(ys)) < 1e-6
    assert m["size_m"] == [0.4, 0.4, 0.45]
    assert all(0 <= u <= 1 and 0 <= v <= 1 for u, v in m["uv"]) and max(max(t) for t in m["tri"]) < len(m["v"])
    out = tmp_path / "s.glb"
    PP.write_glb(m, out)
    b = out.read_bytes()
    magic, ver, total = struct.unpack("<4sII", b[:12])
    assert magic == b"glTF" and ver == 2 and total == len(b)
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    assert j["accessors"][0]["count"] == len(m["v"]) and j["images"][0]["mimeType"] == "image/png"
    # written y-up: the asset's height is the file's y
    assert abs(j["accessors"][0]["max"][1] - 0.45) < 1e-6


def test_a_glowing_part_is_painted_as_fire():
    import colorsys
    c = PP.colour_of({"shape": "ball", "glows": True, "material": "glass"})
    h, s, v = colorsys.rgb_to_hsv(*(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    (h0, h1), (s0, s1), (v0, v1) = P.FIRE_REGION["hsv"]
    assert h0 <= h <= h1 and s0 <= s <= s1 and v0 <= v <= v1


def test_which_pieces_are_solid():
    assert PP.solid_kind(STOOL, K) and PP.solid_kind(PUMP, K)
    assert not PP.solid_kind({"id": "x", "kind": "hand_thing"}, K)        # worn or carried
    assert not PP.solid_kind({"id": "x", "kind": "bystander"}, K)         # a person
    assert not PP.solid_kind({"id": "x", "kind": "terrain"}, K)           # the place's own world
    assert not PP.solid_kind({"id": "x", "kind": "landmark", "relief": {"glb": "a.glb"}}, K)   # the picture's land


def test_the_plan_is_asked_again_with_its_faults():
    said = []

    def ask(url, text, cache):
        said.append(text)
        return json.dumps(stool(top_z=0.2) if len(said) == 1 else stool())
    plan, fl, n = PP.write(STOOL, K, "", None, log=lambda m: None, ask_=ask)
    assert fl == [] and n == 2 and "nothing to sit on" in said[1] and said[1].startswith(said[0])


def test_the_prompt_says_the_size_and_the_need():
    t = PP.prompt(STOOL, K)
    assert "A person sits on it" in t and "0.42 m wide" in t
    assert "its longest side is 1.2 m" in PP.prompt(PUMP, K)


def test_a_solid_piece_is_made_by_the_asset_chain_alone(tmp_path):
    g = tmp_path / "p1.glb"
    PP.write_glb(PP.mesh(stool()["parts"]), g)
    sp = PB.with_solids({"pieces": [dict(STOOL), dict(PUMP)]}, {"p1": {"glb": str(g), "size_m": [0.4, 0.4, 0.45]},
                                                                "p2": {"glb": str(tmp_path / "none.glb"), "size_m": [1, 1, 1]}})
    assert sp["pieces"][0]["relief"]["solid"] is True and "relief" not in sp["pieces"][1]     # (no shape there: none)
    rq = P.generation_request(sp["pieces"][0], K)
    steps = [s["step"] for s in rq["plan"]["steps"]]
    assert steps == ["spec", "shape"] and rq["needs"] == ["seat"]          # nothing drawn; still measured for its seat
    spec = rq["plan"]["steps"][0]["spec"]
    assert spec["solid_parts"] is True and spec["size_m"] == [0.4, 0.4, 0.45] and spec["made_as"] == "relief"
    assert rq["asset_id"] != P.generation_request(dict(STOOL), K)["asset_id"]
    # only that build serves the piece: a near match by words does not
    recs = [{"asset_id": "stool_other_01", "piece_kind": "stool", "kind": "stool", "look": STOOL["look"], "tags": ["stool"],
             "size_m": [0.4, 0.4, 0.45], "description": "stool: a plain wooden stool"}]
    res = P.resolve([sp["pieces"][0]], recs, K)
    assert res["pieces"][0]["status"] == "generate"
    res = P.resolve([sp["pieces"][0]], recs + [dict(recs[0], asset_id=rq["asset_id"])], K)
    assert res["pieces"][0]["status"] == "library" and res["pieces"][0]["asset_id"] == rq["asset_id"]


def test_a_solid_piece_keeps_its_fire_and_its_tags():
    import relief_one as R
    s = R.spec_for({"id": "a", "class": "prop", "tags": ["stool"], "size_m": [1, 1, 1], "solid_parts": True, "tier": "mid",
                    "regions": [dict(P.FIRE_REGION)]}, Path("a.glb"))
    assert "solid_parts" in s["tags"] and "picture_relief" not in s["tags"] and s["regions"] and s["tier"] == "mid"
    s = R.spec_for({"id": "a", "class": "prop", "tags": ["landmark"], "size_m": [1, 1, 1]}, Path("a.glb"))
    assert "picture_relief" in s["tags"] and s["tier"] == "hero"


def test_a_solid_world_at_night_is_lit_as_its_scenes_are():
    import scene as S
    assert PB.SCENE_KEY_LUX_EV == S.KEY_LUX_EV
    plan = {"schema": "world/1", "stage_m": [20, 20, 8], "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
            "parts": [{"kind": "block", "name": "far wall", "at": [0, 60, 0], "size_m": [30, 2, 3], "material": "stone"}],
            "night": True}
    out = {"exposure_ev100": 5.0, "words": "", "lights": []}
    PB.solid_world_stage(out, {"_solid_world": plan, "_time": "night"})
    sun = next(l for l in out["lights"] if l["type"] == "sun")
    assert sun["lux"] >= S.KEY_LUX_EV * 2 ** 5.0 and sun["lights_sky"] is False
