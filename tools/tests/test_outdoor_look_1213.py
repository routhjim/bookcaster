"""12-13 a world in the open as its drawing: lit as dark as its drawing (no drawing-eye still: its wide stills);
its walls and huts wear materials drawn from the drawing; a hut the drawing shows is made from its own picture;
its things cut from the drawing are set beside their models; a solid that stood for a piece goes when the piece
is laid."""
import json
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1] / "assets"
for p in ("img3d", "sets", "scenes", ""):
    sys.path.insert(0, str(T / p))
import concept as CO
import place_build as PB
import story_keys as SK


def test_a_world_with_no_eye_still_is_measured_by_its_wide_stills(tmp_path):
    ue = tmp_path / "set" / "ue"
    ue.mkdir(parents=True)
    for n in ("s_wide_0.png", "s_wide_1.png", "s_wide_0_painted.png"):
        (ue / n).write_bytes(b"")

    class K:
        def set_dir(self, place):
            return tmp_path / "set"
    assert [q.name for q in SK.Story.eye_stills(K(), "x")] == ["s_wide_0.png", "s_wide_1.png"]
    (ue / "s_wide_eye.png").write_bytes(b"")
    assert [q.name for q in SK.Story.eye_stills(K(), "x")] == ["s_wide_eye.png"]


def test_a_world_in_the_open_wears_its_drawn_materials(tmp_path):
    png = tmp_path / "world_sheet.png"
    png.write_bytes(b"")
    sw = tmp_path / "world_sheet_swatches"
    sw.mkdir()
    (sw / "mat_stone_tile.png").write_bytes(b"")
    mats = {"stone": {"preset": "worn_concrete", "color": "#765b53", "color2": "#765b53"},
            "timber": {"preset": "dark_wood", "color": "#4a3120"}}
    got = PB.drawn_materials(mats, str(png), {})
    assert got["stone"]["preset"] == "picture" and got["stone"]["texture"].endswith("mat_stone_tile.png")
    assert "color" not in got["stone"] and got["timber"] == mats["timber"]
    assert PB.drawn_materials(mats, str(png), {"inside": True}) == mats     # (a room wears its walls' own)


def _hut_plan():
    return {"stage_m": [12, 12, 3], "parts": [{"kind": "building", "name": "stone hut", "at": [2, 4, 0],
                                              "size_m": [3, 3, 2.5], "wall": "stone"}]}


def test_a_hut_is_looked_for_in_the_drawing_and_made_only_where_found(tmp_path):
    sp = {"period_words": "Roman Judea", "_sheet_png": str(tmp_path / "world_sheet.png")}
    pieces, plan = PB.world_props(sp, _hut_plan(), records=[], sources=None)       # (listed, to be cut)
    assert [p["id"] for p in pieces] == ["w0"] and "stone hut" in pieces[0]["look"]
    pieces, plan = PB.world_props(sp, _hut_plan(), records=[], sources={})         # (not found: its walls stay)
    assert pieces == [] and plan["parts"][0]["kind"] == "building"
    crop = tmp_path / "w0.png"
    crop.write_bytes(b"")
    pieces, _ = PB.world_props(sp, _hut_plan(), records=[], sources={"w0": str(crop)})
    assert pieces[0]["source"] == str(crop)
    pieces, _ = PB.world_props({"period_words": "Roman Judea"}, _hut_plan(), records=[], sources=None)
    assert pieces == []                                                           # (no drawing: its walls)


def test_a_solid_standing_for_a_piece_meanwhile_says_whose():
    plan = {"stage_m": [12, 12, 3], "parts": [{"kind": "sheaf", "name": "barley bundle", "at": [-3, -5, 0]}]}
    pieces, plan = PB.world_props({"period_words": ""}, plan, records=[], sources=None)
    assert plan["parts"][0]["_piece"] == pieces[0]["id"] == "w0"


def test_things_cut_from_the_drawing_are_named_by_what_they_are():
    lay = {"pieces": [{"id": "w7", "name": "work_piece_7"}, {"id": "w9", "name": "bench"}]}
    spec = {"_cut_boxes": {"w7": [0.1, 0.5, 0.2, 0.7]},
            "pieces": [{"id": "w7", "look": "barley bundle, of crop; Roman Judea"}]}
    got = PB.cut_blocks(lay, spec)
    assert got == {"w7": {"name": "barley bundle", "set_name": "work_piece_7", "box": [0.1, 0.5, 0.2, 0.7]}}


def test_a_cut_thing_finds_its_model_by_its_set_name(tmp_path):
    hit = tmp_path / "prop" / "wp_a" / "ue"
    hit.mkdir(parents=True)
    (hit / "wp_a_medium.png").write_bytes(b"")
    st = CO.model_stills({"fixtures": [{"name": "work_piece_7", "asset": "wp_a"}]},
                         {"w7": {"name": "barley bundle", "set_name": "work_piece_7"}}, tmp_path)
    assert st["w7"].endswith("wp_a_medium.png")


def test_materials_are_drawn_by_their_words_and_what_is_built_of_them():
    t = SK.material_prompt("grey stone", ["stone hut", "curved stone wall"])
    assert "grey stone of the stone hut, curved stone wall in the reference picture" in t
