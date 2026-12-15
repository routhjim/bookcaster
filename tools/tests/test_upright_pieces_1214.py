"""A place's structural uprights (a mast, a post, a pillar) are a plain round timber of their height, listed with the
solid pieces (tools/assets/story_keys.py upright_pieces). Drawn from its words, a cabin's "mast post, a thick vertical
timber rising through the cabin" was made a model boat in the middle of the room (12-14)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "assets"))
import story_keys as SK  # noqa: E402


def test_a_mast_post_is_a_round_timber_through_the_room(tmp_path, monkeypatch):
    st = SK.Story.__new__(SK.Story)
    st.work = tmp_path / "w"
    st.places = {"Cabin": {"slug": "cabin", "set": "s"}}
    d = st.d("Cabin")
    (d / "place_spec_c.json").write_text(json.dumps({"_room_m": [4.0, 4.5, 2.1], "pieces": [
        {"id": "p6", "kind": "work_piece", "look": "mast post, a thick vertical timber rising through the cabin from "
                                                   "keel to deck above, bare dark oak"},
        {"id": "p1", "kind": "table", "look": "long heavy wooden table"},
        {"id": "p9", "kind": "bed", "look": "narrow canvas hammock slung from posts"}]}))
    assert st.upright_pieces("Cabin") == 1
    got = json.loads((d / "solid_pieces.json").read_text())
    assert list(got) == ["p6"] and Path(got["p6"]["glb"]).exists()
    w, dd, h = got["p6"]["size_m"]
    assert abs(h - 2.1) < 0.01 and w <= SK.UPRIGHT_D_M[1] + 0.01
    assert "dark_timber" in got["p6"]["glb"]


def test_a_free_post_with_its_own_cut_of_the_drawing_is_shaped_from_it(tmp_path):
    # (12-15: a quay's mooring post, drawn weathered with rope and wreath, stood a bare cylinder in every key)
    st = SK.Story.__new__(SK.Story)
    st.work = tmp_path / "w"
    st.places = {"Harbor": {"slug": "harbor", "set": "s"}}
    d = st.d("Harbor")
    cut = tmp_path / "p2.png"
    cut.write_bytes(b"x")
    (d / "place_spec_c.json").write_text(json.dumps({"pieces": [
        {"id": "p2", "kind": "landmark", "look": "A mooring post, a thick upright timber set into the quay",
         "source": str(cut), "_seen_size_m": [0.34, 0.34, 1.5]},
        {"id": "p3", "kind": "landmark", "look": "A mooring post, weathered", "_seen_size_m": [0.3, 0.3, 1.2]},
        {"id": "p4", "kind": "landmark", "look": "the main mast, a tall spar", "source": str(cut)},
        {"id": "p5", "kind": "landmark", "look": "a stone pillar rising to the ceiling", "source": str(cut)}]}))
    assert st.upright_pieces("Harbor") == 3
    got = json.loads((d / "solid_pieces.json").read_text())
    assert sorted(got) == ["p3", "p4", "p5"]                 # (no cut, a mast, through the room: plain; p2 is shaped)
