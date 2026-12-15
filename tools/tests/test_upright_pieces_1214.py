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
