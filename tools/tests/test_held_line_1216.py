"""A key's words name a thing in the hand of someone drawn by their own LoRA, in one short sentence (redraw.held_line).

12-16: held near the engine's frame without a word, 20 of 30 held things outlasted the redraw. The sentence is said
only where the engine's frame shows the thing in a hand, only for a person with a LoRA, and names nothing else.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "redraw"))
import redraw as R  # noqa: E402

CAST = {"a": {"noun": "man", "lora": "/x/a.safetensors"}, "b": {"noun": "woman"}}
PPL = [("a", [0.1, 0.1, 0.4, 0.9]), ("b", [0.6, 0.1, 0.9, 0.9])]


def scene(tmp, things, mask=True):
    (tmp / "guides").mkdir()
    if mask:
        (tmp / "guides" / "s1_mask_things.png").write_bytes(b"x")
    (tmp / "result.json").write_text(json.dumps({"shots": [{"name": "s1", "things": things}]}))
    (tmp / "spec_round0.json").write_text(json.dumps({"cameras": [{"name": "s1", "carried": {
        "a": [{"asset": "m1", "at": "hand", "name": "tin mug"}, {"asset": "c1", "at": "head", "name": "paper crown"}],
        "b": [{"asset": "l1", "at": "hand", "name": "lantern"}]}}]}))
    return tmp


def test_a_thing_in_the_hand_of_someone_with_a_lora_is_said_in_one_sentence(tmp_path):
    sd = scene(tmp_path, [{"person": "a", "asset": "m1", "at": "hand"}, {"person": "a", "asset": "c1", "at": "head"},
                          {"person": "b", "asset": "l1", "at": "hand"}])
    assert R.held_line(sd, "s1", PPL, CAST) == "The man holds a tin mug in his hand."


def test_nothing_is_said_when_the_frame_shows_no_held_thing(tmp_path):
    sd = scene(tmp_path, [{"person": "a", "asset": "m1", "at": "hand"}], mask=False)
    assert R.held_line(sd, "s1", PPL, CAST) == ""
    assert R.held_line(sd, "s2", PPL, CAST) == ""
