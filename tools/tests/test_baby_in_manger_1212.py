"""A baby laid in its manger is said lying in it in every shot that sees the manger (redraw.laid_in_view); the
world plan builds no second manger (world_plan.not_twice); a key opens with the book's own style (frame_open)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(ROOT / "redraw"))
sys.path.insert(0, str(ROOT / "scenes"))
sys.path.insert(0, str(ROOT))

import redraw as R  # noqa: E402
import world_plan as W  # noqa: E402

CRADLE = {"name": "cradle", "words": "the cradle (manger)", "box": [0.2, 0.6, 0.5, 0.9]}
TROUGH = {"name": "work_piece_4", "words": "the wooden trough", "box": [0.6, 0.6, 0.9, 0.9]}


def shot(chin, area=0.0, things=(CRADLE, TROUGH)):
    return {"people": {"m": {"box": [0.4, 0.2, 0.6, 0.9], "area": 0.1, "head_to_camera_deg": 0},
                       "d": {"box": [0.3, 0.7, 0.32, 0.72] if area else None, "area": area,
                             "joints2d": {"chin": [chin[0], chin[1], False], "head_top": [chin[0], chin[1] - 0.01, False]}}},
            "things": list(things)}


POSES = {"d": "lying", "_laid": ["d"], "_bed": {"d": "cradle"}}


def test_a_hidden_baby_is_said_lying_in_its_manger():
    ppl = R.people(shot((0.3, 0.75)), POSES)
    d = [p for p in ppl if p[0] == "d"]
    assert d and d[0][3] == "lying in the cradle (manger)"


def test_its_head_out_of_the_frame_with_its_manger_in_it_is_still_said():
    assert any(p[0] == "d" for p in R.people(shot((0.3, 1.05)), POSES))


def test_not_said_when_its_manger_is_out_of_the_frame():
    assert not any(p[0] == "d" for p in R.people(shot((0.7, 0.75), things=(TROUGH,)), POSES))


def test_said_in_words_where_it_lies_never_turned_away():
    cast = {"d": {"noun": "baby", "statue": "lying", "trigger": "chr_baby"}, "m": {"noun": "man"}}
    ppl = R.people(shot((0.3, 0.75)), POSES)
    w = R.people_words(ppl, False, cast)
    assert "in the cradle (manger), plainly seen in it" in w
    assert "turned away" not in w.split("The man")[0]


def test_world_plan_builds_no_second_manger():
    spec = {"_lying_phrases": ["in the manger"],
            "pieces": [{"id": "p1", "kind": "cradle", "look": "manger, a wooden feeding trough", "phrases": ["in the manger"]},
                       {"id": "p2", "kind": "work_piece", "look": "A bucket", "phrases": ["by the bucket"]}]}
    plan = {"parts": [{"kind": "block", "name": "wooden manger trough"}, {"kind": "block", "name": "barrel"},
                      {"kind": "block", "name": "old cradle"}]}
    assert W.not_twice(plan, spec) == ["wooden manger trough", "old cradle"]
    assert [p["name"] for p in plan["parts"]] == ["barrel"]
    assert W.not_twice({"parts": [{"name": "manger"}]}, {"pieces": spec["pieces"]}) == []    # nobody lies there


def test_a_key_opens_with_the_books_style():
    assert R.frame_open("") == "A photographed frame from a period film."
    o = R.frame_open("Warm watercolor and ink illustration.")
    assert o.startswith("A frame from a period story, painted as warm watercolor") and "photographed" not in o


def test_a_painted_key_fills_its_frame():
    # (12-26: some keys of a watercolour film were a sheet of paper, the painting ragged at white edges)
    o = R.frame_open("Warm watercolor and ink illustration.")
    assert R.FILLS in o and "no bare paper" in o
    assert R.FILLS not in R.frame_open("")       # (a photographed frame has no paper to show)
