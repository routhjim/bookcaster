"""An outfit planned again under a new name keeps the name it had: its sheet, likeness pictures and figure go by
that name (11-29)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from tts_reader import video as V  # noqa: E402


def test_the_same_change_keeps_its_name():
    was = {"Ann": [{"from": 2, "id": "rain cape", "dress": "a grey oilcloth cape over her smock"}],
           "Bo": [{"from": 4, "id": "night shirt", "dress": "a long linen night shirt"}]}
    new = {"Ann": [{"from": 2, "id": "cape drawn close", "dress": "a cape drawn close over her smock"},
                   {"from": 9, "id": "apron", "dress": "a canvas apron over her smock"}],
           "Bo": [{"from": 4, "id": "night shirt", "dress": "a night shirt"}],
           "Cy": [{"from": 2, "id": "boat cloak", "dress": "a boat cloak"}]}
    assert V.same_outfits(was, new) == 1
    assert [r["id"] for r in new["Ann"]] == ["rain cape", "apron"]         # the same paragraph: the same outfit
    assert new["Bo"][0]["id"] == "night shirt" and new["Cy"][0]["id"] == "boat cloak"


def test_two_old_outfits_at_one_paragraph_are_not_guessed_between():
    was = {"Ann": [{"from": 2, "id": "rain cape", "dress": "x"}, {"from": 2, "id": "sun hat", "dress": "y"}]}
    new = {"Ann": [{"from": 2, "id": "cape drawn close", "dress": "z"}]}
    assert V.same_outfits(was, new) == 0 and new["Ann"][0]["id"] == "cape drawn close"
    # ... but with one of them planned again by its own name, the other one is the match
    new = {"Ann": [{"from": 2, "id": "sun hat", "dress": "y"}, {"from": 2, "id": "cape drawn close", "dress": "z"}]}
    assert V.same_outfits(was, new) == 1 and {r["id"] for r in new["Ann"]} == {"sun hat", "rain cape"}


def test_ensure_wardrobe_uses_it(monkeypatch):
    plan = {"look": {"characters": {"Ann": "a woman of about 30, wearing a smock"}, "places": {}}, "pictures": [],
            "wardrobe": {"Ann": [{"from": 2, "id": "rain cape", "dress": "a grey oilcloth cape over her smock"}]},
            "wardrobe_k": "stale"}
    monkeypatch.setattr(V, "plan_wardrobe", lambda *a, **k: {"Ann": [{"from": 2, "id": "cape drawn close",
                                                                        "dress": "a cape drawn close"}]})
    said = []
    assert V.ensure_wardrobe(plan, "One.\n\nTwo.", "u", "m", said.append)
    assert plan["wardrobe"]["Ann"] == [{"from": 2, "id": "rain cape", "dress": "a grey oilcloth cape over her smock"}]
    assert any("keep the name they had" in x for x in said)
