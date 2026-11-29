"""A thing that glows in none of its shots is asked about once, not shot by shot (11-28)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import place_spec as PS


def _run(tmp_path, monkeypatch, any_answer):
    plan = {f"s{k}": [{"people": [{"name": "Orla"}], "action": f"Orla does thing {k} with the mug and the lamp."}]
            for k in range(1, 5)}
    acc = {i: {"Orla": [{"what": "mug", "on": "held", "size_cm": 10}, {"what": "lamp", "on": "held", "size_cm": 30}]}
           for i in plan}
    asked = []

    def fake(url, text, cache):
        asked.append(text)
        if text.startswith(PS.THINGS_ASK[:40]):
            return json.dumps(acc)
        if "whole or part" in text:
            return "whole"
        if "At any of these moments" in text:
            return any_answer(text)
        if "At that moment" in text:
            return "yes" if "A thing in it: lamp" in text else "no"
        if "What colour" in text:
            return "warm yellow"
        if "yes or no" in text:
            return "no"
        return "A plain thing of its kind, well used"
    monkeypatch.setattr(PS, "ask", fake)
    out = PS.things(plan, list(plan), "the jetty", [], "http://x", tmp_path)
    return out, asked


def test_a_dark_thing_is_asked_once_and_a_glowing_one_shot_by_shot(tmp_path, monkeypatch):
    out, asked = _run(tmp_path, monkeypatch, lambda t: "yes" if "A thing in them: lamp" in t else "no")
    per_shot = [t for t in asked if t.startswith("In a scene this happens") and "At that moment" in t]
    assert len(per_shot) == 4 and all("A thing in it: lamp" in t for t in per_shot)
    assert sum("At any of these moments" in t for t in asked) == 2
    row = {t["what"]: t for t in out["s2"]["Orla"]}
    assert row["lamp"].get("glow") == "warm yellow" and "glow" not in row["mug"]


def test_asked_once_it_may_glow_everything_is_asked_as_before(tmp_path, monkeypatch):
    out, asked = _run(tmp_path, monkeypatch, lambda t: "yes")
    assert sum("At that moment" in t for t in asked) == 8
