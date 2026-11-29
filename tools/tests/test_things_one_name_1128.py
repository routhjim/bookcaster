"""One thing goes by one name through a place (11-28): the account, asked a few shots at a time, named the same
held thing several ways and each name was made as its own object."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import place_spec as PS


def test_article_and_look_words_are_one_thing():
    to = PS.one_name(["mug", "a mug", "a mug", "chipped green mug", "oar", "an oar"])
    assert to["mug"] == to["a mug"] == to["chipped green mug"] == "chipped green mug"
    assert to["oar"] == to["an oar"] == "oar"


def test_a_name_two_things_could_take_stays_its_own():
    to = PS.one_name(["mug", "tin mug", "glass mug"])
    assert to == {"mug": "mug", "tin mug": "tin mug", "glass mug": "glass mug"}


def test_an_earlier_runs_name_wins():
    to = PS.one_name(["a mug", "chipped green mug"], known=["mug"])
    assert to["a mug"] == to["chipped green mug"] == "mug"


def test_things_gives_one_name_one_size_and_keeps_the_names(tmp_path, monkeypatch):
    plan = {"s1": [{"people": [{"name": "Orla"}], "action": "Orla lifts a mug."}],
            "s2": [{"people": [{"name": "Orla"}], "action": "Orla drinks."}]}
    acc = {"s1": {"Orla": [{"what": "a mug", "on": "held", "size_cm": 10}]},
           "s2": {"Orla": [{"what": "chipped green mug", "on": "held", "size_cm": 14}]}}
    asked = []

    def fake(url, text, cache):
        asked.append(text)
        if text.startswith(PS.THINGS_ASK[:40]):
            return json.dumps(acc)
        if "whole or part" in text:
            return "whole"
        if "yes or no" in text:
            return "no"
        return "A chipped green mug with a thick handle"
    monkeypatch.setattr(PS, "ask", fake)
    out = PS.things(plan, ["s1", "s2"], "the jetty", [], "http://x", tmp_path)
    ts = [out[i]["Orla"][0] for i in ("s1", "s2")]
    assert {t["what"] for t in ts} == {"chipped green mug"}
    assert len({t["size_cm"] for t in ts}) == 1
    assert sum("whole or part" in t for t in asked) == 1           # asked about once, not once a name
    assert json.loads((tmp_path / "known_things.json").read_text()) == ["chipped green mug"]
    acc["s1"]["Orla"][0]["what"] = "the mug"                       # a later run names it another way
    out = PS.things(plan, ["s1", "s2"], "the jetty", [], "http://x", tmp_path)
    assert {out[i]["Orla"][0]["what"] for i in ("s1", "s2")} == {"chipped green mug"}
