"""12-13 a group the director's scenes list ("the whole crew") is no one of the cast, and was dropped: a song's chorus
on deck was cast and drawn as its lead alone. It now reaches the place's set sheet, and a sheet's crowd is not
overruled by a passage that names no one."""
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1]
for p in ("", "assets/scenes"):
    sys.path.insert(0, str(T / p))
import place_spec as PS
import shot_flow as SF


def test_the_scenes_groups_by_place(monkeypatch):
    monkeypatch.setattr(SF, "scene_list", lambda b, s, log=print: [
        {"place": "Ship Deck (outside)", "others": ["the whole crew"]},
        {"place": "Ship Deck (outside)", "others": ["The whole crew", "the fiddler"]},
        {"place": "Harbor (outside)", "others": []}])
    g = SF.scene_groups(Path("."), "x")
    assert g[SF.RG.place_key("Ship Deck (outside)")] == ["the whole crew", "the fiddler"]
    assert not g.get(SF.RG.place_key("Harbor (outside)"))


def test_no_groups_leaves_the_set_question_as_it_was():
    q = SF.SET_ASK.format(place="p", period="", people="A", shots="- s", said="w", others="")
    assert "The story's words there: w\n\nReply with JSON only:" in q


def test_the_directors_crowd_is_not_overruled_by_a_passage_naming_no_one(monkeypatch):
    monkeypatch.setattr(PS, "ask", lambda url, q, cache: "none")
    assert PS.crowd_size("Deck", {"_director_crowd": "the ship's crew in oilskins"}, "", "", Path(".")) == \
        ("few", "the ship's crew in oilskins")
    assert PS.crowd_size("Deck", {}, "", "", Path(".")) == ("none", "")
    monkeypatch.setattr(PS, "ask", lambda url, q, cache: "few: other shepherds")
    assert PS.crowd_size("Stable", {}, "", "", Path(".")) == ("none", "")       # (a guess, as before)
