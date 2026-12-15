"""A place of an earlier plan that the plan now has no shot in is not built (story_keys.Story.run): a plan asked again
named the cabin "Cabin Below" where it had said "Cabin Below (inside)", and the old name's set was built for nobody
(20 minutes) and stopped at its cast, 12-14."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "assets"))
import story_keys as SK  # noqa: E402


def test_a_place_with_no_shot_in_this_plan_is_not_run(tmp_path, monkeypatch):
    st = SK.Story.__new__(SK.Story)
    st.work, st.keys = tmp_path / "work", tmp_path / "keys"
    st.keys.mkdir()
    st.places = {"Cabin Below (inside)": {"slug": "cabin_below_inside", "set": "a"},
                 "Cabin Below": {"slug": "cabin_below", "set": "b"}}
    st.ids = ["s1", "s2"]
    st.plan = {"s1": [{"place": "Cabin Below", "people": [{"name": "Finn"}]}],
               "s2": [{"place": "Cabin Below", "people": [{"name": "Finn"}]}]}
    ran = []
    monkeypatch.setattr(SK.Story, "run_place", lambda self, p, todo, redo: ran.append(p))
    monkeypatch.setattr(SK.Story, "draw_all", lambda self, *a, **k: None)
    monkeypatch.setattr(SK.Story, "keyless", lambda self, p: [])
    monkeypatch.setattr(SK.PK, "approved", lambda d: None)
    rep = st.run()
    assert ran == ["Cabin Below"]
    assert list(rep) == ["Cabin Below"]


def test_a_shot_with_no_key_this_time_keeps_no_earlier_picture(tmp_path, monkeypatch):
    # (12-15: a deck's drawn shot failed three runs on and the review sheet showed its two-day-old picture)
    st = SK.Story.__new__(SK.Story)
    st.work, st.keys = tmp_path / "work", tmp_path / "keys"
    st.keys.mkdir()
    st.places = {"Ship Deck": {"slug": "ship_deck", "set": "a"}}
    st.ids = ["s1"]
    st.plan = {"s1": [{"place": "Ship Deck", "people": [{"name": "Finn"}]}]}
    (st.keys / "s1_s0.png").write_bytes(b"old")
    monkeypatch.setattr(SK.Story, "run_place", lambda self, p, todo, redo: None)       # (stops before its keys)
    monkeypatch.setattr(SK.Story, "draw_all", lambda self, *a, **k: None)
    monkeypatch.setattr(SK.Story, "keyless", lambda self, p: [])
    monkeypatch.setattr(SK.PK, "approved", lambda d: None)
    rep = st.run()
    assert rep["Ship Deck"]["keys"] == 0 and not (st.keys / "s1_s0.png").exists()
