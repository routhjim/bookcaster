"""A shot's look: the first-described clothes a moment before, the look before a change in the shot it happens in
(the user, 12-10: Helen should start veiled and raise her veil, not put one on)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "scenes"))
import wardrobe as WD  # noqa: E402

ROWS = [{"t": 152.0, "id": "veiled"}, {"t": 187.1, "id": "unveiled"}]


def test_she_is_veiled_before_the_line_that_names_the_veil():
    assert WD.at_shot(ROWS, 130.4)["id"] == "veiled"
    assert WD.at_shot(ROWS, 60.0) is None


def test_the_shot_she_raises_it_in_opens_veiled_and_the_next_is_unveiled():
    assert WD.at_shot(ROWS, 187.1)["id"] == "veiled"
    assert WD.at_shot(ROWS, 191.4)["id"] == "unveiled"


def test_a_first_row_has_nothing_before_it_to_open_in():
    assert WD.at_shot(ROWS[:1], 152.5)["id"] == "veiled"


def test_a_change_is_shown_in_the_next_action_shot():
    import wardrobe as WD_
    rows = [{"t": 130.0, "variant": "veiled", "id": "v", "dress": ""},
            {"t": 183.6, "variant": "unveiled", "id": "u", "dress": ""}]
    sids = ["quiet-02m10s-001304", "talk-03m03s-001836", "action-03m07s-001871", "quiet-03m09s-001896"]
    tr = WD_.shown_in_action(rows, sids)
    assert [r["t"] for r in tr] == [130.0, 187.1] and tr[1]["shown"]
    at = lambda s: WD_.at_shot(tr, WD_.shot_time(s))["variant"]        # noqa: E731
    assert [at(s) for s in sids] == ["veiled", "veiled", "veiled", "unveiled"]


def test_a_change_with_no_action_shot_near_stays_where_it_is():
    import wardrobe as WD_
    rows = [{"t": 10.0, "variant": "a", "id": "a", "dress": ""}, {"t": 100.0, "variant": "b", "id": "b", "dress": ""}]
    assert WD_.shown_in_action(rows, ["talk-01m41s-001010", "action-02m30s-001500"]) == rows


def test_a_change_made_off_screen_between_places_stays():
    import wardrobe as WD_
    rows = [{"t": 67.0, "variant": "night", "id": "n", "dress": ""}, {"t": 130.4, "variant": "dressed", "id": "d", "dress": ""}]
    seen = {"action-01m53s-001136": "bedroom", "quiet-02m18s-001384": "sitting", "action-02m23s-001432": "sitting"}
    tr = WD_.shown_in_action(rows, list(seen), seen)
    assert tr == rows
    assert WD_.at_shot(tr, WD_.shot_time("quiet-02m18s-001384"))["variant"] == "dressed"


def test_a_change_on_screen_moves_past_talk_to_the_action_shot():
    import wardrobe as WD_
    rows = [{"t": 130.0, "variant": "veiled", "id": "v", "dress": ""}, {"t": 183.6, "variant": "unveiled", "id": "u", "dress": ""}]
    seen = {"quiet-02m10s-001304": "sitting", "talk-03m03s-001836": "sitting", "action-03m07s-001871": "sitting",
            "quiet-03m09s-001896": "sitting"}
    tr = WD_.shown_in_action(rows, list(seen), seen)
    at = lambda s: WD_.at_shot(tr, WD_.shot_time(s))["variant"]        # noqa: E731
    assert [at(s) for s in seen] == ["veiled", "veiled", "veiled", "unveiled"]
