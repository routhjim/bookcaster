"""11-28: a song is planned whole before its passages are written, and each passage is given its own beats."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shot_flow as SF  # noqa: E402

ROWS = [(0.0, 12.0, "verse 1", ["Orla mends the net.", "Tam counts the floats."]),
        (12.0, 21.0, "chorus", ["Row on, row on."]), (21.0, 27.0, "chorus", [])]


def test_the_question_names_every_passage_with_its_lines_and_its_number_of_beats():
    q = SF._board_ask(ROWS, ["Orla", "Tam", "Bryn"], "Orla", "The Jetty: a bollard on the left, a bench on the right", "They ready the boat.", "bright and glad")
    assert "PASSAGE 1: 0-12 s, verse 1, 4 beat(s)" in q and "Tam counts the floats." in q
    assert "PASSAGE 3: 21-27 s, chorus, 2 beat(s)" in q and "(music, no singing)" in q
    assert "a bollard on the left" in q and "No other spot exists" in q
    assert "Orla sings" in q and "bright and glad" in q and "Orla, Tam, Bryn" in q


def test_a_beat_said_before_is_left_out_of_the_plan():
    reply = "here: " + json.dumps({"passages": [
        {"n": 1, "beats": ["Orla sings at the jetty's end, a mug in her hand.", "Tam ties a float to the net."]},
        {"n": 2, "beats": ["Tam ties a float to the net.", "Bryn carries the oars down the steps."]},
        {"n": 3, "beats": ["Orla sings at the jetty's end, a mug in her hand", "Orla pushes the boat off."]}]})
    b = SF._board_parse(reply, 3)
    assert b[0] == ["Orla sings at the jetty's end, a mug in her hand.", "Tam ties a float to the net."]
    assert b[1] == ["Bryn carries the oars down the steps."] and b[2] == ["Orla pushes the boat off."]
    assert SF._board_parse("no json", 3) == [] and SF._board_parse('{"passages": 4}', 3) == []


def test_a_passage_reads_its_own_beats_and_without_a_plan_what_was_shown():
    n = SF._board_note(["Bryn carries the oars down the steps."])
    assert "YOUR PLAN FOR THIS PASSAGE" in n and "- Bryn carries the oars down the steps." in n
    assert SF._board_note([]) == ""
    src = Path(SF.__file__).read_text()
    assert "plan_ + _shown_note(song_shown, planned=bool(plan_))" in src


def test_a_plan_short_of_beats_is_handed_back_with_what_it_has():
    rows = [(0.0, 9.0, "verse", ["la"]), (9.0, 15.0, "chorus", ["la la"])]
    want = SF._board_want(rows)
    assert want == [3, 2]
    first = json.dumps({"passages": [{"n": 1, "beats": ["Orla mends a net by the jetty post.",
                                                        "Orla mends a net by the jetty rail.",
                                                        "Tam rows the skiff past the jetty."]},
                                     {"n": 2, "beats": ["Bryn fills a mug at the pump."]}]})
    beats = SF._board_parse(first, 2, want=want)
    assert [len(b) for b in beats] == [2, 1]                    # (the same thing at another spot is left out)
    q = SF._board_fill_ask(beats, want)
    assert "PASSAGE 1: 1 more beat(s)" in q and "PASSAGE 2: 1 more beat(s)" in q
    assert "Tam rows the skiff past the jetty." in q            # (it reads what it has)
    fill = json.dumps({"passages": [{"n": 1, "beats": ["Bryn waves from the jetty steps.", "Tam ties a rope."]},
                                    {"n": 2, "beats": ["Bryn fills a mug at the pump."]}]})
    beats = SF._board_parse(fill, 2, have=beats, want=want)
    assert beats[0][-1] == "Bryn waves from the jetty steps." and len(beats[0]) == 3   # (no more than it asks for)
    assert len(beats[1]) == 1                                   # (a beat it has is not taken again)
    assert SF._board_fill_ask([["a", "b", "c"], ["d", "e"]], want) == ""
    assert SF._board_parse("no json", 2, have=beats, want=want) == beats


def test_beside_its_plan_a_passage_reads_what_was_already_shot():
    shown = [{"kind": "talk", "action": "Orla sings at the pump"}, {"kind": "action", "action": "Tam rows the skiff"}]
    note = SF._shown_note(shown, planned=True)
    assert "ALREADY SHOT" in note and "- the singer: Orla sings at the pump" in note and "- Tam rows the skiff" in note
    assert SF._shown_note([], planned=True) == ""


def test_a_names_article_is_not_a_person():
    cast = ["The Mate", "Old Bryn"]
    assert SF._people_words("The Mate stands by the pump. A bench sits against the wall.", cast) == \
        "The Mate stands by the pump."
    assert SF._people_words("An old crate sits by the rail. Bryn sits on it.", cast) == "Bryn sits on it."
