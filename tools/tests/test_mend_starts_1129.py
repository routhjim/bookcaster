"""11-29: a shot a little too short takes the time it lacks from a neighbour (shot_flow._mend_starts), so the passage
is not sent back to the director for a third of a second. Made-up shots."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import shot_flow as SF  # noqa: E402


def shots(*rows):
    return [{"start": t, "kind": k} for t, k in rows]


def starts(s):
    return [x["start"] for x in s]


def test_the_next_shot_starts_later_when_it_has_the_time_to_spare():
    s = shots((0.0, "action"), (2.6, "action"), (4.3, "action"), (8.0, "action"))
    assert SF._mend_starts(s, 12.0) == 1
    assert starts(s) == [0.0, 2.6, 4.6, 8.0]


def test_else_the_short_shot_starts_earlier():
    s = shots((0.0, "action"), (3.0, "action"), (4.7, "action"), (6.8, "action"))
    assert SF._mend_starts(s, 11.0) == 1
    assert starts(s) == [0.0, 2.7, 4.7, 6.8]


def test_a_talk_shot_is_not_moved_and_gives_nothing():
    s = shots((0.0, "talk"), (3.0, "action"), (4.7, "talk"), (9.0, "action"))
    assert SF._mend_starts(s, 12.0) == 0 and starts(s) == [0.0, 3.0, 4.7, 9.0]
    s = shots((0.0, "action"), (3.0, "talk"), (4.7, "action"), (9.0, "action"))
    assert SF._mend_starts(s, 12.0) == 0


def test_a_shot_far_too_short_a_last_shot_and_bad_starts_are_left():
    s = shots((0.0, "action"), (3.0, "action"), (4.0, "action"), (9.0, "action"))        # (a second short)
    assert SF._mend_starts(s, 12.0) == 0
    s = shots((0.0, "action"), (3.0, "action"), (6.0, "action"))                         # (the last runs to the end)
    assert SF._mend_starts(s, 7.5) == 0
    assert SF._mend_starts(shots((0.0, "action"), (0.0, "action")), 5.0) == 0
    assert SF._mend_starts([{"kind": "action"}, {"start": "x"}], 5.0) == 0


def test_nobody_is_left_too_short_by_it():
    s = shots((0.0, "action"), (2.0, "action"), (3.7, "action"), (5.8, "action"))        # (neither neighbour can give)
    assert SF._mend_starts(s, 9.0) == 0 and starts(s) == [0.0, 2.0, 3.7, 5.8]
