"""11-28: a song's shots never say the same thing twice. Made-up shots only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shot_flow as SF  # noqa: E402


def test_a_shot_that_says_what_an_earlier_one_said_is_sent_back():
    shown = [{"kind": "action", "action": "Orla lifts the lute over her head, laughing at the crowd."},
             {"kind": "talk", "action": "Tam sings to the room, a mug in his hand."}]
    shots = [{"kind": "action", "action": "Orla lifts the lute over her head, laughing at the crowd"},      # again
             {"kind": "action", "action": "Bryn stacks the mugs on the shelf behind the counter."},        # new
             {"kind": "talk", "action": "Tam sings to the room, a mug in his hand."},                      # again
             {"kind": "quiet", "action": "Bryn stacks the mugs on the shelf behind the counter"}]          # again, here
    f = SF._song_repeats(shots, shown)
    assert [x.split(" shows")[0] for x in f] == ["shot 1", "shot 3", "shot 4"]
    assert "someone else of the scene" in f[0] and "the singer somewhere else" in f[1]


def test_new_things_pass_and_a_shot_without_an_action_is_not_judged():
    shots = [{"kind": "action", "action": "Orla tunes the lute by the window."},
             {"kind": "talk", "action": ""}, {"kind": "talk"},
             {"kind": "action", "action": "Bryn pours from the jug at the long table."}]
    assert SF._song_repeats(shots, []) == []
    assert "No two shots of the whole song show the same thing" in SF.SONG_RULES
