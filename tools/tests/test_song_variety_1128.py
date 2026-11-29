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


def test_repeats_are_judged_on_the_directors_own_words_not_on_what_people_wear():
    # with names swapped for a long description two different acts of one person read alike
    worn = "the woman in the long green coat with brass buttons and the grey scarf "
    shown = [{"kind": "action", "action": "Orla tunes the lute."}]
    shots = [{"kind": "action", "action": worn + "pours the jug."}]
    assert SF._song_repeats(shots, [{"kind": "action", "action": worn + "tunes the lute."}]) != []     # (the old way)
    assert SF._song_repeats(shots, shown, ["Orla pours the jug."]) == []
    assert SF._song_repeats(shots, shown, ["Orla tunes the lute"]) != []


def test_the_director_reads_what_the_song_has_shown():
    n = SF._shown_note([{"kind": "talk", "action": "Tam sings by the counter."},
                        {"kind": "action", "action": "Bryn stacks the mugs."}, {"kind": "quiet", "action": ""}])
    assert "2 shots" in n and "- the singer: Tam sings by the counter." in n and "- Bryn stacks the mugs." in n
    assert SF._shown_note([]) == ""


def test_history_goes_by_whole_turns_and_older_half_at_once():
    t = lambda i, n=1: [{"role": "user", "content": f"q{i}" + "x" * 100}] + \
        [{"role": "assistant", "content": f"a{i}" + "y" * 100}] * n
    turns = [t(i) for i in range(6)]
    assert SF._trim_turns(turns, 10 ** 6) == turns                      # under the limit: untouched (cache serves it)
    cut = SF._trim_turns(turns, 700)
    assert cut == turns[3:] and cut[0][0]["role"] == "user"             # whole turns, the newest kept
    assert len(SF._trim_turns([t(0, 9)], 10)) == 1                      # the last turn always stays
    src = Path(SF.__file__).read_text()
    assert "THE BLOCKING where this scene OPENS" in src and "prefix=1 + len(talk_)" in src and "tried_" not in src
