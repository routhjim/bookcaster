"""The director tried another way beside the book's plan (12-08 user: "making the shot director persist through all
shots in the scene"): a folder of its own, a scene planned whole, the scene's conversation kept."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _sf(**env):
    for k in ("BOOKCASTER_SHOTS_AS", "BOOKCASTER_DIRECT_SCENE_PLAN", "BOOKCASTER_DIRECT_WHOLE_SCENE"):
        os.environ.pop(k, None)
    os.environ.update(env)
    import shot_flow
    return importlib.reload(shot_flow)


def test_the_books_own_shots_folder_unless_a_try_is_named():
    SF = _sf()
    assert SF.shot_dir(Path("/b"), "ch1").name == "shots" and not SF.SCENE_PLAN and not SF.WHOLE_SCENE
    SF = _sf(BOOKCASTER_SHOTS_AS="Scene-1!", BOOKCASTER_DIRECT_SCENE_PLAN="1", BOOKCASTER_DIRECT_WHOLE_SCENE="1")
    assert SF.shot_dir(Path("/b"), "ch1").name == "shots_as_scene1" and SF.SCENE_PLAN and SF.WHOLE_SCENE
    try:
        _sf().plan_beside(Path("/b"), "ch1", 0, 10)
        assert False, "it must refuse to plan into the book's own folder"
    except RuntimeError:
        pass


def test_a_scenes_plan_question_and_what_each_passage_reads_of_it():
    SF = _sf()
    q = SF._scene_board_ask([(0.0, 14.0, ["It was early.", 'Holmes SAYS ALOUD: "Very sorry to knock you up."']),
                             (14.0, 21.0, ["I dressed."])], "Holmes (tall); Watson (stout)",
                            "a bed against the wall, a door", "Holmes wakes Watson", "Watson lies in bed", "")
    assert "PASSAGE 1: 0-14 s, 4 beat(s)" in q and "PASSAGE 2: 14-21 s, 2 beat(s)" in q
    assert "AS IT OPENS: Watson lies in bed" in q and '"blocking"' in q and "never the camera" in q
    reply = ('{"blocking": "Watson lies in the bed, facing the door. Holmes stands by the bed.", "passages": '
             '[{"n": 1, "beats": ["Wide: Watson asleep in the bed", "Close: Holmes at the bedside, speaking"]}, '
             '{"n": 2, "beats": ["Watson pulls on his coat by the door"]}]}')
    beats = SF._board_parse(reply, 2, want=[4, 2])
    assert [len(b) for b in beats] == [2, 1]
    bl = SF._scene_blocking(reply)
    assert bl.startswith("Watson lies in the bed")
    note = SF._scene_note(beats[1], bl)
    assert "Watson pulls on his coat" in note and "blocking" in note and "Wide: Watson asleep" not in note
    assert SF._scene_note([], "") == "" and SF._scene_blocking("no json") == ""


def test_a_plan_reads_as_lines():
    SF = _sf()
    rows = SF.shot_rows([{"id": "m1", "t": 65.0}], {"m1": [{"t": 65.0, "dur": 3.2, "kind": "action", "framing": "wide",
                                                           "who": ["Holmes"], "picture": "Holmes  at the\nwindow"}]})
    assert rows == ["1:05.0  3.2s  action wide    [Holmes]  Holmes at the window"]


def test_who_is_only_spoken_of_is_not_in_the_room():
    SF = _sf()
    names = ["Doctor Watson", "Sherlock Holmes", "Helen Stoner", "Doctor Grimesby Roylott"]
    r = ('{"blocking": "x", "enters": {"Doctor Watson": 1, "Sherlock Holmes": 1, "Helen Stoner": 1, '
         '"Roylott": null, "A Stranger": 2}, "passages": []}')
    e = SF._scene_enters(r, names)
    assert e == {"Doctor Watson": 1, "Sherlock Holmes": 1, "Helen Stoner": 1, "Doctor Grimesby Roylott": None}
    assert SF._scene_enters('{"enters": {"Helen Stoner": 3}}', names) == {"Helen Stoner": 3}
    assert SF._scene_enters("no json", names) == {} and SF._scene_enters('{"blocking": "x"}', names) == {}
    assert '"enters"' in SF.SCENE_BOARD_ASK and "SPOKEN OF" in SF.SCENE_BOARD_ASK
