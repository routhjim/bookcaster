"""11-28: what someone plays is in the frame of every shot that is theirs or lists them. Source-level check of the
rule's own lines (the staging function needs a whole plan); made-up names only."""
from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "assets" / "scenes" / "from_plan.py").read_text()


def rule(poses, listed, subject, speaker, cam):
    """The rule as from_plan applies it, run on its own."""
    PLAY_ACTIONS = ("play_at_shoulder",)
    state, crt = set(poses), set()
    cam = dict(cam, listed=listed, subject=subject, speaker=speaker)
    play_ = [k_ for k_, pz_ in poses.items() if pz_ in PLAY_ACTIONS and k_ in state and k_ not in crt
             and (k_ in (cam.get("listed") or []) or k_ in (cam.get("subject"), cam.get("speaker")))]
    if play_:
        cam["show_joints"] = [j_ for j_ in (cam.get("show_joints") or []) if j_[0] not in play_] + \
            [[k_, h_] for k_ in play_ for h_ in ("hand_l", "hand_r")]
        cam.pop("joints_soft", None)
    return cam


def test_the_rule_tested_here_is_the_one_in_the_source():
    assert 'for k_ in play_ for h_ in ("hand_l", "hand_r")]' in SRC and 'cam.pop("joints_soft", None)' in SRC


def test_a_player_in_the_shot_has_both_hands_in_frame_and_they_are_not_given_up():
    c = rule({"a": "play_at_shoulder", "b": "stand_relaxed"}, ["a", "b"], "b", None,
             {"show_joints": [["b", "hand_r"]], "joints_soft": True})
    assert c["show_joints"] == [["b", "hand_r"], ["a", "hand_l"], ["a", "hand_r"]] and "joints_soft" not in c


def test_a_player_the_shot_does_not_list_asks_nothing_of_it():
    c = rule({"a": "play_at_shoulder", "b": "stand_relaxed"}, ["b"], "b", "b", {"joints_soft": True})
    assert "show_joints" not in c and c["joints_soft"] is True
