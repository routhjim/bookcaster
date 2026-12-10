"""A standing figure's arms are held at least ARM_OUT_LEAST_DEG out from its sides (the user, 12-09)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))


def test_the_measured_angle_is_raised_to_the_least_and_a_wider_one_kept():
    import scene as S
    four = [["rot", "upperarm_l", [0, 1, 0], -4], ["rot", "upperarm_r", [0, 1, 0], 4],
            ["rot", "lowerarm_l", [1, 0, 0], 10], ["rot", "lowerarm_r", [1, 0, 0], 10]]
    out = S.relaxed_steps(four)
    assert out[0] == ["rot", "upperarm_l", [0, 1, 0], -S.ARM_OUT_LEAST_DEG] and S.ARM_OUT_LEAST_DEG >= 20
    assert out[1] == ["rot", "upperarm_r", [0, 1, 0], S.ARM_OUT_LEAST_DEG]
    assert out[2:] == four[2:]                                      # (the forearms as measured)
    wide = [["rot", "upperarm_l", [0, 1, 0], -20], ["rot", "upperarm_r", [0, 1, 0], 20]]
    assert S.relaxed_steps(wide) == [["rot", "upperarm_l", [0, 1, 0], -20.0], ["rot", "upperarm_r", [0, 1, 0], 20.0]]
    assert S.relaxed_steps([]) == [] and S.ARM_OUT_LEAST_DEG >= 10
