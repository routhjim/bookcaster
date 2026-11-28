"""11-28: a medium shot of someone doing something is not taken from so near that the head fills the frame. Made-up
people only."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", ""):
    sys.path.insert(0, str(A / sub))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import speakers as S  # noqa: E402
import staging_synth as SY  # noqa: E402


def why(dist, focal, speaker=None):
    subj = {"a": SY.person([0.0, 0.0], (0.0, -1.0))}
    cam = SY.cam([0.0, -dist, 1.55], [0.0, 0.0, 1.5], focal)["camera"] if isinstance(SY.cam([0, -1, 1.5], [0, 0, 1.5], 50), dict) \
        and "camera" in SY.cam([0, -1, 1.5], [0, 0, 1.5], 50) else SY.cam([0.0, -dist, 1.55], [0.0, 0.0, 1.5], focal)
    return [w for w in S.framing_why(cam, "medium", speaker, None, False, ["a"], subj, [1152, 640],
                                     opts={"subject": "a", "line_subject": "a"})[0] if "too close" in w]


def test_a_medium_of_an_act_from_arms_length_is_refused_and_from_across_the_room_is_not():
    assert why(0.6, 50) and not why(2.4, 50)
    assert not why(0.6, 50, speaker="a")                 # (a talk shot's large face is its own rule)
