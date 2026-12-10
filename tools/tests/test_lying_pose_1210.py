"""Where the plan has people lying (story_keys.lying_pose): by words, never by letters ("slightly" is not lying;
the sitting room was given a bed for "standing, leaning slightly forward", 12-10)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import story_keys as SK  # noqa: E402


def test_lying_words():
    for p in ("lying", "lying on his side", "reclining", "lies still", "asleep in the chair"):
        assert SK.lying_pose(p), p


def test_not_lying():
    for p in ("standing, leaning slightly forward", "sitting quietly", "standing", "", None, "kneeling", "early"):
        assert not SK.lying_pose(p), p
