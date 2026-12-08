"""`bookcaster video --rebuild staging`: the set is kept, its people are placed again and their keys drawn again."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets"))
sys.path.insert(0, str(ROOT / "tools" / "assets" / "scenes"))
sys.path.insert(0, str(ROOT))
import story_keys as SK  # noqa: E402
from tts_reader import bookcaster as BC  # noqa: E402


def test_a_staging_rebuild_keeps_the_set_and_places_the_people_again():
    first = min(SK.STEPS.index(x) for x in BC.REBUILD_REDO["staging"])
    assert SK.STEPS.index("set") < first <= SK.STEPS.index("stage")      # the set is kept; the staging follows
    assert "staging" not in BC.REBUILD_UNTIL                              # ... and it goes on to the keys


def test_a_keys_rebuild_moves_nobody():
    assert min(SK.STEPS.index(x) for x in BC.REBUILD_REDO["keys"]) > SK.STEPS.index("stage")


if __name__ == "__main__":
    test_a_staging_rebuild_keeps_the_set_and_places_the_people_again()
    test_a_keys_rebuild_moves_nobody()
    print("ok")
