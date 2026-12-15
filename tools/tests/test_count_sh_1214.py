"""The people counter for drawn pictures is the repo's own script (tools/assets/redraw/count.sh), run from the repo it
lives in: the lab's copy ran from a worktree since removed, and every drawn-only shot failed (12-14)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "assets"))


def test_the_counter_is_the_repos_and_names_no_fixed_path():
    import story_keys as SK
    sh = SK.COUNT_SH
    assert sh == HERE.parents[0] / "assets" / "redraw" / "count.sh" and sh.exists()
    t = sh.read_text()
    assert "worktrees" not in t and "/home/" not in t
    assert (HERE.parents[0] / "assets" / "redraw" / "count_people.py").exists()
    gen = (HERE.parents[0] / "assets" / "places" / "generate.py").read_text()
    assert '"redraw" / "count.sh"' in gen and "redraw5" not in gen.split("COUNT_SH", 1)[1].split("\n", 1)[0]
