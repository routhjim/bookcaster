"""The spread drawing leaves out an outer layer but never what it is worn over (12-01: "a heavy dark brown wool
cloak over a rough tunic" left nothing worn, and the figure was drawn and shaped naked)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "img3d"))
import cast_char as CC  # noqa: E402

LOOK = ("a man of about 60, long grey beard, brown eyes, wearing a heavy dark brown wool cloak over a rough tunic")
CLOAK = ["heavy", "dark", "brown", "wool", "cloak"]


def test_what_the_cloak_is_worn_over_is_drawn():
    out = CC.spread_look(LOOK, CLOAK)
    assert "rough tunic" in out and "cloak" not in out


def test_a_cloak_named_alone_still_leaves_the_rest():
    out = CC.spread_look("a man, wearing a linen shirt, a heavy dark brown wool cloak, boots", CLOAK)
    assert "linen shirt" in out and "boots" in out and "cloak" not in out


def test_clothes_named_are_never_all_dropped():
    out = CC.spread_look("a man, wearing a heavy dark brown wool cloak", CLOAK)
    assert "wearing" in out
