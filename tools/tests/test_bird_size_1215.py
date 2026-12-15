"""A creature made as a statue is as long as its kind (tools/assets/story_keys.py STATUE_BEAST): a ship's parrot, of no
kind listed, stood 1.2 m long on the cabin's table, 12-15."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import story_keys as SK  # noqa: E402


def long_of(look):
    return next((m for rx, m in SK.STATUE_BEAST if re.search(rx, look, re.I)), SK.STATUE_BEAST_M)


def test_birds_and_small_creatures_are_their_own_size():
    assert long_of("a medium-sized African grey parrot with silver-tipped wing feathers") == 0.4
    assert long_of("a herring gull") == 0.4 and long_of("a grey goose") == 0.8 and long_of("a robin") == 0.2
    assert long_of("a shaggy sheepdog") == 1.0 and long_of("a bay horse") == 2.3 and long_of("a bear") == SK.STATUE_BEAST_M
