"""A far part of a picture's land takes its colour without its sky's (tools/assets/scenes/world_land.py colours): a
horizon read too high left a ship's far shore of dark rocks and firs mostly sky in its cell, and its hills were built
a pale tan, 12-14."""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import world_land as WL  # noqa: E402

SKY, ROCK, SEA = (197, 183, 161), (90, 85, 80), (60, 70, 80)


def picture(tmp_path):
    im = Image.new("RGB", (300, 300), SEA)
    im.paste(Image.new("RGB", (300, 105), SKY), (0, 0))          # sky to 0.35 of the height
    im.paste(Image.new("RGB", (300, 15), ROCK), (0, 105))         # the far shore along the horizon
    f = tmp_path / "p.png"
    im.save(f)
    return f


def test_a_far_part_read_with_sky_in_it_is_the_lands_colour(tmp_path):
    c = WL.colours(picture(tmp_path), 0.25)                       # (the horizon read too high: sky in the far band)
    r, g, b = (int(c[("far", "centre")][i:i + 2], 16) for i in (1, 3, 5))
    assert max(abs(r - ROCK[0]), abs(g - ROCK[1]), abs(b - ROCK[2])) < 25


def test_a_far_part_that_is_all_sky_like_keeps_its_own(tmp_path):
    im = Image.new("RGB", (300, 300), SKY)
    f = tmp_path / "s.png"
    im.save(f)
    assert WL.colours(f, 0.25)[("far", "centre")] == "#%02x%02x%02x" % SKY
