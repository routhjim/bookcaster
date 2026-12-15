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


def test_the_land_is_taken_clear_of_what_stands_before_it(tmp_path):
    # (12-15: a harbour's far shore of grey rock behind a moored boat's tan sail was built as tan dunes)
    SAIL = (150, 116, 78)
    f = picture(tmp_path)
    im = Image.open(f)
    im.paste(Image.new("RGB", (200, 120), SAIL), (0, 60))        # a sail over the far shore's left and centre
    im.save(f)
    box = [[0.0, 0.2, 200 / 300, 0.6]]
    c = WL.colours(f, 0.35, box)
    for col in ("left", "centre", "right"):
        r, g, b = (int(c[("far", col)][i:i + 2], 16) for i in (1, 3, 5))
        assert max(abs(r - ROCK[0]), abs(g - ROCK[1]), abs(b - ROCK[2])) < 25, col
    r, g, b = (int(WL.colours(f, 0.35)[("far", "left")][i:i + 2], 16) for i in (1, 3, 5))
    assert abs(r - SAIL[0]) < 25                                   # (unboxed, the sail's colour: as before)
    # a "thing" boxed over most of the picture is the land itself
    assert WL.colours(f, 0.35, [[0, 0, 1, 0.9]]) == WL.colours(f, 0.35)


def test_thing_boxes_reads_the_file_beside_the_picture(tmp_path):
    import json
    f = picture(tmp_path)
    assert WL.thing_boxes(f) == []
    (tmp_path / "p.boxes1.json").write_text(json.dumps({"boxes": [[], [[0, 0, 0.5, 0.5]], [[0.1, 0.1, 0.2, 0.2]]]}))
    assert WL.thing_boxes(f) == [[0, 0, 0.5, 0.5], [0.1, 0.1, 0.2, 0.2]]
