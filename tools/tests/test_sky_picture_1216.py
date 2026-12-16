"""A place in the open under the sky its drawing shows, as a picture on far walls (tools/assets/sets/sky_picture.py).
12-16: a ship's deck under air of one flat colour read as a room in most of its keys."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import sky_picture as S  # noqa: E402


def sky(tmp_path, land=0.0, dark=False):
    from PIL import Image
    w, h = 320, 160
    im = Image.new("RGB", (w, h))
    for y in range(h):
        for x in range(w):
            v = 60 if dark else 170 + (30 if (x // 40 + y // 20) % 2 else 0)
            im.putpixel((x, y), (v, v - 10, v - 30) if y < h * (1 - land) else (40, 45, 40))
    f = tmp_path / "sky.png"
    im.save(f)
    return f


def test_a_sky_is_laid_whole_and_ends_in_one_colour(tmp_path):
    from PIL import Image
    got = S.lay(sky(tmp_path), tmp_path / "t.png")
    assert got and got["cut"] == 0
    im = Image.open(tmp_path / "t.png")
    assert im.size == (320, 160)
    assert len({im.getpixel((x, 0)) for x in range(0, 320, 16)}) == 1
    assert S.top_colour(tmp_path / "t.png") == got["top"]


def test_land_drawn_under_it_is_cut_off(tmp_path):
    from PIL import Image
    got = S.lay(sky(tmp_path, land=0.25), tmp_path / "t.png")
    assert got and 0.2 <= got["cut"] <= 0.3
    im = Image.open(tmp_path / "t.png")
    assert im.getpixel((10, im.size[1] - 1))[0] > 100


def test_a_picture_mostly_land_is_no_sky(tmp_path):
    assert S.lay(sky(tmp_path, land=0.7), tmp_path / "t.png") is None


def test_the_walls_meet_at_their_corners(tmp_path):
    st, mats = S.walls("sky.png", 5.0, 300.0, -5.0)
    assert len(st) == 4 and all(e["shadow"] is False and e["material"] in mats for e in st)

    def u(side, x, y):
        m = mats[f"sky_{side}"]
        return (x * m["u_axis"][0] + y * m["u_axis"][1] - m["u0"]) / m["width_m"]
    for (a, b, x, y) in (("north", "east", 300, 300), ("east", "south", 300, -300),
                         ("south", "west", -300, -300), ("west", "north", -300, 300)):
        assert abs(u(a, x, y) - u(b, x, y)) < 1e-6 and u(a, x, y) in (0.0, 1.0)
    m = mats["sky_north"]
    assert m["top_m"] - m["height_m"] == -5.0 and m["nits"] == round(1.2 * 32, 2)


def test_the_walls_stand_beyond_the_far_land():
    st = [{"base": [0, 330, 0], "size_m": [160, 165, 30]}, {"base": [0, 0, -5], "size_m": [4000, 4000, 1]}]
    assert S.far_of(st) == round(1.2 * (330 + 82.5), 1)
    assert S.far_of([]) == S.FAR_M


def test_the_walls_stand_beyond_far_land_that_is_a_ball_about_its_centre():
    st = [{"kind": "ball", "name": "rise_far", "center": [-40.0, -367.0, -42.0], "diameter_m": 200.0,
           "size_m": [200.0, 224.0, 142.0]},
          {"kind": "cone", "name": "pine", "base": [10.0, 420.0, 0.0], "diameter_m": 4.0, "height_m": 9.0}]
    assert S.far_of(st) >= 1.2 * (367.0 + 112.0)
