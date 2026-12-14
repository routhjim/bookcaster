"""12-13 a field at night measured by its ground, not its sky; a plan with more of a thing than its drawing shows
gives the drawn ones to its nearest pieces."""
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1] / "assets"
for p in ("sets", "scenes", ""):
    sys.path.insert(0, str(T / p))
import concept as CO
import story_keys as SK


def test_fewer_drawn_than_planned_go_to_the_nearest():
    ps = [{"id": "w12", "at_xy": [2, 6]}, {"id": "w14", "at_xy": [-2, 7]}]
    assert [p["id"] for p in CO.fewer_of(ps, [[0.1, 0.2, 0.4, 0.5]])] == ["w14"]
    assert [p["id"] for p in CO.fewer_of(ps, [[0.6, 0.2, 0.9, 0.5]])] == ["w12"]


def test_a_world_in_the_open_is_measured_by_its_ground(tmp_path):
    from PIL import Image
    d = tmp_path / "place"
    ue = tmp_path / "set" / "ue"
    d.mkdir()
    ue.mkdir(parents=True)

    def pic(path, sky, ground):
        im = Image.new("RGB", (100, 100), sky)
        im.paste(Image.new("RGB", (100, 50), ground), (0, 50))
        im.save(path)
    pic(d / "world_sheet.png", (60, 60, 90), (80, 60, 40))          # (a lit night sky, a dim ground)
    pic(ue / "s_wide_0.png", (5, 5, 10), (200, 150, 90))            # (a black sky, a ground as by day)

    class K:
        def d(self, place):
            return d

        def set_dir(self, place):
            return tmp_path / "set"

        eye_stills = SK.Story.eye_stills
    assert SK.Story.light_off(K(), "x") > 1.0


def test_what_lies_scattered_takes_the_drawings_colour_there():
    import world_land as WL
    c = WL.also_colour("scrub", "#825f3d")
    r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
    assert r > g > b                     # (brown as the drawn hillside, not the kit's green)
    assert r < 0x82                      # (a shade darker than it)
