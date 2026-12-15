"""A place in the open is built under its drawing's own sky when that is not a clear blue one: no clear atmosphere,
air (height fog) of the drawn sky's colour and a soft sun (tools/assets/sets/place_build.py drawn_sky, drawn_air,
solid_world_stage). A ship's deck drawn under a golden overcast was built under a clear blue sky, 12-14."""
import sys
from pathlib import Path

from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("assets/sets", "assets", "")]
import place_build as P  # noqa: E402


def drawing(tmp_path, top, bottom=(60, 50, 40), name="d.png"):
    im = Image.new("RGB", (320, 180), bottom)
    im.paste(Image.new("RGB", (320, 60), top), (0, 0))
    f = tmp_path / name
    im.save(f)
    return f


def test_a_golden_overcast_is_measured(tmp_path):
    s = P.drawn_sky(drawing(tmp_path, (197, 183, 161)))
    assert s and s["hex"] == "#c5b7a1"


def test_a_clear_blue_sky_keeps_the_engine_sky(tmp_path):
    assert P.drawn_sky(drawing(tmp_path, (120, 170, 225))) is None


def test_a_dark_top_is_not_taken_for_sky(tmp_path):
    assert P.drawn_sky(drawing(tmp_path, (70, 55, 35))) is None


def test_no_drawing_no_sky():
    assert P.drawn_sky(None) is None and P.drawn_sky("/nonexistent.png") is None


def test_the_air_shows_the_drawn_colour_at_the_exposure():
    a = P.drawn_air({"rgb": [0.5, 0.5, 0.5]}, 5.0)
    assert a["type"] == "fog" and a["max_opacity"] == 1.0
    # linear 0.214 x 1.2 x 32
    assert abs(a["color"][0] - 0.214 * 1.2 * 32) < 0.1
    assert P.drawn_air({"rgb": [0.5, 0.5, 0.5]}, 6.0)["color"][0] > a["color"][0]


def test_a_day_under_a_drawn_overcast_is_built_under_it(tmp_path):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("places", "scenes")]
    import world_parts as WP
    from test_solid_world_1128 import WORLD
    spec = {"place": "Jetty (outside)", "kind": "outdoors", "period": "not stated", "size": "medium", "openings": [],
            "pieces": [], "relations": [], "named_places": {}, "room": "Outside: a jetty on a lake"}
    sp = PB_with(WP, WORLD, spec)
    sp["_time"] = "day"
    sp["_sheet_png"] = str(drawing(tmp_path, (197, 183, 161)))
    out = {"structure": [], "materials": {}, "exposure_ev100": 9.0, "lights": [], "words": ""}
    P.solid_world_stage(out, sp)
    assert out["lights"][0]["angle_deg"] == P.DRAWN_AIR_SUN_DEG and out["lights"][1]["atmosphere"] is False
    fog = out["lights"][2]
    assert fog["type"] == "fog" and fog["color"][0] > fog["color"][2]           # (golden, not blue)
    blue = {"structure": [], "materials": {}, "exposure_ev100": 9.0, "lights": [], "words": ""}
    P.solid_world_stage(blue, dict(sp, _sheet_png=str(drawing(tmp_path, (120, 170, 225), name="b.png"))))
    assert blue["lights"][1]["atmosphere"] is True and not any(l["type"] == "fog" for l in blue["lights"])


def PB_with(WP, world, spec):
    return P.with_world(spec, WP.for_place(world, spec["place"]))
