"""12-02: a barley field was built of the crop tile, 0.55 m boxes under pegs a hand thick with a ball on each, and
every engine still of the fields read as blocks and pegs. What grows is thin and stands on no bed
(sets/world_parts.py TILES, _thing)."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "sets")]

import world_parts as W  # noqa: E402

GROWS = ("grass", "crop", "straw")       # blades, stalks, strewn straw: thin things, never masses
THIN_M = 0.1                             # the widest a blade, a stalk or its ear may be on a near tile


def test_no_form_stands_on_a_bed():
    assert all(W.TILES[f][3] is None for f in W.TILES), {f: W.TILES[f][3] for f in W.TILES}


def test_what_grows_is_thin():
    for form in GROWS:
        for seed in range(3):
            things, _ = W._tile(form, 4.0, seed, 1.0, 1.0)
            for _x, _y, _w, _h, shapes in things:
                for sh in shapes:
                    wd = sh[3] if sh[0] == "pole" else max(sh[2][0], sh[2][1])
                    assert wd <= THIN_M, (form, sh)


def test_a_crop_is_clumps_of_stalks():
    things, _ = W._tile("crop", 4.0, 0, 1.0, 1.0)
    assert all(len(s) == 2 * W.CROP_STALKS for *_, s in things)
