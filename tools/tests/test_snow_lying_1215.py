"""Snow a place's words lay on its ground lies there as thin drifts: over the stage and the land near it, on a low
slab as on the ground, never on water nor under what stands (tools/assets/scenes/world_land.py lay,
tools/assets/sets/world_parts.py cover). A harbour "dusted with snow", its cobbles read as stone, was built with no snow
anywhere, 12-15."""
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "scenes", "")]
import world_land as WL  # noqa: E402
import world_parts as WP  # noqa: E402


def read(cover="stones"):
    return {"land": [{"row": r, "col": c, "cover": "water" if c == "right" and r != "far" else cover, "thick": "none",
                      "lies": "level", "also": "nothing"} for r in WL.ROWS for c in WL.COLS],
            "ground": "Cobblestone, grey"}


def plan():
    return {"schema": WP.SCHEMA, "stage_m": [14, 14, 10], "parts": [],
            "ground": [{"name": "quay", "material": "stone", "z_m": 0}, {"name": "water", "material": "water", "z_m": -1.5}]}


def snow_of(p):
    return [q for q in p["parts"] if q.get("form") == "snow"]


def test_words_of_snow_lay_it_and_others_do_not():
    assert len(snow_of(WL.lay(plan(), read(), cols={}, said="a cobblestone quay dusted with snow"))) == 1
    assert snow_of(WL.lay(plan(), read(), cols={}, said="a snow-dusted quay"))[0]["thick"] == "thin"
    assert snow_of(WL.lay(plan(), read(), cols={}, said="a yard buried in snow"))[0]["thick"] == "thick"
    for said in ("a cobblestone quay in summer", "a quay with no snow on it", "a quay without snow"):
        assert snow_of(WL.lay(plan(), read(), cols={}, said=said)) == [], said
    # (a ground that is itself snow needs none lying on it)
    assert snow_of(WL.lay(plan(), read("snow"), cols={}, said="deep snow everywhere")) == []
    assert re.search(WL.SNOW_RX, "snowy cobbles") and not re.search(WL.SNOW_RX, "a snowdrop")


def test_snow_lies_on_the_land_and_a_low_slab_not_on_water_nor_under_what_stands():
    p = plan()
    L = 6000.0
    p["ground"][0].update(extent_m=L, center=[-(L / 2 - 2.0), 0.0])          # (the shore 2 m to the right)
    p["parts"] = [{"kind": "block", "name": "quay slab", "at": [-4, 0, -0.5], "size_m": [12, 10, 0.5], "material": "stone"},
                  {"kind": "block", "name": "shed", "at": [-4, 4, 0], "size_m": [3, 3, 3], "material": "stone"},
                  {"kind": "cover", "name": "snow_lying", "_land": True, "form": "snow", "ring_m": [0.0, 18.0],
                   "bearing_deg": [-180.0, 180.0], "tile_m": 4.0, "stage_m": [14, 14], "thick": "thick",
                   "material": "snow"}]
    out = WP.build(p)
    snow = [s for s in out["structure"] if s.get("name") == "snow_lying"]
    assert len(snow) > 40
    at = [s.get("at") or s.get("base") or s.get("center") for s in snow]
    assert all(a[0] <= 2.0 for a in at), max(a[0] for a in at)                    # (none over the water)
    assert any(-10 < a[0] < 2 and abs(a[1]) < 5 for a in at)                      # (on the slab)
    assert not any(abs(a[0] + 4) < 1.2 and abs(a[1] - 4) < 1.2 for a in at)       # (none under the shed)
    assert all(abs(a[2]) < 0.1 for a in at)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")
