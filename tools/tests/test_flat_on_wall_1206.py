"""A flat thing of a wall that its model does not fill is set by its box on that wall (place_build.flat_on_wall): a
study's curtains, fitted 1.35 and 1.63 m tall out in the room, as its drawing measured on 12-06."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets" / "sets"))
sys.path.insert(0, str(ROOT / "tools" / "assets"))
import place_build as PB  # noqa: E402

FX = json.loads((Path(__file__).parent / "fixtures" / "flat_on_wall_1206.json").read_text())


def main():
    depth, fit = FX["depth"], {"things": FX["things"], "frame": "set"}
    W = depth["room_m"][0]
    out = PB.flat_on_wall(fit, depth)["things"]
    for k in ("s5", "w6"):                          # the two curtains the model did not fill
        t = out[k]
        assert t.get("_on_wall") and t["at_wall"] == "right", (k, t)
        assert 2.0 <= t["size_m"][2] <= 2.76, (k, t["size_m"])            # (floor to near the ceiling, as drawn)
        assert abs(t["xy"][0] + min(t["size_m"][:2]) / 2 - W / 2) < 0.01, (k, t["xy"])    # (flat against the wall)
        assert t["facing"] == [-1.0, 0.0] and t["z"] < 0.1, (k, t)
        assert min(t["size_m"][:2]) < 0.4
    for k in ("s3", "p6", "s12", "p1"):             # a thing its model fills, and one that is not flat: as fitted
        assert out[k] == fit["things"][k], k
    assert PB.flat_on_wall(None, depth) is None and PB.flat_on_wall(fit, None) is fit
    low = {"things": {"x": dict(fit["things"]["s5"], _key=json.dumps([[0.3, 0.9, 0.5, 0.99], ""]))}}
    assert not PB.flat_on_wall(low, depth)["things"]["x"].get("_on_wall")     # (a box seen on no wall: left as fitted)
    print("ok a flat thing its model does not fill is set by its box on its wall")


if __name__ == "__main__":
    main()
