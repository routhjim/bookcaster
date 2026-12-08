"""What holds a raised thing up is asked of its drawing, and the set stands it by the answer."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for d in ("sets", "places", "scenes", ""):
    sys.path.insert(0, str(ROOT / "tools" / "assets" / d))
import place_build as PB  # noqa: E402
import concept as CO  # noqa: E402


def T(xy, size, z=0.0, yaw=0.0, **kw):
    return dict(xy=list(xy), size_m=list(size), yaw_deg=yaw, z=z, **kw)


def test_the_answers_first_word_says_what_holds_it():
    seen = {}

    def ask(jobs):
        seen.update(jobs[0])
        return {"held": {"p1": "FLOOR. It stands on a low platform.", "s3": " Wall - it is a window set into it",
                         "p3": "ON: the mantel of the fireplace", "s9": "I cannot tell."}}
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        pic = Path(td) / "sheet.png"
        Image.new("RGB", (64, 48), (90, 90, 90)).save(pic)
        got = CO.held_by(pic, [{"id": k, "name": n, "box": [0.1, 0.1, 0.5, 0.5]} for k, n in
                               (("p1", "throne"), ("s3", "window"), ("p3", "clock"), ("s9", "bag"))], ask)
        assert Path(seen["image"]).name == "sheet_held.png" and Path(seen["image"]).exists()
        assert "Box 1 marks the throne" in seen["ask"]["p1"] and "Box 4 marks the bag" in seen["ask"]["s9"]
    assert {k: v["held"] for k, v in got.items()} == {"p1": "floor", "s3": "wall", "p3": "on", "s9": None}


def test_a_thing_the_drawing_says_stands_on_the_floor_is_set_on_it():
    fit = {"things": {"throne": T([0, 4], [1.1, 1.0, 1.9], z=0.63, held="floor", at_wall="back"),
                      "window": T([-2, 3], [0.4, 0.2, 1.0], z=1.6, held="wall"),
                      "bag": T([1, 1], [0.4, 0.2, 0.2], z=0.42), "lamp": T([2, 2], [0.2, 0.2, 0.4], z=2.2, held="ceiling")}}
    r = PB.fit_held(fit)
    z = {k: t["z"] for k, t in r["things"].items()}
    assert z == {"throne": 0.0, "window": 1.6, "bag": 0.42, "lamp": 2.2}         # (unasked: where it was fitted)
    assert r["set_down"] == {"throne": {"from_z": 0.63, "on": "floor"}} and fit["things"]["throne"]["z"] == 0.63


def test_a_thing_that_stands_on_another_is_set_on_its_top_and_over_it():
    fit = {"things": {"lower": T([0, 3], [0.8, 0.4, 0.83], at_wall="back"),
                      "upper": T([0.1, 3.3], [0.7, 0.3, 0.85], z=0.95, held="on", at_wall="back"),
                      "desk": T([3, 0], [1.6, 0.8, 0.8]), "far": T([-3, -3], [0.2, 0.2, 0.3], z=1.5, held="on")}}
    r = PB.fit_held(fit)
    up = r["things"]["upper"]
    assert up["z"] == 0.83 and abs(up["xy"][1] - 3.2) < 1e-6 and up["xy"][0] == 0.1
    assert r["set_down"]["upper"]["on"] == "lower" and "far" not in r["set_down"] and r["things"]["far"]["z"] == 1.5


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("ok")


def test_what_rests_on_a_part_of_a_thing_under_its_top_stays_there():
    fit = {"things": {"chair": T([0, 0], [0.6, 0.6, 0.93]), "bag": T([0.05, 0], [0.4, 0.2, 0.2], z=0.42, held="on"),
                      "bunk": T([2, 3], [2.3, 1.5, 0.55]), "shelf": T([2.6, 3.7], [0.5, 0.3, 0.17], z=0.95, held="wall"),
                      "figurine": T([2.6, 3.65], [0.18, 0.1, 0.39], z=1.19, held="on"),
                      "fire": T([-2, 1], [1.1, 0.5, 1.06], z=0.34, held="floor"),
                      "clock": T([-2, 1], [0.4, 0.17, 0.65], z=1.4, held="on")}}
    r = PB.fit_held(fit)
    z = {k: t["z"] for k, t in r["things"].items()}
    assert z["bag"] == 0.42                                    # (on the chair's seat, under its back's top)
    assert z["figurine"] == 1.12 and r["set_down"]["figurine"]["on"] == "shelf"   # (the nearest top, not the bunk's)
    assert z["fire"] == 0.0 and z["clock"] == 1.06             # (the fireplace set down first, the clock on it there)
