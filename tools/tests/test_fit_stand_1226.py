"""A thing fitted higher off the floor than it is tall, which its drawing says the floor carries, keeps its height on
a plain stand (12-26: a bust on a tall pedestal the fit left out lay on the floor)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import place_build as PB


def thing(z, size, **kw):
    return dict({"xy": [-0.5, 1.36], "z": z, "yaw_deg": 0.0, "facing": [0.0, -1.0], "size_m": size}, **kw)


def run(things, plan=None):
    fit = PB.fit_held({"things": things}, [4.2, 3.2, 3.0])
    return PB.fit_stand(fit, plan or {"parts": [], "materials": {"stone": {}}})


def test_a_bust_far_off_the_floor_keeps_its_height_on_a_stand():
    fit, plan, ids = run({"p4": thing(1.23, [0.46, 0.52, 0.89], held="floor")})
    assert ids == ["p4"] and fit["things"]["p4"]["z"] == 1.23
    b = plan["parts"][-1]
    assert b["kind"] == "block" and b["at"] == [-0.5, 1.36, 0.0] and b["size_m"][2] == 1.23
    assert b["size_m"][0] < 0.46 and b["material"] == "stone"


def test_a_chair_fitted_a_little_high_stands_on_the_floor():
    fit, plan, ids = run({"p1": thing(0.3, [0.7, 0.7, 1.0], held="floor")})
    assert ids == [] and fit["things"]["p1"]["z"] == 0.0 and plan["parts"] == []


def test_what_a_wall_holds_is_left_alone():
    fit, plan, ids = run({"p3": thing(1.5, [1.0, 0.1, 0.6], held="wall")})
    assert ids == [] and fit["things"]["p3"]["z"] == 1.5


def test_nothing_fitted_changes_nothing():
    assert PB.fit_stand(None, {"parts": []}) == (None, {"parts": []}, [])


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
