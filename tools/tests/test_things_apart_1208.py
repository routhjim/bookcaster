"""Fitted things may not stand in the same space (sets/place_build.py fit_apart)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for d in ("sets", "places", "scenes", ""):
    sys.path.insert(0, str(ROOT / "tools" / "assets" / d))
import place_build as PB  # noqa: E402


def T(xy, size, yaw=0.0, z=0.0, **kw):
    return dict(xy=list(xy), size_m=list(size), yaw_deg=yaw, z=z, **kw)


def into(a, b):
    return PB._fit_into(PB._fit_rect(a), PB._fit_rect(b))[0]


def test_two_things_in_one_space_are_moved_apart_the_smaller_one():
    fit = {"things": {"desk": T([0, 0], [1.6, 0.8, 0.8]), "chair": T([0.2, -0.3], [0.5, 0.5, 0.9])}}
    r = PB.fit_apart(fit, [6.0, 6.0, 3.0])
    assert list(r["moved"]) == ["chair"] and r["things"]["desk"]["xy"] == [0, 0]
    assert into(r["things"]["chair"], r["things"]["desk"]) <= PB.APART_TOL_M + 1e-6
    assert fit["things"]["chair"]["xy"] == [0.2, -0.3]               # (the fit given is not changed)


def test_what_hangs_or_lies_thin_on_a_wall_is_in_nothings_way():
    fit = {"things": {"desk": T([0, 2.5], [1.6, 0.8, 0.8]), "window": T([0, 2.9], [1.0, 0.1, 1.2], z=1.0),
                      "curtain": T([0.3, 2.85], [0.6, 0.15, 2.0]), "lamp": T([0, 2.5], [0.2, 0.2, 0.5], z=0.8)}}
    assert "moved" not in PB.fit_apart(fit, [6.0, 6.0, 3.0])


def test_a_thing_at_a_wall_moves_along_it_and_a_flat_one_stays():
    fit = {"things": {"locker": T([-2.8, 2.0], [0.4, 1.6, 2.5], flat=True, at_wall="left"),
                      "cot": T([-2.6, 1.6], [0.7, 1.3, 0.55], at_wall="left")}}
    r = PB.fit_apart(fit, [6.0, 8.0, 3.0])
    assert list(r["moved"]) == ["cot"] and r["things"]["cot"]["xy"][0] == -2.6 and r["things"]["cot"]["xy"][1] < 1.6
    assert into(r["things"]["cot"], r["things"]["locker"]) <= PB.APART_TOL_M + 1e-6


def test_with_no_room_to_move_it_is_said_and_nothing_leaves_the_room():
    fit = {"things": {"a": T([0, 0], [1.9, 1.0, 1.0]), "b": T([0.2, 0], [1.5, 1.0, 1.0])}}
    r = PB.fit_apart(fit, [2.0, 1.0, 3.0])
    assert r.get("stuck") == [["a", "b"]] and "moved" not in r


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("ok")


def test_a_bed_slides_along_its_wall_out_of_the_fireplace_and_the_small_things_beside_it_step_aside():
    fit = {"things": {"bed": T([-2.2, 2.33], [1.66, 2.03, 1.39], at_wall="left", held="built"),      # (said "built": deep, so furniture)
                      "fire": T([-1.2, 3.28], [1.59, 0.37, 1.05], at_wall="back", held="built"),
                      "stand": T([-2.75, 1.2], [0.54, 0.29, 0.75], at_wall="left"),
                      "table": T([-2.54, 1.0], [0.37, 0.4, 0.59])}}
    r = PB.fit_apart(fit, [6.06, 6.92, 2.38])
    th = r["things"]
    assert th["fire"]["xy"] == [-1.2, 3.28] and th["bed"]["xy"][0] == -2.2 and th["bed"]["xy"][1] < 2.33
    assert "stuck" not in r
    for a_ in th:
        for b_ in th:
            assert a_ >= b_ or into(th[a_], th[b_]) <= PB.APART_TOL_M + 1e-6, (a_, b_)
