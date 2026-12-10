"""The director squares a room with its scene: closed questions of where loose furniture stands, and the moves."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", "sets", "places", ""):
    sys.path.insert(0, str(A / sub))
import blocking as B  # noqa: E402
import place_build as PB  # noqa: E402

ROOM = [4.4, 7.4]
THINGS = [{"id": "w2", "name": "fireplace", "xy": [-2.0, 0.5], "size_m": [0.5, 1.1, 1.0], "fixed": True},
          {"id": "s11", "name": "window", "xy": [1.0, 3.6], "size_m": [0.9, 0.1, 1.4], "fixed": True},
          {"id": "p1", "name": "writing desk", "xy": [-0.8, 0.8], "size_m": [1.4, 0.7, 0.8]},
          {"id": "p4", "name": "wingback armchair", "xy": [1.7, 1.4], "size_m": [0.9, 0.9, 1.1]},
          {"id": "p12", "name": "sofa", "xy": [0.4, 2.6], "size_m": [1.9, 0.8, 0.9]},
          {"id": "s9", "name": "candlestick", "xy": [0.0, 3.5], "size_m": [0.15, 0.15, 0.3]}]


class Asker:
    def __init__(self, answers):
        self.answers, self.seen = answers, []

    def choose(self, prompt, options):
        self.seen.append((prompt, options))
        for k, v in self.answers.items():
            if f"where should the {k} " in prompt:
                return v
        return "where it is"


def test_each_loose_thing_is_asked_one_closed_question_built_from_the_room():
    a = Asker({"writing desk": "against the right wall", "wingback armchair": "beside the fireplace", "sofa": "somewhere nice"})
    got = B.review({"room_m": ROOM, "things": THINGS, "scene": "Holmes greets Helen Stoner by the fire."}, a)
    assert [p.split("where should the ")[1].split(" (")[0] for p, _ in a.seen] == ["sofa", "writing desk", "wingback armchair"]
    q, opts = a.seen[1]
    assert opts == ["where it is", "beside the fireplace", "beside the window", "against the left wall",
                    "against the right wall", "against the back wall", "in the middle of the room"]
    assert "- the fireplace: middle left (fixed" in q and "Holmes greets Helen Stoner by the fire." in q
    assert got["moves"] == {"p1": {"to": "wall:right", "said": "against the right wall"},
                            "p4": {"to": "beside:w2", "said": "beside the fireplace"}}      # (the sofa's was no option)
    assert B.review({"room_m": ROOM, "things": THINGS, "scene": ""}, a)["moves"] == {}


def T(xy, size, **kw):
    return dict(xy=list(xy), size_m=list(size), yaw_deg=0.0, z=0.0, **kw)


def test_the_set_moves_what_the_director_moved_and_nothing_else():
    fit = {"things": {"w2": T([-2.0, 0.5], [0.5, 1.1, 1.0], at_wall="left", held="built"),
                      "p1": T([-0.8, 0.8], [1.4, 0.7, 0.8]), "p4": T([1.7, 1.4], [0.9, 0.9, 1.1], at_wall="right"),
                      "p12": T([0.4, 2.6], [1.9, 0.8, 0.9])},
           "stage": {"p1": {"to": "wall:right", "said": "against the right wall"},
                     "p4": {"to": "beside:w2", "said": "beside the fireplace"}, "zz": {"to": "middle"},
                     "p12": {"to": "beside:nothing"}}}
    r = PB.fit_staged(fit, ROOM)
    t = r["things"]
    assert abs(t["p1"]["xy"][0] - 1.5) < 1e-6 and t["p1"]["xy"][1] == 0.8 and t["p1"]["at_wall"] == "right"
    c = t["p4"]                                   # out from the fireplace's wall, to its side nearer the room's middle
    assert c["xy"][0] > -2.0 + 0.25 + 0.45 and abs(c["xy"][1] - 0.5) > 0.55 + 0.45 and "at_wall" not in c
    assert abs(c["xy"][1]) <= 3.7 and t["p12"] == fit["things"]["p12"] and t["w2"] == fit["things"]["w2"]
    assert set(r["staged"]) == {"p1", "p4"} and fit["things"]["p1"]["xy"] == [-0.8, 0.8]
    assert PB.fit_staged({"things": fit["things"]}, ROOM) == {"things": fit["things"]}
    m = PB.fit_staged(dict(fit, stage={"p12": {"to": "middle"}}), ROOM)["things"]["p12"]
    assert m["xy"][0] == 0.0 and abs(m["xy"][1]) <= 7.4 / 6 + 1e-6


def test_the_keys_builder_asks_after_the_fit_and_keeps_the_answer_with_it():
    src = (A / "story_keys.py").read_text()
    assert "stage = self.sheet_stage(place, want, have)" in src and '**({"stage": stage} if stage else {})' in src
    pb = (A / "sets" / "place_build.py").read_text()
    assert pb.index("fit = fit_staged(fit,") < pb.index("fit = fit_square(fit,") < pb.index("fit = fit_apart(fit,")


if __name__ == "__main__":
    for n_, f_ in list(globals().items()):
        if n_.startswith("test_"):
            f_()
    print("ok")


def test_what_lies_on_a_moved_chair_goes_with_it():
    import place_build as PB
    fit = {"stage": {"chair": {"to": "beside:wardrobe", "said": "beside the wardrobe"}}, "things": {
        "chair": {"xy": [0.7, 1.6], "z": 0.0, "yaw_deg": 275.0, "size_m": [0.53, 0.52, 0.93]},
        "bag": {"xy": [0.72, 1.54], "z": 0.42, "yaw_deg": 305.0, "size_m": [0.41, 0.18, 0.21], "held": "on"},
        "clock": {"xy": [-1.09, 3.38], "z": 1.39, "yaw_deg": 0.0, "size_m": [0.4, 0.17, 0.65], "held": "on", "at_wall": "back"},
        "wardrobe": {"xy": [0.37, 3.31], "z": 0.0, "yaw_deg": 0.0, "size_m": [1.31, 0.3, 1.93], "at_wall": "back"}}}
    r = PB.fit_staged(fit, [6.06, 6.92, 2.38])
    c0, c1, b1 = fit["things"]["chair"]["xy"], r["things"]["chair"]["xy"], r["things"]["bag"]["xy"]
    assert c1 != c0 and r["staged"]["chair"]["with"] == ["bag"]
    assert abs((b1[0] - 0.72) - (c1[0] - c0[0])) < 0.002 and abs((b1[1] - 1.54) - (c1[1] - c0[1])) < 0.002
    assert r["things"]["clock"]["xy"] == [-1.09, 3.38]                       # (on the mantel, not on the chair)


def test_a_chair_beside_a_fireplace_stands_on_its_far_side_turned_to_the_hearth_and_the_room():
    import place_build as PB
    fit = {"stage": {"chair": {"to": "beside:fire", "said": "beside the fireplace"}}, "things": {
        "fire": {"xy": [-1.86, 0.48], "z": 0.0, "yaw_deg": 90.0, "size_m": [1.1, 0.44, 1.2], "at_wall": "left",
                 "held": "built"},
        "chair": {"xy": [1.74, 1.4], "z": 0.0, "yaw_deg": 300.0, "size_m": [0.81, 0.71, 1.1]}}}
    t = PB.fit_staged(fit, [4.51, 7.59, 2.6])["things"]["chair"]
    assert t["xy"][1] > 0.48                                 # (the far side from the eye, not between eye and fire)
    assert t["xy"][0] < 0                                    # (by the fire's wall)
    fx, fy = t["facing"]
    to_front = [(-1.86 + 0.22 + 1.0) - t["xy"][0], 0.48 - t["xy"][1]]
    assert fx * to_front[0] + fy * to_front[1] > 0.9 * (to_front[0] ** 2 + to_front[1] ** 2) ** 0.5   # (turned to it)


def test_what_stands_before_the_fire_goes_across_the_room_when_a_seat_is_set_beside_it():
    # 12-10: the sitting room's desk stood at the hearth; the armchair set beside the fire was pushed past it
    import place_build as PB
    fit = {"things": {
        "s1": {"xy": [-2.0, 0.5], "size_m": [1.1, 0.4, 1.1], "facing": [1.0, 0.0], "held": "built", "at_wall": "left"},
        "p2": {"xy": [1.7, 1.4], "size_m": [0.8, 0.7, 1.1], "facing": [0.0, -1.0]},
        "p3": {"xy": [-0.8, 0.8], "size_m": [1.25, 0.68, 0.85], "facing": [1.0, 0.0]},
        "w3": {"xy": [-1.6, -0.4], "size_m": [0.3, 0.4, 0.37], "facing": [0.0, -1.0]}},
        "stage": {"p2": {"to": "beside:s1", "said": "beside the fireplace"}}}
    g = PB.fit_staged(fit, [4.5, 7.6, 2.6])
    assert g["staged"]["p3"]["to"] == "clear:s1"
    assert g["things"]["p3"]["xy"][0] > 1.5 and g["things"]["p3"]["facing"][0] < -0.9
    assert "w3" not in g["staged"]                       # (a scuttle by the hearth stays)
    assert g["things"]["p2"]["xy"][0] < -0.5
