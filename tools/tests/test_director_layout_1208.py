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
