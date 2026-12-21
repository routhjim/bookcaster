"""A place's crowd stands where a still's camera looks (scenes/crowd_marks.py): behind the shot's people and to both
sides of them, never before them, and the builder's spec-only calls lay out no room.

    python tools/tests/test_crowd_in_frame_1221.py
"""
import json
import math
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1]
for p in (T, T / "assets", T / "assets" / "scenes", T / "assets" / "sets", T / "assets" / "places"):
    sys.path.insert(0, str(p))
import crowd_marks as CM  # noqa: E402
import framing as F  # noqa: E402

ROOM = [14.0, 7.4]
# the deck's own twelve, as its builder stood them (12-20)
CROWD = [{"name": f"bystander_{i}", "position": p, "facing": [0.0, -1.0], "asset": a} for i, (p, a) in enumerate([
    ([-2.2, 0.8], "f"), ([3.7, -3.46], "b"), ([-3.0, 0.8], "w"), ([-0.4, -0.8], "f"), ([-6.77, 1.1], "g"),
    ([0.4, -1.4], "w"), ([-3.0, -0.4], "t"), ([-2.2, -1.0], "f"), ([5.1, -3.45], "d"), ([1.2, -1.2], "w"),
    ([-4.2, 0.0], "c"), ([-1.2, -1.0], "f")])]
WIDE = {"position": [2.17, -3.2, 1.6], "target": [2.17, 3.7, 1.1], "focal_mm": 20}
NAMED = [[1.5, 0.0, 1.6], [2.8, 0.2, 1.6], [2.2, -0.6, 1.55]]


def _medium(person):
    s = {"feet_z": 0.0, "eye_z": 1.6, "head_top_z": 1.72, "chin_z": 1.5, "waist_z": 1.0, "eye_xy": person[:2],
         "chest_xy": person[:2], "pelvis_xy": person[:2], "facing": [0.0, -1.0]}
    return F.shot(s, "medium", 50)


def _after(got):
    return {b["name"]: got["move"].get(b["name"], {}).get("position", b["position"]) for b in CROWD
            if b["name"] not in got["hide"]}


def test_a_wide_shot_has_the_crowd_behind_its_people():
    got = CM.marks(F.project, WIDE, "wide", NAMED, CROWD, ROOM)
    near = min(F.project(WIDE, n)[2] for n in NAMED)
    seen = 0
    for name, p in _after(got).items():
        q = F.project(WIDE, [p[0], p[1], CM.HEAD_M])
        if q and 0 <= q[0] <= 1 and 0 <= q[1] <= 1:
            assert q[2] > near, (name, q)                   # nobody of the crowd nearer than the shot's people
            seen += 1
    assert seen >= 8, seen
    for name, m in got["move"].items():
        assert abs(m["position"][0]) <= ROOM[0] / 2 - CM.WALL_M and abs(m["position"][1]) <= ROOM[1] / 2 - CM.WALL_M
        assert all(math.dist(m["position"], n[:2]) >= CM.FROM_NAMED_M for n in NAMED)
    ps = list(_after(got).values())
    assert all(math.dist(a, b) >= CM.APART_M - 1e-6 for i, a in enumerate(ps) for b in ps[i + 1:] if a != b)


def test_a_medium_shot_of_one_person_has_figures_in_its_frame():
    cam = _medium([2.0, -1.0, 1.6])
    before = sum(1 for b in CROWD if CM._seen(F.project, cam, (1152, 640), *b["position"]))
    got = CM.marks(F.project, cam, "medium", [[2.0, -1.0, 1.6]], CROWD, ROOM)
    seen = [p for p in _after(got).values() if CM._seen(F.project, cam, (1152, 640), *p)]
    assert len(seen) >= 3 > before, (before, len(seen))
    me = F.project(cam, [2.0, -1.0, 1.6])
    for p in seen:
        q = F.project(cam, [p[0], p[1], CM.HEAD_M])
        assert q[2] > me[2] and abs(q[0] - me[0]) > 0.05, q               # no nearer, and not hidden by the person


def test_the_figures_face_the_people_they_watch():
    got = CM.marks(F.project, WIDE, "wide", NAMED, CROWD, ROOM)
    cx, cy = sum(n[0] for n in NAMED) / 3, sum(n[1] for n in NAMED) / 3
    for m in got["move"].values():
        d = [cx - m["position"][0], cy - m["position"][1]]
        assert m["facing"][0] * d[0] + m["facing"][1] * d[1] > 0.99 * math.hypot(*d)


def test_a_close_shot_and_a_place_with_no_crowd_move_nobody():
    assert CM.marks(F.project, WIDE, "close", NAMED, CROWD, ROOM)["move"] == {}
    assert CM.marks(F.project, WIDE, "wide", NAMED, [], ROOM) == {"move": {}, "hide": [], "stay": []}


def test_the_engine_says_where_a_figure_can_stand():
    # (the right half of the floor is a hatch: nobody of the crowd is stood on it)
    got = CM.marks(F.project, WIDE, "wide", NAMED, CROWD, ROOM, free=lambda x, y: x < 2.0)
    assert got["move"] and all(m["position"][0] < 2.0 for m in got["move"].values())


def test_one_in_the_cameras_way_with_nowhere_to_go_is_hidden():
    front = [{"name": "bystander_1", "position": [2.17, -1.8], "facing": [0, 1]}]
    got = CM.marks(F.project, WIDE, "wide", NAMED, front, ROOM, free=lambda x, y: False)
    assert got == {"move": {}, "hide": ["bystander_1"], "stay": []}
    got = CM.marks(F.project, WIDE, "wide", NAMED, front, ROOM)
    assert list(got["move"]) == ["bystander_1"] and got["hide"] == []


def test_the_same_still_gives_the_same_crowd():
    a = CM.marks(F.project, WIDE, "wide", NAMED, CROWD, ROOM)
    assert a == CM.marks(F.project, WIDE, "wide", NAMED, list(reversed(CROWD)), ROOM)


def test_figures_of_one_model_do_not_stand_in_a_row():
    order = [b["asset"] for b in CM._mixed(CROWD)]
    assert order[:5] == sorted(set(order), key=order.index)[:5] and len(set(order[:5])) == 5


def test_the_scene_tool_finds_the_sets_crowd(tmp_path):
    import scene as S
    (tmp_path / "spec.json").write_text(json.dumps({
        "fixtures": [{"name": "bench", "asset": "bench_gen_1", "position": [0, 0]}],
        "props": [{"name": "bystander_2", "asset": "bystander_gen_f7_01_tr", "position": [1.0, 2.0], "facing": [1, 0]},
                  {"name": "bystander", "asset": "x", "position": [3.0, 2.0, 0.0]}]}))
    got = S.crowd_of(tmp_path / "spec.json")
    assert [(b["name"], b["position"]) for b in got] == [("bystander_2", [1.0, 2.0]), ("bystander", [3.0, 2.0])]
    assert S.crowd_of(tmp_path / "none.json") == []


def test_a_spec_only_build_lays_out_no_room(tmp_path, monkeypatch):
    import place_build as PB
    monkeypatch.setattr(PB, "build", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a room was laid out")))
    src = tmp_path / "spec.json"
    src.write_text(json.dumps({"kind": "study", "size": "medium", "pieces": [{"id": "p1", "kind": "desk", "look": "a desk"}]}))
    monkeypatch.setattr(sys, "argv", ["place_build.py", str(src), "set_x", "--emit", str(tmp_path / "c.json")])
    assert PB.main() == 0 and json.loads((tmp_path / "c.json").read_text())["pieces"]


if __name__ == "__main__":
    import tempfile

    class MP:
        def __init__(self):
            self.u = []

        def setattr(self, o, n, v):
            self.u.append((o, n, getattr(o, n)))
            setattr(o, n, v)

        def undo(self):
            for o, n, v in reversed(self.u):
                setattr(o, n, v)
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            mp, args = MP(), []
            with tempfile.TemporaryDirectory() as td:
                co = f.__code__.co_varnames[:f.__code__.co_argcount]
                f(*[Path(td) if a == "tmp_path" else mp for a in co])
            mp.undo()
            n += 1
            print("ok", k)
    print(n, "checks pass")
