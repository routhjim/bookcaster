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


def K(box, look):
    import json
    return json.dumps([box, look])


def test_what_the_drawing_has_on_a_dais_stands_on_one_built_of_steps():
    fit = {"things": {
        "p1": T([0.27, 4.87], [1.15, 1.03, 1.9], z=0.633, yaw=175.0, held="floor", at_wall="back",
                facing=[0.09, 1.0], _key=K([0.461, 0.196, 0.576, 0.556], "A high-backed wooden throne, dark oak")),
        "s8": T([0.0, 2.3], [1.655, 0.315, 0.41], _key=K([0.347, 0.601, 0.631, 0.672], "platform, wood, brown; medieval")),
        "s9": T([0.15, 2.67], [0.34, 0.79, 0.29], _key=K([0.461, 0.548, 0.576, 0.607], "platform, wood, brown; medieval")),
        "p7": T([1.26, 2.56], [0.74, 0.74, 0.56], _key=K([0.621, 0.488, 0.742, 0.658], "a small round table of dark oak")),
        "s3": T([-2, 3], [0.3, 0.06, 0.8], z=1.77, held="wall", _key=K([0.05, 0.03, 0.08, 0.33], "window, wood and glass"))}}
    plan = {"materials": {"timber": {}, "stone": {}}, "parts": [
        {"kind": "block", "name": "dais step", "at": [0, 0.9, 0], "size_m": [1.5, 0.2, 0.2], "material": "timber"},
        {"kind": "block", "name": "west wall post", "at": [-3.8, 0, 0], "size_m": [0.25, 0.25, 3.4], "material": "timber"}]}
    f2, plan2, gone = PB.fit_dais(PB.fit_held(fit), plan)
    assert gone == ["s8", "s9"] and "s8" not in f2["things"] and "p7" in f2["things"]
    assert f2["dais"] == {"under": "p1", "high_m": 0.633, "steps": 2, "of": ["s8", "s9"]}
    assert f2["things"]["p1"]["z"] == 0.633                    # (on its top, where the drawing had it)
    blocks = [b for b in plan2["parts"] if b.get("_drawn_dais")]
    assert len(blocks) == 2 and [b["name"] for b in plan2["parts"] if "dais" in b["name"]] == ["dais step 1", "dais step 2"]
    lo, up = blocks
    assert lo["at"][2] == 0.0 and abs(up["at"][2] - 0.317) < 0.002 and abs(up["at"][2] + up["size_m"][2] - 0.633) < 0.002
    for b in blocks:                                           # (the throne's whole footprint is on each)
        assert b["at"][0] - b["size_m"][0] / 2 <= 0.27 - 0.6 and b["at"][0] + b["size_m"][0] / 2 >= 0.27 + 0.6
        assert b["at"][1] + b["size_m"][1] / 2 >= 4.87 + 0.5 and b["material"] == "timber"
    front = lambda b: b["at"][1] - b["size_m"][1] / 2          # noqa: E731  (toward the room: -y from the back wall)
    assert front(lo) < front(up) - 0.25 < 4.87 - 0.5 and lo["size_m"][0] > up["size_m"][0] + 0.5
    assert PB.fit_dais({"things": {k: v for k, v in fit["things"].items() if k not in ("s8", "s9")}}, plan)[2] == []


def test_a_dais_with_nothing_drawn_on_it_stays_as_it_was_made():
    fit = {"things": {"s8": T([0, 2], [2.0, 1.0, 0.3], _key=K([0.3, 0.6, 0.7, 0.7], "stage, wood")),
                      "p2": T([2, 0], [0.5, 0.5, 0.9], _key=K([0.8, 0.5, 0.9, 0.8], "chair"))}}
    f2, plan2, gone = PB.fit_dais(fit, {"parts": []})
    assert gone == [] and f2 is fit and plan2 == {"parts": []}


def test_a_dais_the_drawing_only_speaks_of_is_built_too():
    fit = {"things": {
        "p1": T([0.2, 4.9], [1.1, 1.0, 1.9], z=0.46, held="floor", at_wall="back",
                held_said="FLOOR: it is a chair that stands on the floor (on the low stone platform/step at the back).",
                _key=K([0.36, 0.2, 0.46, 0.5], "A high-backed wooden throne")),
        "p4": T([2.0, 1.0], [1.2, 0.5, 0.6], z=0.3, held="floor", held_said="FLOOR: it stands on the floor.",
                _key=K([0.7, 0.4, 0.9, 0.6], "A heavy oak coffer"))}}
    plan = {"materials": {"timber": {}, "stone": {}}, "parts": []}
    f2, plan2, gone = PB.fit_dais(PB.fit_held(fit), plan)
    assert gone == [] and f2["dais"]["under"] == "p1" and f2["dais"]["steps"] == 2 and f2["things"]["p1"]["z"] == 0.46
    blocks = [b for b in plan2["parts"] if b.get("_drawn_dais")]
    assert len(blocks) == 2 and all(b["material"] == "stone" for b in blocks) and f2["things"]["p4"]["z"] == 0.0
    assert abs(blocks[1]["at"][2] + blocks[1]["size_m"][2] - 0.46) < 0.002


def test_a_fire_of_a_fitted_fireplace_burns_in_it():
    fit = {"things": {"w2": T([-2.185, 1.867], [1.13, 0.49, 1.04], _key=K([0.1, 0.4, 0.3, 0.7], "fireplace; Victorian England")),
                      "p8": T([-2.4, 1.2], [1.2, 0.33, 0.18], _key=K([0.1, 0.7, 0.3, 0.75], "brass fire fender with a plain raised edge")),
                      "p1": T([0, 0], [1.6, 0.8, 0.8], _key=K([0.4, 0.5, 0.6, 0.8], "large writing desk"))}}
    plan = {"parts": [{"kind": "fire", "name": "burning fire", "at": [-2.416, 1.186, 0.15]},
                      {"kind": "fire", "name": "camp fire", "at": [3.0, -3.0, 0.0]},
                      {"kind": "block", "name": "post", "at": [0, 0, 0], "size_m": [0.2, 0.2, 3]}]}
    got = PB.fire_in_hearth(plan, fit)["parts"]
    assert got[0]["at"] == [-2.185, 1.867, 0.1] and abs(got[0]["diameter_m"] - 0.452) < 1e-6
    assert got[1] == plan["parts"][1] and got[2] == plan["parts"][2]       # (a fire far from it: where the plan has it)
    assert PB.fire_in_hearth(plan, {"things": {k: fit["things"][k] for k in ("p1", "p8")}}) is plan


def test_windows_of_a_room_are_one_height_and_size_and_a_curtain_hangs_at_its_window():
    win = lambda xy, z, size, yaw=90.0, **kw: T(xy, size, z=z, yaw=yaw, held="wall",   # noqa: E731
                                                 _key=K([0.8, 0.2, 0.9, 0.5], "window, wood frame, white with glass"), **kw)
    fit = {"things": {
        "s12": win([2.31, 0.51], 0.771, [0.747, 0.09, 1.24], at_wall="right"),
        "s11": win([2.28, 2.99], 0.952, [0.523, 0.15, 1.483], at_wall="right"),
        "sky": win([0.0, 3.6], 2.4, [0.6, 0.1, 0.4], yaw=0.0),                    # (a high light: no part of them)
        "w6": T([2.21, 1.12], [1.04, 0.3, 2.26], _key=K([0.7, 0.1, 0.8, 0.9], "curtain, fabric, burgundy")),
        "l1": T([0.5, 1.9], [0.2, 0.2, 0.45], z=2.13, held="ceiling", _key=K([0.4, 0.1, 0.45, 0.2], "hanging oil lamp, clay")),
        "l2": T([-0.5, 1.9], [0.2, 0.2, 0.38], z=2.30, held="ceiling", _key=K([0.3, 0.1, 0.35, 0.2], "hanging oil lamp, clay")),
        "p1": T([0, 0], [1.6, 0.8, 0.8], _key=K([0.4, 0.5, 0.6, 0.8], "large writing desk"))}}
    r = PB.fit_level(fit)
    t = r["things"]
    assert t["s12"]["z"] == t["s11"]["z"] == 0.862 or abs(t["s12"]["z"] - 0.8615) < 0.002
    assert t["s12"]["size_m"][2] == t["s11"]["size_m"][2] and t["sky"] == fit["things"]["sky"] and t["p1"] == fit["things"]["p1"]
    top = lambda k: t[k]["z"] + t[k]["size_m"][2]                               # noqa: E731
    assert abs(top("l1") - top("l2")) < 0.002 and t["l1"]["size_m"][2] == 0.45 and t["l2"]["size_m"][2] == 0.38
    c = t["w6"]                                                # the curtain: at the nearer window, s12, on its far side
    assert r["levelled"]["w6"]["with"] == "s12" and c["z"] == 0.0 and c["yaw_deg"] == 90.0 and c["at_wall"] == "right"
    assert abs(c["size_m"][2] - (top("s12") + PB.DRAPE_OVER_M)) < 0.002 and c["xy"][1] > 0.51 + t["s12"]["size_m"][0] / 2
    assert c["xy"][0] < 2.31                                   # (on the room's side of the window)
    assert fit["things"]["s12"]["z"] == 0.771


def test_a_doorway_or_window_fitted_off_every_wall_is_moved_into_the_nearest():
    depth = {"room_m": [5.86, 7.55, 2.9], "camera": {}}
    fit = {"things": {
        "s11": T([2.45, 1.271], [0.966, 0.26, 1.732], z=0.243, yaw=95.0, _key=K([0.8, 0.1, 0.93, 0.7], "doorway, wood trim, brown; Victorian")),
        "s10": T([1.102, 3.381], [0.84, 0.165, 1.249], z=0.965, _key=K([0.62, 0.1, 0.72, 0.42], "window, wood frame, brown with glass")),
        "p6": T([0.99, 2.25], [0.53, 0.52, 0.93], _key=K([0.63, 0.43, 0.74, 0.7], "Wooden chair with upholstered seat")),
        "s12": T([2.8, 3.0], [0.11, 0.49, 1.68], yaw=270.0, at_wall="right", _key=K([0.85, 0.2, 0.9, 0.6], "door, wood, dark brown"))}}
    r = PB.flat_on_wall(fit, depth)["things"]
    d = r["s11"]
    assert d["at_wall"] == "right" and d["_on_wall"] and d["xy"][1] == 1.271 and abs(d["xy"][0] - (2.93 - 0.13)) < 0.001
    assert d["size_m"] == [0.966, 0.26, 1.732] and d["facing"] == [-1.0, 0.0] and d["z"] == 0.243      # (its thin way through the wall)
    w = r["s10"]
    assert w["at_wall"] == "back" and w["xy"][0] == 1.102 and abs(w["xy"][1] - (3.775 - 0.0825)) < 0.001 and w["z"] == 0.965
    assert r["p6"] is fit["things"]["p6"] and r["s12"] is fit["things"]["s12"]      # (a chair; a door already at its wall)


def test_a_bench_near_the_dais_is_no_dais():
    fit = {"things": {
        "p1": T([-0.63, 4.42], [0.67, 0.86, 1.49], z=0.46, held="floor",
                held_said="FLOOR: it stands on the floor (on a low stone step/platform of the floor).",
                _key=K([0.362, 0.201, 0.452, 0.492], "A high-backed wooden throne, dark oak")),
        "w8": T([1.46, -0.24], [0.29, 0.62, 0.5], _key=K([0.706, 0.626, 0.786, 0.84], "bench near dais east, wood, brown."))}}
    f2, plan2, gone = PB.fit_dais(PB.fit_held(fit), {"materials": {"stone": {}}, "parts": []})
    assert gone == [] and f2["dais"]["under"] == "p1" and "w8" in f2["things"] and f2["things"]["p1"]["z"] == 0.46
    assert len([b for b in plan2["parts"] if b.get("_drawn_dais")]) == 2


def test_a_doorway_far_in_from_its_wall_keeps_its_place_for_a_wall_of_its_own():
    depth = {"room_m": [5.86, 7.55, 2.9], "camera": {}}
    fit = {"things": {
        "s11": T([1.659, 1.271], [0.966, 0.26, 1.732], yaw=95.0, _key=K([0.8, 0.1, 0.93, 0.7], "doorway, wood trim, brown; Victorian")),
        "s9": T([2.6, 0.5], [0.9, 0.2, 1.9], yaw=95.0, _key=K([0.9, 0.1, 0.99, 0.8], "doorway, wood trim")),
        "s10": T([1.102, 2.6], [0.84, 0.165, 1.249], z=0.965, _key=K([0.62, 0.1, 0.72, 0.42], "window, wood frame"))}}
    r = PB.flat_on_wall(fit, depth)["things"]
    d = r["s11"]
    assert d["xy"] == [1.659, 1.271] and d["at_wall"] == "right" and abs(d["_inset_m"] - 1.271) < 0.001 and d["facing"] == [-1.0, 0.0]
    assert "_inset_m" not in r["s9"] and abs(r["s9"]["xy"][0] - (2.93 - 0.1)) < 0.001       # (0.33 m in: its wall's own)
    assert "_inset_m" not in r["s10"] and r["s10"]["at_wall"] == "back"                     # (a window: the room's wall)


def test_a_thing_built_into_a_wall_stands_in_it_square_to_it():
    fit = {"things": {
        "w2": T([-2.185, 1.867], [1.129, 0.486, 1.041], z=0.234, yaw=45.0, held="built", at_wall="left",
                _key=K([0.0, 0.25, 0.27, 0.8], "fireplace; Victorian England")),
        "p1": T([-1.27, 1.53], [1.6, 0.8, 0.85], _key=K([0.22, 0.47, 0.47, 0.83], "large dark mahogany writing desk")),
        "p3": T([-0.5, 3.6], [1.27, 0.39, 1.68], z=0.7, held="floor", at_wall="back", _key=K([0.27, 0.1, 0.43, 0.47], "bookcase"))}}
    r = PB.fit_held(fit, [5.58, 7.83, 2.9])
    f = r["things"]["w2"]
    assert f["z"] == 0.0 and f["at_wall"] == "left" and f["yaw_deg"] in (90.0, 270.0) and f["facing"] == [1.0, 0.0]
    assert abs(f["xy"][0] - (-2.79 + 0.243)) < 0.001 and f["xy"][1] == 1.867          # (its back in the wall)
    assert r["set_down"]["w2"]["into"] == "west" and r["things"]["p3"]["xy"] == [-0.5, 3.6] and r["things"]["p3"]["z"] == 0.0
    moved = PB.fit_apart(r, [5.58, 7.83, 2.9])
    assert moved["things"]["w2"]["xy"] == f["xy"]                                      # (and nothing pushes it from there)
    assert PB.fit_held(fit)["things"]["w2"]["yaw_deg"] == 45.0                          # (no room known: only set down)


def test_built_is_one_of_the_answers():
    import concept as CO
    import tempfile
    from pathlib import Path as P_
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        pic = P_(td) / "s.png"
        Image.new("RGB", (32, 24), (50, 50, 50)).save(pic)
        got = CO.held_by(pic, [{"id": "w2", "name": "fireplace", "box": [0, 0.2, 0.3, 0.8]}],
                         lambda jobs: {"held": {"w2": "BUILT: it is part of the left wall and reaches the floor."}})
    assert got["w2"]["held"] == "built" and "BUILT:" in CO.HELD_ASK and CO.HELD_REV == 2


def test_built_into_a_wall_is_for_shallow_things_and_not_for_a_doorway_in_a_wall_of_its_own():
    room = [6.06, 6.92, 2.4]
    fit = {"things": {
        "p1": T([-1.85, 2.33], [1.66, 2.03, 1.39], yaw=25.0, held="built", at_wall="left", _key=K([0.03, 0.3, 0.41, 0.8], "Wooden bed frame")),
        "s11": T([0.97, 0.48], [0.83, 0.22, 1.79], yaw=270.0, held="built", at_wall="right", _on_wall=True, _inset_m=2.058,
                 _key=K([0.8, 0.05, 0.94, 0.72], "doorway, wood trim")),
        "w1": T([-1.1, 3.0], [1.73, 0.41, 1.18], z=0.2, yaw=20.0, held="built", at_wall="back", _key=K([0.22, 0.3, 0.44, 0.55], "fireplace, stone"))}}
    r = PB.fit_held(fit, room)["things"]
    assert r["p1"]["yaw_deg"] == 25.0 and r["p1"]["xy"] == [-1.85, 2.33]          # (a bed is no part of its wall)
    assert r["s11"]["xy"] == [0.97, 0.48]                                          # (it stays for its own wall)
    assert r["w1"]["z"] == 0.0 and r["w1"]["yaw_deg"] in (0.0, 180.0) and abs(r["w1"]["xy"][1] - (3.46 - 0.205)) < 0.001


def test_large_furniture_at_a_wall_stands_square_to_it_and_clear_of_what_is_built_there():
    room = [6.06, 6.92, 2.4]
    fit = {"things": {
        "p1": T([-1.85, 2.33], [1.66, 2.03, 1.39], yaw=25.0, at_wall="left", _key=K([0.03, 0.3, 0.41, 0.8], "Wooden bed frame")),
        "w1": T([-1.12, 3.255], [0.41, 1.73, 1.18], yaw=90.0, at_wall="back", flat=True, _on_wall=True, held="built",
                _key=K([0.22, 0.3, 0.44, 0.55], "fireplace, stone, grey")),
        "p6": T([2.6, 2.2], [0.53, 0.52, 0.93], yaw=300.0, at_wall="right", _key=K([0.63, 0.43, 0.74, 0.7], "Wooden chair")),
        "s10": T([1.1, 3.35], [1.1, 0.2, 1.4], z=0.85, yaw=3.0, at_wall="back", _on_wall=True, held="wall",
                 _key=K([0.62, 0.1, 0.72, 0.42], "window, wood frame"))}}
    r = PB.fit_square(fit, room)
    b = r["things"]["p1"]
    # (squared the nearer way, to 0, as its drawing has it: its head to the back wall; fit_apart then slides it
    # along its wall out of the fireplace. The other way round it lay across the hearth: the user, 12-08)
    assert b["yaw_deg"] == 0.0 and abs(b["xy"][0] - (-3.03 + 0.83)) < 0.001 and b["xy"][1] == 2.33
    assert r["things"]["p6"] is fit["things"]["p6"] and r["things"]["s10"] is fit["things"]["s10"]      # (a chair; a window)
    assert r["things"]["w1"] is fit["things"]["w1"] and set(r["squared"]) == {"p1"}
    a = PB.fit_apart(r, room)["things"]
    assert a["w1"]["xy"] == [-1.12, 3.255]                                   # (the fireplace stays in its wall)
    assert a["p1"]["xy"][0] == b["xy"][0] and a["p1"]["xy"][1] < b["xy"][1]   # (out of the fireplace: along its wall)
    assert PB._fit_into(PB._fit_rect(a["p1"]), PB._fit_rect(a["w1"]))[0] <= PB.APART_TOL_M + 1e-6
    lone = PB.fit_square({"things": {"p1": fit["things"]["p1"]}}, room)["things"]["p1"]
    assert lone["yaw_deg"] == 0.0                                            # (with nothing in its way: the nearer)
    into = PB._fit_into(PB._fit_rect(a["p1"]), PB._fit_rect(a["w1"]))[0]
    assert into <= PB.APART_TOL_M + 1e-6
    assert PB.fit_square({"things": {"p6": fit["things"]["p6"]}}, room) == {"things": {"p6": fit["things"]["p6"]}}
