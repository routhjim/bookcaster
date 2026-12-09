"""12-08: people in a bed's mattress. A cot whose model ran along its x was read as a bed wider than long and the
child lay across it, her legs in the bed beside it (characters/liebox.py measure); a bed with its head at -y laid
its people head to the foot (scenes/lying.py frame); a woman sat 0.34 m in from a bed's mattress edge, her knees
over the bed's frame and her legs down through it (scenes/seating.py hip_y, places/generate.py edge_seats); a man
sat on a cot's edge through the child lying in its middle (lying.plan sat); and nothing said so (bodies_inside)."""
import json
import math
import sys
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A / "characters"), str(A / "places"), str(A / "scenes"), str(A)]

import liebox as LB  # noqa: E402
import lying  # noqa: E402
import seating  # noqa: E402
import generate as G  # noqa: E402


def _bed(hx, hy, top=0.5, board=None):
    """a mattress hx by hy (half sizes) at top; board: (axis, sign): a head board beyond that end"""
    gx, gy = np.arange(-hx, hx + 0.001, 0.02), np.arange(-hy, hy + 0.001, 0.02)
    xx, yy = np.meshgrid(gx, gy)
    P = [np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, top)], 1)]
    if board:
        ax, sg = board
        g = gy if ax == 0 else gx
        e = np.full(g.size, sg * ((hx if ax == 0 else hy) + 0.04))
        for z in (top + 0.2, top + 0.4):
            P.append(np.stack([e, g, np.full(g.size, z)] if ax == 0 else [g, e, np.full(g.size, z)], 1))
    return np.concatenate(P).astype(np.float32)


def test_a_bed_along_its_models_x_is_measured_along_it():
    box = LB.measure(_bed(0.65, 0.33, board=(0, -1)))             # 1.3 m along x, its head board at -x
    assert box.get("turn_deg") == 90 and box["length_m"] > 1.2 > 0.8 > box["width_m"]
    assert box["front_asset"] == [1.0, 0.0]                       # the foot's way, in the model's frame: +x
    straight = LB.measure(_bed(0.33, 0.65, board=(1, 1)))
    assert "turn_deg" not in straight and straight["front_asset"] == [0.0, -1.0] and straight["length_m"] > 1.2


def _sup(head="+y", turned=False, x=(-0.33, 0.33), y=(-0.64, 0.64)):
    s = {"posture": "lying", "box": {"top_z_m": 0.5, "x_m": list(x), "y_m": list(y)}, "head": head,
         "front_asset": [0.0, -1.0] if head == "+y" else [0.0, 1.0]}
    if turned:
        s.update(turn_deg=90, front_asset=[1.0, 0.0] if head == "+y" else [-1.0, 0.0])
    return s


def test_the_head_lies_at_the_beds_head_end():
    for head, turned, want in (("+y", False, (0, 1)), ("-y", False, (0, -1)), ("+y", True, (-1, 0)), ("-y", True, (1, 0))):
        sup = _sup(head, turned)
        fr = lying.frame([2.0, 3.0], sup["front_asset"], sup)     # (the bed stands as its model does)
        hd = [fr["head_xy"][0] - 2.0, fr["head_xy"][1] - 3.0]
        ft = [fr["foot_xy"][0] - 2.0, fr["foot_xy"][1] - 3.0]
        assert hd[0] * want[0] + hd[1] * want[1] > 0.4, (head, turned, hd)
        assert ft[0] * want[0] + ft[1] * want[1] < -0.6, (head, turned, ft)
        assert fr["facing"] == sup["front_asset"]                 # head to foot


def test_a_turned_beds_edges_face_its_long_sides():
    rec = {"size_m": [1.32, 0.70, 0.56], "supports": [dict(_sup("+y", True), cover_z_m=0.5)]}
    es = G.edge_seats(rec)
    assert es["seat"]["front_asset"] == [0.0, -1.0] and es["seat_other"]["front_asset"] == [0.0, 1.0]
    assert es["seat"]["rim_y_m"] == -0.35 and es["seat"]["front_y_m"] == -0.33
    rec.update(es)                                                # measured again: its own edges are read again
    rec["supports"][0]["box"]["x_m"] = [-0.30, 0.30]
    assert G.edge_seats(rec)["seat"]["front_y_m"] == -0.30
    assert G.edge_seats(dict(rec, seat={"source": "scenes/seatbox.py"})) == {}


def test_on_a_beds_edge_the_knees_are_over_its_side():
    edge = {"seat_z_m": 0.69, "front_y_m": -0.65, "back_y_m": -0.15, "rim_y_m": -0.75, "edge": True}
    fit = seating.fit(None)
    assert abs(seating.hip_y(edge, fit) - (-0.45)) < 1e-6         # 0.30 m in from the bed's side
    assert abs(seating.hip_y(edge, fit, 0.6) - (-0.52)) < 1e-6    # a child: never nearer the mattress's edge than 0.13
    chair = {"seat_z_m": 0.45, "front_y_m": -0.25, "back_y_m": 0.2}
    assert abs(seating.hip_y(chair, fit) - (0.2 - seating.HIP_BACK_M)) < 1e-6


def test_a_body_in_the_mattress_is_said():
    sup = _sup("+y", False, x=(-0.65, 0.65), y=(-1.07, 1.07))
    sup["box"]["top_z_m"] = 0.69
    beds = {"bed": {"sup": sup, "frame": lying.frame([0.0, 0.0], [0.0, -1.0], sup)}}
    sitter = {"thigh_l": [-0.4, 0.1, 0.79], "calf_l": [-0.5, 0.1, 0.47], "foot_l": [-0.8, 0.1, 0.08]}
    lier = {"thigh_l": [0.2, 0.0, 0.79], "calf_l": [0.2, -0.4, 0.78], "head": [0.2, 0.9, 0.8]}
    got = lying.bodies_inside(beds, {"c": {"measured": {"joints": sitter}}, "b": {"measured": {"joints": lier}}})
    assert got == ["c's knees are in the bed, 0.22 m under its top"]


def test_who_lies_in_a_bed_sat_on_leaves_that_edge(tmp_path):
    lib = tmp_path
    sup = _sup("+y", False)
    for d, rec in (("set/s", None), ("prop/cot", {"supports": [sup]}),
                   ("character/kid_lying_cot", {"id": "kid_lying_cot", "body_pose": {"pose": "stand", "params": {}},
                                                "lie": {"head_m": [0.0, 0.0, 0.0]}})):
        (lib / d).mkdir(parents=True)
        if rec:
            (lib / d / ("asset.json" if d.startswith("prop") else "character.json")).write_text(json.dumps(rec))
    (lib / "set/s/spec.json").write_text(json.dumps({"fixtures": [{"name": "cot", "asset": "cot", "position": [0, 0],
                                                                 "facing": [0, -1]}]}))
    def lay(sat):
        spec = {"set": "s", "characters": {"a": {"lying_from": "kid", "bed": "cot", "position": [0, 0], "scale": 0.6}}}
        lying.plan(spec, lib, sat)
        return spec["characters"]["a"]["position"][0]
    assert abs(lay(None)) < 1e-6
    assert lay({"cot": [[-1.0, 0.0]]}) > 0.1 and lay({"cot": [[1.0, 0.0]]}) < -0.1      # away from the sitter's side
    assert abs(lay({"cot": [[1.0, 0.0], [-1.0, 0.0]]})) < 1e-6


def test_what_the_engine_found_a_body_pass_through_is_said():
    subs = {"c": {"measured": {"crossings": {"lines": 12, "floor": True, "through": [
                {"thing": "bed", "bone": "thigh_l-calf_l", "at": [0, 0, 0.6]},
                {"thing": "bed", "bone": "calf_r-foot_r", "at": [0, 0, 0.3]},
                {"thing": "single_bed", "bone": "lowerarm_l-hand_l", "at": [0, 0, 0.5]}]}}},
            "b": {"measured": {"crossings": {"lines": 12, "floor": True, "through": []}}},
            "a": {"measured": {}}}
    assert lying.bodies_through(subs) == ["c's shins and thighs pass through the bed",
                                          "c's forearms pass through the single bed"]
    deaf = {"b": {"measured": {"crossings": {"lines": 12, "floor": False, "through": []}}}}
    assert "answered no trace" in lying.bodies_through(deaf)[0]
    broke = {"b": {"measured": {"crossings": {"error": "Traceback...\nTypeError: bad call"}}}}
    assert "failed (TypeError: bad call)" in lying.bodies_through(broke)[0]


def test_the_engine_traces_every_limb_against_the_sets_meshes():
    src = (A / "scenes" / "ue" / "scene_job.py").read_text()
    assert "line_trace_single(world, p, q, unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, True, ignore" in src   # triangles
    assert src.count('["crossings"] = crossings(body, set_pieces()[1])') == 2        # measured, and measured again


def test_a_seat_that_stands_off_the_floor_is_that_much_higher():
    import tempfile
    from pathlib import Path
    import seating
    with tempfile.TemporaryDirectory() as td:
        lib, sd = Path(td) / "lib", Path(td) / "set"
        (lib / "prop" / "throne").mkdir(parents=True)
        sd.mkdir()
        (lib / "prop" / "throne" / "asset.json").write_text(json.dumps({"seat": {
            "seat_z_m": 0.544, "arm_z_m": 0.889, "front_y_m": -0.4, "back_y_m": 0.4, "inner_x_m": [-0.45, 0.45]}}))
        for z in (0.0, 0.633):
            (sd / "spec.json").write_text(json.dumps({"fixtures": [
                {"asset": "throne", "name": "chair_p1", "position": [0.0, 4.0, z], "facing": [0, -1]}]}))
            s = seating.seats(lib, sd)["chair_p1"]
            assert abs(s["box"]["seat_z_m"] - (0.544 + z)) < 1e-6 and abs(s["box"]["arm_z_m"] - (0.889 + z)) < 1e-6
            assert seating.own_box(s)["seat_z_m"] == 0.544          # (its figure's seated form: the mesh's own)
            c = seating.place({"scale": 1.0}, s, seating.fit(None))
            assert abs(c["body_pose"]["params"]["seat_z_m"] - (0.544 + z)) < 1e-6


def test_who_stands_through_a_thing_steps_clear_of_it():
    import speakers as SP
    SP.SOLIDS[:] = [[0.3, 2.7, 0.5, 0.15, 0.3, 0.0, -1.0]]        # (a low beam on the floor, as its box)
    room = [8.0, 12.0, 4.0]
    spec = {"characters": {"a": {"position": [0.25, 2.83]}, "b": {"position": [-1.0, 2.4]},
                           "c": {"position": [0.3, 5.1], "_seat": {"name": "chair_p1"}}}}
    thr = lambda bone, at: {"measured": {"crossings": {"lines": 12, "floor": True, "through": [   # noqa: E731
        {"thing": "beam", "bone": bone, "at": at}]}}}
    subj = {"a": thr("calf_l-foot_l", [0.21, 2.75, 0.2]), "b": {"measured": {"crossings": {"through": []}}},
            "c": thr("neck_01-pelvis", [0.3, 5.1, 1.0])}
    got = SP.stand_clear(spec, subj, room, {})
    assert set(got) == {"a"}                                   # (who sits is placed by their seat; b is clear)
    q = got["a"]
    assert 0.2 <= math.dist(q, [0.25, 2.83]) <= 0.75 and not SP.inside_solid([q[0], q[1], 0.3])
    assert math.dist(q, [0.21, 2.75]) > math.dist([0.25, 2.83], [0.21, 2.75])     # farther from where it was met
    assert math.dist(q, [-1.0, 2.4]) >= SP.STEP_APART_M
    assert SP.stand_clear(spec, subj, room, {"a": SP.STEP_CLEAR_TIMES}) == {}     # ... and not for ever
    subj["a"] = thr("lowerarm_l-hand_l", [0.3, 2.9, 1.0])       # a hand on a table moves nobody
    assert SP.stand_clear(spec, subj, room, {}) == {}
    SP.SOLIDS[:] = []


def test_a_beds_edge_with_no_floor_for_the_legs_is_no_seat():
    import tempfile
    from pathlib import Path
    import seating
    edge = lambda fa: {"edge": True, "seat_z_m": 0.5, "front_y_m": -0.35, "back_y_m": 0.0, "rim_y_m": -0.35,  # noqa: E731
                       "inner_x_m": [-0.6, 0.6], "places": [-0.3, 0.3], "front_asset": fa}
    with tempfile.TemporaryDirectory() as td:
        lib, sd = Path(td) / "lib", Path(td) / "set"
        for n, aj in (("cot", {"size_m": [1.3, 0.7, 0.55], "seat": edge([0.0, -1.0]), "seat_other": edge([0.0, 1.0])}),
                      ("bunk", {"size_m": [1.5, 2.3, 0.55]})):
            (lib / "prop" / n).mkdir(parents=True)
            (lib / "prop" / n / "asset.json").write_text(json.dumps(aj))
        sd.mkdir()

        def seats(cot_y, bunk=True):
            (sd / "spec.json").write_text(json.dumps({"size_m": [4.0, 6.0, 3.0], "fixtures": [
                {"asset": "cot", "name": "cot", "position": [0.0, cot_y], "facing": [0, -1]}] + ([
                    {"asset": "bunk", "name": "bunk", "position": [0.0, cot_y - 0.35 - 1.15], "facing": [0, -1]}]
                    if bunk else [])}))
            return seating.seats(lib, sd)["cot"]
        s = seats(0.0, bunk=False)                              # free on both sides: the side that faces the room
        assert not s.get("no_leg_room") and s["box"]["places"] == [-0.3, 0.3]
        s = seats(0.0)                                          # a bunk against its near side: the other side
        assert not s.get("no_leg_room") and s["front"][1] > 0.9
        s = seats(2.6)                                          # ... and the wall behind it: no place to sit
        assert s.get("no_leg_room") and not seating.fits(s, seating.fit(None))


def test_a_thick_mattress_is_no_tier_above_a_lower_one():
    import liebox as LB
    r = np.random.default_rng(2)

    def bed(levels):
        sheets = [np.stack([r.uniform(-0.7, 0.7, 4000), r.uniform(-0.95, 0.95, 4000), np.full(4000, z)], 1) for z in levels]
        legs = np.stack([r.uniform(-0.7, 0.7, 300), r.uniform(-0.95, 0.95, 300), r.uniform(0.0, max(levels), 300)], 1)
        return np.concatenate(sheets + [legs])
    assert len(LB.tiers(bed([0.41, 0.79]))) == 1             # (a base and the top of thick bedding 0.38 m over it)
    assert len(LB.tiers(bed([0.47, 1.01]))) == 2             # (a bunk: 0.54 m between its tiers)
    assert len(LB.tiers(bed([0.35, 1.31]))) == 2


def test_a_backless_bench_faces_the_side_with_floor_for_the_legs():
    import tempfile
    from pathlib import Path
    import seating
    seat = {"seat_z_m": 0.52, "front_y_m": -0.18, "back_y_m": 0.22, "inner_x_m": [-0.6, 0.6], "arm_z_m": None,
            "places": [-0.3, 0.3], "front_asset": [0.0, -1.0]}
    with tempfile.TemporaryDirectory() as td:
        lib, sd = Path(td) / "lib", Path(td) / "set"
        for n, aj in (("bench", {"size_m": [1.2, 0.44, 0.52], "seat": seat}),
                      ("settle", {"size_m": [1.2, 0.44, 1.1], "seat": seat})):
            (lib / "prop" / n).mkdir(parents=True)
            (lib / "prop" / n / "asset.json").write_text(json.dumps(aj))
        sd.mkdir()

        def front(asset, x, facing):
            (sd / "spec.json").write_text(json.dumps({"size_m": [4.0, 6.0, 3.0], "fixtures": [
                {"asset": asset, "name": "s", "position": [x, 0.0], "facing": facing}]}))
            return [round(v, 2) for v in seating.seats(lib, sd)["s"]["front"]]
        assert front("bench", -1.75, [-1.0, 0.0]) == [1.0, 0.0]      # (made front to the wall it stands at: turned round)
        assert front("bench", 0.0, [-1.0, 0.0]) == [-1.0, 0.0]       # (floor on both sides: as it was made)
        assert front("settle", -1.75, [-1.0, 0.0]) == [-1.0, 0.0]    # (a seat with a back has its own front)


def test_the_covers_of_the_bed_someone_lies_in_are_not_a_body_through_the_bed():
    import lying
    subs = {"b": {"measured": {"crossings": {"lines": 12, "floor": True, "through": [
        {"thing": "bed", "bone": "neck_01-pelvis", "at": [-2.2, 2.56, 0.74]}]}}},
        "a": {"measured": {"crossings": {"lines": 12, "floor": True, "through": [
            {"thing": "bed", "bone": "thigh_l-calf_l", "at": [-1.9, 2.0, 0.74]}]}}}}
    beds = {"bed": {"sup": {"box": {"top_z_m": 0.673}}}}
    assert lying.bodies_through(subs) == ["a's thighs pass through the bed", "b's trunk pass through the bed"] or \
        len(lying.bodies_through(subs)) == 2
    out = lying.bodies_through(subs, {"b": "bed"}, beds)
    assert len(out) == 1 and out[0].startswith("a's")                 # (who stands in it is still through it)
    subs["b"]["measured"]["crossings"]["through"][0]["at"][2] = 0.40  # (under the lying surface: in the bed)
    assert len(lying.bodies_through(subs, {"b": "bed"}, beds)) == 2
