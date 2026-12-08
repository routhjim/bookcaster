"""On a seat with no arm rests a figure's hands rest in its lap (12-08: on a bed's edge the armchair's stance held
both arms out over the air, and the quarters' keys drew a woman sitting with her arms spread, 71 "arms" faults)."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "assets" / "img3d" / "cast_char.py"


def _fn():
    # (the figure builder loads the shape models on import: the one function is read out of its source)
    tree = ast.parse(SRC.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "seat_stance")
    ns = {}
    exec(compile(ast.Module([node], []), str(SRC), "exec"), ns)
    return ns["seat_stance"]


def test_no_arm_rests_hands_in_lap():
    f = _fn()
    bp, lap = f(False, {"seat_z_m": 0.45})                       # a bed's edge, a bench, a stool
    assert lap and bp["pose"] == "seated" and "arm_z_m" not in bp["params"]
    bp, lap = f(False, {"seat_z_m": 0.45, "arm_z_m": 0.65, "inner_x_m": [-0.3, 0.3]})   # an armchair
    assert not lap and bp["pose"] == "sit_armchair_relaxed"
    bp, lap = f(True, {"seat_z_m": 0.45, "arm_z_m": 0.65})       # a dress sits upright in any seat, as before
    assert lap and bp["params"]["knee_spread_m"] == 0.03


def test_on_a_high_seat_the_thighs_lie_on_it_and_the_feet_hang():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_work_pose_1117 import PO, humanoid
    P, par = humanoid()
    def sit(z):
        return PO.pose_skel(PO.Skel.from_joints(P, par), "seated", {"seat_z_m": z, "thigh_clearance_m": 0.10})
    low, high = sit(0.45), sit(0.75)
    for side in ("l", "r"):
        # a chair: the feet on the floor, as before
        assert abs(low.pos[f"foot_{side}"][2] - P[f"foot_{side}"][2]) < 3.0
        # a high bunk: the knee no more than 6 cm under the hip, over the seat's top; the foot hangs
        assert high.pos[f"calf_{side}"][2] >= 75.0 + 10.0 - PO.SEAT_THIGH_DROP_CM - 0.5
        assert high.pos[f"calf_{side}"][2] > 75.0
        assert high.pos[f"foot_{side}"][2] > P[f"foot_{side}"][2] + 5.0


def test_hanging_feet_pass_the_seat_check_lifted_feet_do_not():
    import sys
    sys.path.insert(0, str(SRC.parents[1] / "scenes"))
    import seating as SE
    seat = {"pos": [0.0, 0.0], "rot": 0.0, "front": [0.0, -1.0],
            "box": {"seat_z_m": 0.69, "front_y_m": -0.65, "back_y_m": -0.15, "inner_x_m": [-1.0, 1.0]}}
    fitd = SE.fit(None)
    hy = seat["box"]["back_y_m"] - fitd["hip_back_m"]
    def m(knee_z, feet):
        return {"feet_above_floor_m": feet, "joints": {"thigh_l": [0.09, hy, 0.79], "thigh_r": [-0.09, hy, 0.79],
                                                       "calf_l": [0.1, hy - 0.4, knee_z], "calf_r": [-0.1, hy - 0.4, knee_z]}}
    assert not [w for w in SE.check(m(0.74, 0.25), seat, fitd, 0.0)["why"] if "feet" in w]     # they hang
    assert [w for w in SE.check(m(0.95, 0.25), seat, fitd, 0.0)["why"] if "feet" in w]         # knees drawn up
    assert [w for w in SE.check(m(0.74, -0.10), seat, fitd, 0.0)["why"] if "feet" in w]        # under the floor
