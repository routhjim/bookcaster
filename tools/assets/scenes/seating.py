"""Seating: a seated person is placed from the chair's own geometry and checked from the engine's facts (stdlib).

A character in a scene spec with a sitting pose ("sit..." / "seated") and "seat": "<set item name>" (or "seat":
true: the set's nearest seat to its "position") gets, before staging (with "seated_from": "<base id>" in place of
"id", the library's "<base>_seated_*" stance settled for that seat is chosen: seated_variant; params "hands": "lap"
adds the character tools' hands-in-lap steps for the seat's height),
  position  the hip point on the seat: centred between the arms (or on the nearest of a sofa's places), at the
            seat's depth with the hips a hip's depth in front of the back,
  facing    the seat's real front (its library "seat" block, scenes/seatbox.py: the front found from the mesh, so a
            mesh that breaks "front -Y" still seats the sitter facing out of it),
  params    seat_z_m (the cushion), arm_z_m / arm_x_m (the arm rests, forearms along them).
After the engine has posed and measured the person, check() reads their joints: both hip joints between the
arms' inner faces with room for hips and dress, above the cushion, in front of the back, behind the knees' front
edge, the feet on the floor. A failure is re-placed (place() again with the measured error taken off), never
redrawn; a seat narrower than the person's hips and dress is refused and the next free seat that fits is used.

Per-person allowances (character.json "seat_fit", else the defaults): hip_half_m (half the hips and dress across
the seat, from the hip joint line's centre), hip_back_m (hip joint to the seat back when sitting back).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HIP_HALF_M = 0.20        # half the width a seated adult's hips and clothes take (dress: settle allowance included)
HIP_BACK_M = 0.16        # hip joint to the chair back when sitting back against it
TOL_M = 0.03             # how far clothes may press into an arm or the back
FEET_TOL_M = 0.03
EDGE_HIP_IN_M = 0.30          # on a bed's edge an adult's hips are this far in from the bed's side (the knees 0.12 m beyond it)
EDGE_HIP_MIN_M = 0.13         # ... and never nearer the mattress's edge than this (check: "off the front edge")
KNEE_AT_SEAT_M = 0.12         # knees no higher than this over the seat lie on it: feet that hang under them are right
KNEE_CLEAR_M = 0.06           # a knee is this far beyond the seat's front edge, so the shin under it hangs clear of it
HIP_FRONT_M = 0.12            # the hips are never nearer the seat's front edge than this (check: "off the front edge")
KNEE_MOVE_MOST_M = 0.20       # a knee short of the edge by more than this is not mended by sitting further forward
SEAT_WORDS = ("chair", "sofa", "settee", "stool", "bench", "seat")


def _rot(v, deg):
    a = math.radians(deg)
    return [v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)]


def _ang(v):
    return math.degrees(math.atan2(v[1], v[0]))


CRADLE_LONG_M = 1.2         # a lying top shorter than this is a baby's (a cradle, a manger): nobody sits on it


def not_a_seat(aj: dict) -> bool:
    """A thing nobody sits on, though its shape has a top a person could sit on: what a baby is laid in. (Given a
    seat on it, a boy was staged sitting in the manger on top of the baby, 12-01.)"""
    if aj.get("piece_kind") == "cradle" or "cradle" in (aj.get("tags") or []):
        return True
    for s in aj.get("supports") or []:
        b = (s or {}).get("box") or {}
        if s.get("posture") == "lying" and b.get("y_m") and b.get("x_m"):
            if max(abs(b["y_m"][1] - b["y_m"][0]), abs(b["x_m"][1] - b["x_m"][0])) < CRADLE_LONG_M:
                return True
    return False


LEG_ROOM_M = 0.40          # the floor in front of a bed's edge that a sitter's legs take
LEG_BLOCK_M = 0.12         # ... and how far another thing may stand into it
LEG_HALF_M = 0.20          # half the width of one sitter's legs


def _into(A, B) -> float:
    """How far two turned rectangles (centre, [axis x, axis y], [half x, half y]) stand into each other: 0 apart."""
    (ca, ax, ha), (cb, bx, hb) = A, B
    d = (cb[0] - ca[0], cb[1] - ca[1])
    best = None
    for u in list(ax) + list(bx):
        ra = sum(abs(u[0] * ax[i][0] + u[1] * ax[i][1]) * ha[i] for i in (0, 1))
        rb = sum(abs(u[0] * bx[i][0] + u[1] * bx[i][1]) * hb[i] for i in (0, 1))
        p = ra + rb - abs(d[0] * u[0] + d[1] * u[1])
        if p <= 0:
            return 0.0
        best = p if best is None else min(best, p)
    return best or 0.0


BACKLESS_M = 0.12          # a seat whose mesh stands no higher than this over its seat has no back


def backless(aj: dict, sb: dict) -> bool:
    sz = aj.get("size_m") or []
    return len(sz) >= 3 and not sb.get("arm_z_m") and not sb.get("edge") \
        and float(sz[2]) - float(sb.get("seat_z_m") or 0.0) <= BACKLESS_M


def leg_room(pos, rot: float, sb: dict, others: list, room=None, x: float | None = None) -> float:
    """How far the nearest other standing thing is into the floor a sitter's legs take in front of this seat block
    (seat frame: front -y; x: at that place along it, else its whole width): 0 when it is free."""
    lo, hi = sb["inner_x_m"]
    mid, half = ((lo + hi) / 2, max(0.05, (hi - lo) / 2 - 0.05)) if x is None else (x, LEG_HALF_M)
    c = _rot([mid, sb["front_y_m"] - 0.03 - LEG_ROOM_M / 2], rot)
    zone = ([pos[0] + c[0], pos[1] + c[1]], [_rot([1.0, 0.0], rot), _rot([0.0, 1.0], rot)], [half, LEG_ROOM_M / 2])
    if room and (abs(zone[0][0]) > room[0] / 2 - LEG_ROOM_M / 2 or abs(zone[0][1]) > room[1] / 2 - LEG_ROOM_M / 2):
        return LEG_ROOM_M                                   # (a wall stands there)
    return max([_into(zone, o) for o in others] or [0.0])


def standing(library: Path, spec: dict, built: dict) -> dict:
    """{item name: its footprint as a turned rectangle} for what stands on the set's floor taller than a step."""
    out = {}
    for kind in ("fixtures", "props"):
        for f in spec.get(kind, []):
            if f.get("outside") or "row" in f or f.get("hang") or f.get("surface") or not f.get("position"):
                continue
            p = next((q for q in (library / c / f["asset"] / "asset.json" for c in ("prop", "set")) if q.exists()), None)
            sz = (json.loads(p.read_text()).get("size_m") if p else None) or []
            if len(sz) < 3 or sz[2] < 0.15:
                continue
            yaw = -built[f["name"]] if f["name"] in built else _ang(f.get("facing", [0, -1])) + 90.0
            out[f["name"]] = (f["position"][:2], [_rot([1.0, 0.0], yaw), _rot([0.0, 1.0], yaw)], [sz[0] / 2, sz[1] / 2])
    return out


def seats(library: Path, set_dir: Path) -> dict:
    """{item name: {"pos": [x, y], "front": [dx, dy] (world), "box": seat block, "to_world": (deg, [x, y])}} for the
    set's items whose library record has a "seat" block."""
    spec = json.loads((set_dir / "spec.json").read_text())
    built = {}                                       # the yaw each item was really placed with (the set's scene.json)
    if (set_dir / "scene.json").exists():
        built = {a["name"]: a["yaw"] for a in json.loads((set_dir / "scene.json").read_text()).get("assets", [])}
    out = {}
    stand = standing(library, spec, built)
    for kind in ("fixtures", "props"):
        for f in spec.get(kind, []):
            if f.get("outside") or "row" in f:
                continue
            for cls in ("prop", "set"):
                p = library / cls / f["asset"] / "asset.json"
                if p.exists():
                    aj = json.loads(p.read_text())
                    sb = aj.get("seat")
                    if not sb or not_a_seat(aj):
                        break
                    fc = f.get("facing", [0, -1])
                    # set frame rotation of the placed asset: the engine yaw it was built with (mirrored), else
                    # the spec's facing (the asset's -Y turned onto it)
                    yaw = -built[f["name"]] if f["name"] in built else _ang(fc) + 90.0
                    fa = sb.get("front_asset", [0.0, -1.0])
                    phi = _ang(fa) + 90.0                    # the seat frame (front -y) inside the asset frame
                    if aj.get("seat_other"):                 # a bed's edge: the side that faces the room
                        so = aj["seat_other"]
                        fr = lambda q: _rot([0.0, -1.0], yaw + _ang(q["front_asset"]) + 90.0)   # noqa: E731
                        to_mid = [-f["position"][0], -f["position"][1]]
                        if sum(a_ * b_ for a_, b_ in zip(fr(so), to_mid)) > sum(a_ * b_ for a_, b_ in zip(fr(sb), to_mid)):
                            sb, so = so, sb
                        # ... and has floor for the legs: a side another thing stands against is no place to sit
                        # (a cot beside a bunk: the man on its edge sat with his legs in the bunk, 12-08)
                        oth = [o for n_, o in stand.items() if n_ != f["name"]]
                        rm = spec.get("size_m") if isinstance(spec.get("size_m"), list) else None
                        free = {id(q): [x for x in (q.get("places") or [0.0]) if leg_room(
                            f["position"][:2], yaw + _ang(q["front_asset"]) + 90.0, q, oth, rm, x) <= LEG_BLOCK_M]
                            for q in (sb, so)}
                        if not free[id(sb)] and free[id(so)]:
                            sb = so
                        blocked = not free[id(sb)]
                        if not blocked and len(free[id(sb)]) < len(sb.get("places") or [0.0]):
                            sb = dict(sb, places=free[id(sb)])
                        fa = sb["front_asset"]
                        phi = _ang(fa) + 90.0
                    elif backless(aj, sb):
                        # a seat with no back (a bench, a stool) has no front of its own: its sitters face the side
                        # that has floor for their legs. (The stable's bench was made with its "front" to the wall
                        # it stands at: a boy sat on it facing the wall, his shins in a post, in 12 scenes, 12-08)
                        oth = [o for n_, o in stand.items() if n_ != f["name"]]
                        rm = spec.get("size_m") if isinstance(spec.get("size_m"), list) else None
                        so = dict(sb, front_y_m=round(-sb["back_y_m"], 3), back_y_m=round(-sb["front_y_m"], 3),
                                  front_asset=[-fa[0], -fa[1]],
                                  **({"rim_y_m": round(-sb["back_y_m"], 3)} if "rim_y_m" in sb else {}))
                        free = lambda q, r_: [x for x in (q.get("places") or [0.0])                 # noqa: E731
                                              if leg_room(f["position"][:2], r_, q, oth, rm, x) <= LEG_BLOCK_M]
                        if not free(sb, yaw + phi) and free(so, yaw + phi + 180.0):
                            sb, fa = so, so["front_asset"]
                            phi = _ang(fa) + 90.0
                    # a seat that stands off the floor (on a dais, a step, a deck) is that much higher: its block's
                    # heights are its mesh's own, from its foot (the hall's throne stood 0.63 m up and its king was
                    # seated at the block's height, under the seat board, his arms out through its sides, 12-08)
                    lift = float(f["position"][2]) if len(f["position"]) > 2 else 0.0
                    if abs(lift) > 1e-3:
                        sb = dict(sb, **{k: round(sb[k] + lift, 3) for k in ("seat_z_m", "arm_z_m") if sb.get(k)},
                                  lift_m=round(lift, 3))
                    out[f["name"]] = {"pos": f["position"][:2], "asset": f["asset"], "box": sb,
                                      "rot": yaw + phi, "front": _rot([0.0, -1.0], yaw + phi)}
                    if aj.get("seat_other") and blocked:
                        out[f["name"]]["no_leg_room"] = True
                    break
    return out


def own_box(seat: dict) -> dict:
    """The seat's block at its mesh's own heights (from its foot): what a figure's seated form is settled on."""
    b = seat["box"]
    lift = float(b.get("lift_m") or 0.0)
    if not lift:
        return b
    return {k: (round(v - lift, 3) if k in ("seat_z_m", "arm_z_m") and v else v) for k, v in b.items() if k != "lift_m"}


def to_world(seat: dict, p):
    q = _rot(p, seat["rot"])
    return [seat["pos"][0] + q[0], seat["pos"][1] + q[1]]


def to_seat(seat: dict, w):
    d = [w[0] - seat["pos"][0], w[1] - seat["pos"][1]]
    return _rot(d, -seat["rot"])


def fit(char_json: dict | None) -> dict:
    f = (char_json or {}).get("seat_fit") or {}
    return {"hip_half_m": float(f.get("hip_half_m", HIP_HALF_M)), "hip_back_m": float(f.get("hip_back_m", HIP_BACK_M))}


def is_seated(c: dict) -> bool:
    p = ((c.get("body_pose") or {}).get("pose") or "")
    return "sit" in p or "seat" in p


SWAP_NEAR_M = 2.5            # a seat this near the named one may take its sitter when the named one is too narrow
SEAT_TURN_DEG = 30.0         # how far a sitter on an open seat turns out of the seat's front toward whom they face


def turn_for(c: dict, seat: dict, chars: dict) -> float:
    """Degrees a sitter turns out of the seat's front toward where the plan has them face (the person they face,
    "facing_to", else the facing the plan gave them when others are in the room), at most SEAT_TURN_DEG either way.
    Only on a seat open at the sides (a bed's edge, a bench): between arm rests, or inside a cabin, the sitter
    stays square. Two people seated square to the room read as a line-up (11-13)."""
    b, t = seat["box"], chars.get(c.get("facing_to") or "")
    if b.get("arm_z_m") or b.get("inside"):
        return 0.0
    if t and t is not c:
        d = [t["position"][0] - c["position"][0], t["position"][1] - c["position"][1]]
    elif len(chars) > 1 and c.get("facing"):
        d = list(c["facing"][:2])
    else:
        return 0.0
    if math.hypot(*d) < 0.2:
        return 0.0
    a = (_ang(d) - _ang(seat["front"]) + 180.0) % 360.0 - 180.0
    return round(max(-SEAT_TURN_DEG, min(SEAT_TURN_DEG, a)), 1)


def hip_y(b: dict, fitd: dict, scale: float = 1.0) -> float:
    """Where the hips are in the seat's depth: back against its back; on a bed's edge, which has none, so far in
    from the bed's side that the knees are over it and the shins hang clear. (Sat against the edge's back plane,
    0.34 m in from the mattress's edge, a woman's knees were over the bed's frame and her thighs and shins went
    down through it, 12-08)"""
    y = b["back_y_m"] - fitd["hip_back_m"]
    if b.get("edge"):
        y = min(y, max(b["front_y_m"] + EDGE_HIP_MIN_M, b.get("rim_y_m", b["front_y_m"]) + EDGE_HIP_IN_M * scale))
    return y


def place(c: dict, seat: dict, fitd: dict, place_x: float | None = None, nudge=(0.0, 0.0), turn: float = 0.0) -> dict:
    """The character spec with position, facing and seat params from the seat block (nudge: seat-frame metres;
    turn: degrees out of the seat's front, see turn_for)."""
    b = seat["box"]
    xs = b.get("places") or [0.0]
    x = place_x if place_x is not None else min(xs, key=abs)
    y = hip_y(b, fitd, float(c.get("scale") or 1.0))
    p = to_world(seat, [x + nudge[0], y + nudge[1]])
    out = dict(c)
    out["position"] = [round(p[0], 3), round(p[1], 3)]
    fr = _rot(seat["front"], turn) if turn else seat["front"]
    out["facing"] = [round(fr[0], 4), round(fr[1], 4)]
    bp = dict(out.get("body_pose") or {})
    pr = dict(bp.get("params") or {})
    pr["seat_z_m"] = b["seat_z_m"]
    if b.get("arm_z_m"):
        half_in = (b["inner_x_m"][1] - b["inner_x_m"][0]) / 2
        pr["arm_z_m"] = b["arm_z_m"]
        pr["arm_x_m"] = round(half_in + 0.05, 3)        # forearms on the arm rests, just outside their inner faces
    bp["params"] = pr
    out["body_pose"] = bp
    out["_seat"] = {"name": seat.get("name"), "x": x, "nudge": list(nudge), "turn": turn}
    if b.get("inside"):                       # seated inside an enclosure (a cabin): the cameras work inside it
        out["_inside"] = "open" if b.get("open_walls") else True     # (open: a shell a camera sees into from outside)
    return out


def fits(seat: dict, fitd: dict) -> bool:
    b = seat["box"]
    if seat.get("no_leg_room"):                # (a bed's edge with something standing against it on both sides)
        return False
    return (b["inner_x_m"][1] - b["inner_x_m"][0]) / 2 + TOL_M >= fitd["hip_half_m"]


def check(measured: dict, seat: dict, fitd: dict, place_x: float, scale: float = 1.0) -> dict:
    """From the engine's measured joints: is the person sitting IN the seat."""
    j = measured.get("joints") or {}
    b = seat["box"]
    why = []
    if not all(k in j for k in ("thigh_l", "thigh_r")):
        return {"ok": False, "why": ["no hip joints measured"]}
    hs = [to_seat(seat, j[k][:2]) + [j[k][2]] for k in ("thigh_l", "thigh_r")]
    hx = (hs[0][0] + hs[1][0]) / 2
    hy = (hs[0][1] + hs[1][1]) / 2
    hz = (hs[0][2] + hs[1][2]) / 2
    half = max(abs(hs[0][0] - hs[1][0]) / 2, 0.0)
    lo, hi = b["inner_x_m"]
    spread = max(fitd["hip_half_m"], half + 0.08)
    if hx - spread < lo - TOL_M or hx + spread > hi + TOL_M:
        why.append(f"hips and clothes span {hx - spread:+.2f}..{hx + spread:+.2f} m, the arms' inner faces "
                   f"{lo:+.2f}..{hi:+.2f}")
    if hz < b["seat_z_m"] - 0.02:
        why.append(f"hips {hz:.2f} m, under the cushion ({b['seat_z_m']:.2f})")
    if hz > b["seat_z_m"] + 0.25:
        why.append(f"hips {hz:.2f} m, floating above the cushion ({b['seat_z_m']:.2f})")
    if hy + 0.10 > b["back_y_m"] + TOL_M:
        why.append(f"hips {hy:+.2f} m, into the back ({b['back_y_m']:+.2f})")
    if hy < b["front_y_m"] + HIP_FRONT_M:
        why.append(f"hips {hy:+.2f} m, off the front edge ({b['front_y_m']:+.2f})")
    # a knee still over the seat: the shin under it hangs down through the seat. On a deep seat, and on any open
    # seat where the sitter is turned (turn_for: the knee on the side turned from swings back over the seat), the
    # hips sat against the back leave it there (12-18: a man turned 30 degrees on a ship's bench 0.44 m deep had
    # one knee 4 cm short of its front edge, and "his shins pass through the bench" in 13 of the deck's 57 shots;
    # nothing moved him, the seat check looked at the hips alone). The hips come forward by what the knee lacks,
    # as far as they may without leaving the seat.
    kn = [to_seat(seat, j[k][:2]) + [j[k][2]] for k in ("calf_l", "calf_r") if k in j]
    at_seat = [q[1] for q in kn if lo - TOL_M <= q[0] <= hi + TOL_M and q[2] <= b["seat_z_m"] + KNEE_AT_SEAT_M + 0.08]
    over = [y for y in at_seat if y > b["front_y_m"] - KNEE_CLEAR_M]
    # (how far the hips may still go back, or must come forward, for the rearmost knee to stand clear)
    room_y = (b["front_y_m"] - KNEE_CLEAR_M) - max(at_seat) if at_seat else 1e9
    if room_y < -KNEE_MOVE_MOST_M:
        # (a seat far deeper than a thigh is long, a bench measured along its length: no place of the hips puts
        # the knees past its edge; said, and the sitter is left where they are, not walked along the seat)
        room_y = 1e9
    if over:
        why.append(f"a knee {max(over):+.2f} m, not past the seat's front edge ({b['front_y_m']:+.2f}): the shin "
                   "hangs through the seat")
    feet = measured.get("feet_above_floor_m")
    # (feet that hang over a high seat's edge are as they should be: the knees lie at the seat, ue/pose.py
    # pose_seated; feet lifted with the knees up, or under the floor, are not)
    knees = [j[k][2] for k in ("calf_l", "calf_r") if k in j]
    hang = bool(knees) and feet is not None and feet > 0 and max(knees) <= b["seat_z_m"] + KNEE_AT_SEAT_M
    if feet is not None and abs(feet) > FEET_TOL_M and not hang:
        why.append(f"feet {feet:+.2f} m off the floor")
    # (the hips' place in the seat's depth: against the back, but never so far back that a knee is over the seat,
    # nor forward off its front edge)
    ey = min(hip_y(b, fitd, scale) - hy, room_y)
    ey = max(ey, min(0.0, (b["front_y_m"] + HIP_FRONT_M + 0.005) - hy))
    err = [place_x - hx, ey]
    return {"ok": not why, "why": why, "hips_seat_frame": [round(hx, 3), round(hy, 3), round(hz, 3)],
            "error_m": [round(e, 3) for e in err]}


def same_mesh(library: Path, a: str | None, b: str | None) -> bool:
    """Two prop ids for the same mesh: equal, or one a recolour of the other ("variant_of" in its record)."""
    if not a or not b:
        return False
    base = lambda i: json.loads(p.read_text()).get("variant_of") or i if (p := library / "prop" / i / "asset.json").exists() \
        else i
    return a == b or base(a) == base(b)


def seated_variant(library: Path, base: str, seat: dict) -> str | None:
    """The library character settled for this seat: among "<base>_seated_*", the one whose record names the seat's
    asset ("seat_asset"), else whose settled seat height ("seat_z_m", else "seat N m" in its note) is nearest the
    seat's own (within 3 cm). A dress settled for one seat height and width passes through another chair."""
    import re
    best = (0.031, None)
    for d in sorted((library / "character").glob(f"{base}_seated_*")):
        if "_veil" in d.name[len(base) + 8:]:     # a wardrobe variant of a stance, not a stance (seated_variant
            continue                               # picks the stance; "variant" in the spec adds its suffix)
        p = d / "character.json"
        if not p.exists():
            continue
        cj = json.loads(p.read_text())
        if same_mesh(library, cj.get("seat_asset") or (cj.get("stance") or {}).get("seat_asset"), seat.get("asset")):
            return d.name
        z = cj.get("seat_z_m")
        if z is None:
            m = re.search(r"seat (\d\.\d+) m", cj.get("note") or "")
            z = float(m.group(1)) if m else None
        if z is not None and abs(z - seat["box"]["seat_z_m"]) < best[0]:
            best = (abs(z - seat["box"]["seat_z_m"]), d.name)
    return best[1]


def whole_stance(library: Path, cid: str | None) -> bool:
    """Whether a seated form is a whole figure posed as it is (img3d/cast_char.py: no clothes settled on a body)."""
    p = library / "character" / (cid or "") / "character.json"
    if not cid or not p.exists():
        return False
    cj = json.loads(p.read_text())
    return bool(cj.get("stance")) and (bool(cj.get("whole")) or "the whole figure posed" in str(cj.get("note") or ""))


def lap_steps(seat_z_m: float) -> list:
    """Hands resting in the lap, from the character tools' poses_extra.hands_in_lap (SCENES_CHAR_TOOLS)."""
    import importlib.util
    import os
    d = os.environ.get("SCENES_CHAR_TOOLS")
    f = Path(d) / "poses_extra.py" if d else None
    if not f or not f.exists():
        return []
    sp = importlib.util.spec_from_file_location("poses_extra", f)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod.hands_in_lap(seat_z_m)


def plan(spec: dict, library: Path) -> dict:
    """Seat every seated character that names a seat (or seat: true). Returns {key: seat name}; edits spec."""
    set_dir = library / "set" / spec["set"]
    S = seats(library, set_dir)
    for n, s in S.items():
        s["name"] = n
    taken = {}
    for k, c in spec["characters"].items():
        if not c.get("seat") or not is_seated(c) or c.get("asset"):
            continue
        base = c.get("seated_from")             # a stance per chair: pick the one settled for the chosen seat
        cj_p = library / "character" / (c.get("id") or "") / "character.json"
        fitd = fit(json.loads(cj_p.read_text()) if cj_p.exists() else None)
        if c["seat"] is True:
            order = sorted(S, key=lambda n: math.dist(S[n]["pos"], c["position"][:2]))
        else:
            order = [c["seat"]] + sorted((n for n in S if n != c["seat"]),
                                         key=lambda n: math.dist(S[n]["pos"], S[c["seat"]]["pos"]))
        for n, near_only in [(n, True) for n in order] + [(n, False) for n in order]:
            # a seat takes as many sitters as it has places (a sofa, a bed's edge), each on a place of their own
            places = sorted(S[n]["box"].get("places") or [0.0], key=abs)
            sat = [kk for kk, nn in taken.items() if nn == n]
            if len(sat) >= len(places):
                continue
            # the seat the plan names is where the scene is: one too narrow gives way to a seat beside it, never to
            # one across the room (a man named to a narrow chair at one end of a hall was sat on a bench at the
            # other, eleven metres from the one he spoke with, 11-20); with none beside it they sit where named
            if near_only and c["seat"] is not True and n != c["seat"] and \
                    math.dist(S[n]["pos"], S[c["seat"]]["pos"]) > SWAP_NEAR_M:
                continue
            if not fits(S[n], fitd) and not (c["seat"] is not True and n == c["seat"] and not any(
                    fits(S[m], fitd) and math.dist(S[m]["pos"], S[n]["pos"]) <= SWAP_NEAR_M
                    and len([kk for kk, nn in taken.items() if nn == m]) < len(S[m]["box"].get("places") or [0.0])
                    for m in S if m != n)):
                continue
            used = [spec["characters"][kk].get("_seat", {}).get("x") for kk in sat]
            px = next(x for x in places if x not in used)
            if base:
                vid = seated_variant(library, base, S[n])
                if not vid:
                    continue                     # no stance of this person settled for that seat
                if c.get("variant"):              # the same stance's wardrobe variant (e.g. "veiled")
                    vv = f"{vid}_{c['variant']}"
                    if (library / "character" / vv / "character.json").exists():
                        vid = vv
                c = dict(c, id=vid)
            spec["characters"][k] = place(c, S[n], fitd, place_x=px)
            spec["characters"][k]["_seat"]["asked_facing"] = list(c.get("facing") or [])[:2]
            pr = spec["characters"][k]["body_pose"]["params"]
            if pr.get("hands") == "lap":
                # a stance settled for this seat keeps the arms its clothes were settled in (hands on the thighs,
                # forearms on the arm rests): moved to the lap afterwards, a bulky suit's sleeves sank into its
                # torso and the redraw drew a man with one arm (11-14). The lap is for a figure with no stance.
                # ... a whole figure's seated form is the figure itself, posed: nothing was settled and nobody else
                # lays its hands down (the quarters' woman sat on the bunk's edge with both arms held out, 12-08)
                if not pr.get("action") and (not base or whole_stance(library, spec["characters"][k].get("id"))):
                    pr["steps"] = lap_steps(pr["seat_z_m"]) + list(pr.get("steps") or [])
                pr.pop("hands")
            spec["characters"][k]["_seat"]["fit"] = fitd
            if n != (c["seat"] if c["seat"] is not True else n):
                spec["characters"][k]["_seat"]["note"] = f"{c['seat']} is narrower than the sitter; {n} fits"
            taken[k] = n
            break
        else:
            raise SystemExit(f"{k}: no seat in the set fits (hips and dress {fitd['hip_half_m'] * 2:.2f} m across)")
    for k, n in taken.items():                   # once everyone has a place: sitters turned to whom they face
        c = spec["characters"][k]
        st = c["_seat"]
        ask = dict(c, facing=st.get("asked_facing"))
        if not c.get("facing_to") and math.hypot(*(st.get("asked_facing") or [0.0, 0.0])) < 0.2:
            # no facing from the plan: someone sharing the seat is whom they sit with
            mates = [kk for kk, nn in taken.items() if nn == n and kk != k]
            if mates:
                ask["facing_to"] = min(mates, key=lambda kk: math.dist(spec["characters"][kk]["position"], c["position"]))
        tn = turn_for(ask, S[n], spec["characters"])
        if tn:
            c0 = {kk: vv for kk, vv in c.items() if kk != "_seat"}
            spec["characters"][k] = place(c0, S[n], st["fit"], st["x"], st["nudge"], tn)
            spec["characters"][k]["_seat"].update({kk: vv for kk, vv in st.items() if kk in ("fit", "note", "asked_facing")})
    return {"taken": taken, "seats": S}
