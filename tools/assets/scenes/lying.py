"""Lying: a person lying in a bed is placed from the bed's own lie box (stdlib).

A character in a scene spec with "lying_from": "<base id>" and "bed": "<set item name>" (or true: the set's bed
nearest its "position") becomes, before staging, the library's lying stance of that person settled on that bed's
asset ("<base>_lying_<bed asset>", or its "_propped" form with "propped": true): its own recorded pose, the head on
the bed's pillow, the body along the bed. The stance's record gives where its head lies in its own frame ("lie"
"head_m"); the bed's library record gives the lie box (its "supports" entry with posture "lying",
characters/liebox.py). Nothing is solved here: the stance was settled on this bed's mesh when it was built.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def _rot(v, deg):
    a = math.radians(deg)
    return [v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)]


def _ang(v):
    return math.degrees(math.atan2(v[1], v[0]))


def frame(pos, front, sup: dict) -> dict:
    """The bed's lie box in the set: the pillow's centre, the foot end's middle and the lying person's facing
    (head to foot); pos: where the bed stands, front: its foot direction (the asset's front turned into the set)."""
    f = list(front)
    sgn = 1 if sup.get("head", "+y") == "+y" else -1
    # the box's own x and y in the set (the model's, or the turned frame a bed along its model's x was measured in,
    # liebox.measure): its head end lies against the foot's direction. (Taken as if the head were always at +y, a
    # bed with its head at -y laid its people head to the foot board.)
    ax, ay = [-sgn * f[1], sgn * f[0]], [-sgn * f[0], -sgn * f[1]]
    to = lambda p: [pos[0] + p[0] * ax[0] + p[1] * ay[0], pos[1] + p[0] * ax[1] + p[1] * ay[1]]  # noqa: E731
    xs, ys = sup["box"]["x_m"], sup["box"]["y_m"]
    py = sup.get("pillow_y_m") or ([ys[1] - 0.35, ys[1]] if sgn > 0 else [ys[0], ys[0] + 0.35])
    xm = (xs[0] + xs[1]) / 2
    return {"head_xy": to([xm, (py[0] + py[1]) / 2]), "foot_xy": to([xm, ys[0] if sgn > 0 else ys[1]]),
            "centre_xy": to([xm, (ys[0] + ys[1]) / 2]), "facing": f, "pos": list(pos[:2]), "ax": ax, "ay": ay}


def beds(library: Path, set_dir: Path) -> dict:
    """{item name: {"pos", "asset", "sup": the lying support, "front": [dx, dy] (world), "frame"}} for the set's
    items whose library record has a support with posture "lying"."""
    spec = json.loads((set_dir / "spec.json").read_text())
    built = {}                                       # the yaw each item was really placed with (the set's scene.json)
    if (set_dir / "scene.json").exists():
        built = {a["name"]: a["yaw"] for a in json.loads((set_dir / "scene.json").read_text()).get("assets", [])}
    out = {}
    for kind in ("fixtures", "props"):
        for f in spec.get(kind, []):
            if f.get("outside") or "row" in f or not f.get("asset"):
                continue
            for cls in ("prop", "set"):
                p = library / cls / f["asset"] / "asset.json"
                if not p.exists():
                    continue
                sup = next((x for x in json.loads(p.read_text()).get("supports") or []
                            if x.get("posture") == "lying"), None)
                if sup:
                    yaw = -built[f["name"]] if f["name"] in built else _ang(f.get("facing", [0, -1])) + 90.0
                    fa = sup.get("front_asset", [0.0, -1.0])
                    front = _rot(fa, yaw)
                    out[f["name"]] = {"name": f["name"], "pos": f["position"][:2], "asset": f["asset"], "sup": sup,
                                      "front": front, "frame": frame(f["position"][:2], front, sup)}
                break
    return out


def stance(library: Path, base: str, bed: dict, propped: bool = False) -> str | None:
    """The library character settled lying on this bed's asset: "<base>_lying_<asset>" (propped: its "_propped"
    form, else the flat one when only that exists)."""
    want = [f"{base}_lying_{bed['asset']}" + ("_propped" if propped else "")]
    if propped:
        want.append(f"{base}_lying_{bed['asset']}")
    return next((w for w in want if (library / "character" / w / "character.json").exists()), None)


LIE_W_M = 0.55            # the width one lying person takes


def place(c: dict, bed: dict, cj: dict, across: float = 0.0) -> dict:
    """The character spec as the lying stance on the bed: its position so that the stance's head lies on the
    pillow's centre, facing head to foot, the stance's own recorded pose."""
    fr = bed["frame"]
    f_ = fr["facing"]
    lft = [-f_[1], f_[0]]
    hx, hy = (cj.get("lie") or {}).get("head_m", [0.0, 0.0, 0.0])[:2]
    k_ = float(c.get("scale") or 1.0)        # a figure placed smaller (a child): its head is that much nearer its origin
    hx, hy = hx * k_, hy * k_                # (unscaled, a child's head lay short of the pillow, under the blanket, 11-14)
    out = {k: v for k, v in c.items() if k not in ("lying_from", "bed", "propped", "marks", "facing_to")}
    out["id"] = cj["id"]
    out["position"] = [round(fr["head_xy"][0] - (hx - across) * lft[0] - hy * f_[0], 3),
                       round(fr["head_xy"][1] - (hx - across) * lft[1] - hy * f_[1], 3)]
    out["facing"] = [round(f_[0], 4), round(f_[1], 4)]
    out["body_pose"] = json.loads(json.dumps(cj["body_pose"]))
    sh_ = [across * lft[0], across * lft[1]]               # (across: this person's place across a shared bed)
    out["_lie"] = {"bed": bed["name"], "head_xy": [round(fr["head_xy"][i] + sh_[i], 3) for i in (0, 1)],
                   "foot_xy": [round(fr["foot_xy"][i] + sh_[i], 3) for i in (0, 1)],
                   "top_z_m": bed["sup"]["box"]["top_z_m"]}
    return out


CLOSE = 0.8               # people lying close give up a fifth of their width each


IN_BED_M = 0.08           # a joint this far under a bed's lying surface, within it, is in the mattress
IN_BED_EDGE_M = 0.03      # ... and this far in from the surface's edges


def bodies_inside(beds: dict, subjects: dict) -> list:
    """Whose body is in a bed's mattress, from the engine's measured joints: one line for each person and bed, the
    joints named ("c's knees are in the bed, 0.22 m under its top"). A bed is the one thing people are put into the
    box of: lying on it, sitting on its edge. Its lying surface and all under it is solid."""
    out = []
    for n, b in beds.items():
        fr, bx = b["frame"], b["sup"]["box"]
        top = float(bx["top_z_m"])
        for k, sub in (subjects or {}).items():
            deep = {}
            for jn, p in ((sub.get("measured") or {}).get("joints") or {}).items():
                d = [p[0] - fr["pos"][0], p[1] - fr["pos"][1]]
                q = [d[0] * fr["ax"][0] + d[1] * fr["ax"][1], d[0] * fr["ay"][0] + d[1] * fr["ay"][1]]
                if bx["x_m"][0] + IN_BED_EDGE_M < q[0] < bx["x_m"][1] - IN_BED_EDGE_M and \
                        bx["y_m"][0] + IN_BED_EDGE_M < q[1] < bx["y_m"][1] - IN_BED_EDGE_M and p[2] < top - IN_BED_M:
                    part = {"calf": "knees", "foot": "feet", "thigh": "hips", "hand": "hands", "lowerarm": "elbows",
                            "upperarm": "shoulders", "neck": "neck", "head": "head"}.get(jn.split("_")[0])
                    if part:
                        deep[part] = max(deep.get(part, 0.0), top - p[2])
            if deep:
                out.append(f"{k}'s {' and '.join(sorted(deep))} are in the {n.replace('_', ' ')}, "
                           f"{max(deep.values()):.2f} m under its top")
    return out


LIMB = {"head-neck_01": "neck", "neck_01-pelvis": "trunk", "pelvis-thigh": "hips", "thigh-calf": "thighs",
        "calf-foot": "shins", "upperarm-lowerarm": "upper arms", "lowerarm-hand": "forearms"}


def bodies_through(subjects: dict, lain: dict | None = None, beds: dict | None = None) -> list:
    """Whose body passes through a thing of the set, as the engine itself found it (ue/scene_job.py crossings: each
    limb's middle line traced against the set's meshes): a line a person and thing ("c's shins and thighs pass
    through the bed"); and one line when the meshes answered no trace at all, so that silence is not read as
    clear. lain ({key: bed name}, plan()'s "taken") with beds: someone lying in a bed is under its covers, and
    their line meeting that bed's mesh over its lying surface is the bedclothes on them, no fault (a bed made with
    its blanket heaped had the man in it "through the bed" in every shot, and five keys of thirteen were given up;
    12-09). Under the surface they are in the mattress: bodies_inside says that."""
    out, deaf, err = [], [], None
    name_ = lambda v: str(v or "").replace(" ", "_").lower()                 # noqa: E731
    for k, sub in (subjects or {}).items():
        cr = (sub.get("measured") or {}).get("crossings")
        if not cr:
            continue
        if cr.get("error"):
            err = str(cr["error"]).strip().splitlines()[-1][:160]
            continue
        if cr.get("lines") and not cr.get("floor") and not cr.get("through"):
            deaf.append(k)
        by = {}
        own = (lain or {}).get(k)
        top = float(beds[own]["sup"]["box"]["top_z_m"]) if own and own in (beds or {}) else None
        for t in cr.get("through") or []:
            if top is not None and name_(t.get("thing")) == name_(own) and t.get("at") \
                    and float(t["at"][2]) >= top - IN_BED_M:
                continue
            part = LIMB.get("-".join(x.rsplit("_", 1)[0] if x[-2:] in ("_l", "_r") else x for x in t["bone"].split("-")))
            by.setdefault(str(t["thing"]), set()).add(part or t["bone"])
        for thing, parts in sorted(by.items()):
            out.append(f"{k}'s {' and '.join(sorted(parts))} pass through the {thing.replace('_', ' ')}")
    if err:
        out.append(f"the engine's check of bodies in things failed ({err}): bodies in things are not checked")
    if deaf:
        out.append(f"the set's meshes answered no trace under {', '.join(sorted(deaf))}: bodies in things are not checked")
    return out


def plan(spec: dict, library: Path, sat: dict | None = None) -> dict:
    """Lay every character that names a bed ("lying_from" and "bed"). A bed takes those who fit across its lie box:
    LIE_W_M each (a child their height's share of it), a fifth less when they lie close, laid side by side across
    it in the plan's order. sat: {bed name: [the fronts of its edges people sit on]}: those who lie in such a bed
    lie at its far side, the sitter's edge left free (a man sat on a cot's edge through the child lying in its
    middle, 12-08). Returns {key: bed name}; edits spec."""
    B = beds(library, library / "set" / spec["set"])
    # a statue laid on a bed (story_keys STATUE: a plain-mesh newborn): at its lie box's middle, on its top, lying
    # head to foot as the bed's people do (from_plan: "lie_on": the bed, or true: the nearest)
    for k, c in spec["characters"].items():
        if not (c.get("asset") and c.get("lie_on")) or not B:
            continue
        n = c["lie_on"] if c["lie_on"] in B else \
            min(B, key=lambda b_: math.dist(B[b_]["pos"], (c.get("position") or [0, 0])[:2]))
        fr = B[n]["frame"]
        c["position"] = [round(fr["centre_xy"][0], 3), round(fr["centre_xy"][1], 3)]
        c["z_m"] = round(float(B[n]["sup"]["box"]["top_z_m"]), 3)          # (its height apart: scene.py)
        c["facing"] = [round(fr["facing"][0], 4), round(fr["facing"][1], 4)]
        c.pop("lie_on", None)
        c["_lie"] = {"bed": n, "top_z_m": B[n]["sup"]["box"]["top_z_m"]}
    wid = {n: b["sup"]["box"]["x_m"][1] - b["sup"]["box"]["x_m"][0] for n, b in B.items()}
    need = lambda k: LIE_W_M * float(spec["characters"][k].get("scale") or 1.0)        # noqa: E731
    taken, cjs = {}, {}
    for k, c in list(spec["characters"].items()):
        if not c.get("lying_from"):
            continue
        order = sorted(B, key=lambda n: (n != c.get("bed"), math.dist(B[n]["pos"], (c.get("position") or [0, 0])[:2])))
        for n in order:
            there = [q for q in taken if taken[q] == n]
            if there and (sum(map(need, there)) + need(k)) * CLOSE > wid[n] + 0.05:
                continue
            vid = stance(library, c["lying_from"], B[n], bool(c.get("propped")))
            if not vid:
                continue
            cjs[k] = json.loads((library / "character" / vid / "character.json").read_text())
            taken[k] = n
            break
        else:
            raise SystemExit(f"{k}: no bed in the set has room and a lying stance of {c['lying_from']}")
    for n in set(taken.values()):
        ks = [k for k in taken if taken[k] == n]
        ws = [need(k) for k in ks]
        f = min(1.0, wid[n] / sum(ws))                       # (closer together when they are more than fit apart)
        x = -sum(ws) * f / 2
        fc = B[n]["frame"]["facing"]
        lft = [-fc[1], fc[0]]                                # (the way "across" counts: place())
        side = sum(1 if lft[0] * e[0] + lft[1] * e[1] > 0 else -1 for e in (sat or {}).get(n) or [])
        if side:                                             # (sat on from both sides alike: they stay in the middle)
            x -= (1 if side > 0 else -1) * max(0.0, wid[n] - sum(ws) * f) / 2
        for k, w in zip(ks, ws):
            spec["characters"][k] = place(spec["characters"][k], B[n], cjs[k], x + w * f / 2)
            x += w * f
    return {"taken": taken, "beds": B}
