"""A place's pieces built as plain solids: each piece's parts plan written by the directing model, its shape
written here from that plan (stdlib and PIL; no drawing and no shape model).

    python tools/assets/places/piece_parts.py PLACE_SPEC_C.json OUT.json --dir DIR [--cache DIR] [--url URL]
    python tools/assets/places/piece_parts.py PLACE_SPEC_C.json OUT.json --check [--library DIR]

For every piece of the spec as it is built (sets/place_build.py --emit) that stands in a place (not a thing worn or
carried, not a person, not the place's own world or shell), the model names its parts: boxes, round bars and balls,
each by real size and position in the piece's own frame. The plan is validated by code and re-asked with its faults
stated (never patched by hand), cached by its prompt. A plan without faults is written as DIR/<piece id>.glb and
listed in OUT.json: {piece id: {"glb", "size_m", "parts"}}. The place builder gives such a piece that shape
(sets/place_build.py --solid-pieces), and the asset chain alone makes it (places/pieces.py: bake, engine import).
A piece with no plan without faults is left out: it is drawn and shaped from its picture as before.

--check: a listed piece whose asset is not in the library after its making is taken off the list.

Structure and scale only: what a surface looks like is the drawing step's.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import sys
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "sets"))

SCHEMA = "piece_parts/1"
SEED = 7
MAX_ASKS = 3
MAX_PARTS = 40
THIN_M = 0.008                   # no part is thinner than this
TOUCH_M = 0.03                   # parts this near each other (or the floor) hold together
LONGEST_K = (0.75, 1.15)         # a piece known by its longest side: its plan's longest side, of that length
SIZE_K = (0.5, 1.35)             # a piece of a kind with a size: each side of its plan, of the kind's
SIZE_SLACK_M = 0.12              # ... and never held closer than this
SEAT_Z_M = (0.35, 0.6)           # the height of a top a person sits on
SEAT_MIN_M = 0.3
LIE_Z_M = (0.3, 0.8)             # the height of a top a person lies on
LIE_MIN_M = (0.6, 1.6)
LIE_SMALL = 0.55                 # a thing a baby lies in: its top at least this share of the kind's own size each way


def lie_min(piece: dict, K: dict) -> tuple:
    """The least size of the top someone lies on: a grown person's, or for a kind smaller than that (a cradle, a
    crib, a manger) a share of the kind's own size. (Held to a bed's 0.6 by 1.6 m, a manger could not be planned
    as solids at all and was made from a picture as a little roofed stall, 11-30.)"""
    sz = (K.get(piece.get("kind")) or {}).get("size_m") or [9, 9, 9]
    wide, long_ = sorted(sz[:2])
    if long_ >= LIE_MIN_M[1]:
        return LIE_MIN_M
    return (round(wide * LIE_SMALL, 2), round(long_ * LIE_SMALL, 2))
GLOW = "#ff7a1a"                 # a part that burns or shines: painted as fire (places/pieces.py FIRE_REGION reads it)
NOT_SOLID = ("bystander", "hand_thing", "rug", "curtain", "plant", "papers", "books")
# a material a part may name, with the colour it is painted (the drawing step paints the surface itself)
MATERIALS = {"timber": "#5c3d27", "pale_timber": "#a8845a", "dark_timber": "#33241a", "painted_timber": "#7b2f22",
             "stone": "#7b766d", "brick": "#7c4a38", "plaster": "#cfc6ae", "iron": "#26252a", "steel": "#8d9197",
             "brass": "#a98a3c", "glass": "#bcd3d6", "cloth": "#b9ae94", "dark_cloth": "#4a4038", "leather": "#5a3a26",
             "straw": "#b79b55", "rope": "#6e5c3e", "clay": "#9a5a3c", "paper": "#e4dcc4", "plastic": "#d7d7d2",
             "rubber": "#1f1f1f"}

ASK = """You are building one thing of a film set as PLAIN SOLIDS: "{name}".
What it is: {look}
Its size: {size}
{needs}Name its parts: a few boxes, round bars and balls that together have its real shape, each at its real size.
The surfaces are painted later: give only the right shape, size and material. A simple true shape is better than
many small parts: at most {most} parts, the main forms first.

Frame: metres; the thing stands on the floor z = 0 with the middle of its footprint at [0, 0]; z = up; its FRONT
(the side a person uses or faces) is toward -y, its back toward +y; x runs along its width.{hung}

Reply with JSON only:
{{"schema": "{schema}",
 "parts": [
  {{"shape": "box", "name", "at": [x, y, z], "size_m": [x, y, z], "yaw_deg", "material"}},
  {{"shape": "pole", "name", "from": [x, y, z], "to": [x, y, z], "diameter_m", "material"}},
  {{"shape": "ball", "name", "at": [x, y, z], "diameter_m", "material"}}
 ]}}
- "box": "at" is the middle of its BASE, never a corner: a box 1 m wide with "at": [0, 0, 0] reaches from
  x = -0.5 to x = 0.5 and stands on the floor. "yaw_deg" (may be left out) turns it counter-clockwise seen from above.
- "pole": a round bar or a cylinder from one end's middle to the other's (a leg, a rail; a drum standing on end
  is one thick pole from the floor up).
- "ball": "at" is its centre.
- A part that burns or shines takes "glows": true.
Materials: {materials}. A part may give "color": "#rrggbb" of its own instead of its material's colour.

Rules:
- Sizes are real: a person is 1.75 m tall, a seat's top 0.45 m, a table's top 0.75 m.
- Every part touches another part or the floor: nothing floats, and the whole holds together as one thing.
- A thing that is open (a box without a lid, a cage, a rack, a frame) is built from its walls, bars and floor, not
  as one closed block.
- Only the thing itself: no floor, no wall of the room, nothing lying on it or beside it, no person, no animal.
"""
NEED_ASK = {"seat": "A person sits on it: it has a flat top between {a:g} and {b:g} m above the floor, open at the front, "
                    "at least {m:g} m wide and deep.\n",
            "lie": "A person lies on it: it has ONE flat top between {a:g} and {b:g} m above the floor, at least {w:g} "
                   "by {l:g} m, open to the ceiling with nothing built over it.\n"}


def kinds() -> dict:
    import pieces as P
    return P.kinds()


def solid_kind(piece: dict, K: dict) -> bool:
    """Whether a piece is one that is built from solids: a thing that stands in a place."""
    d = K.get(piece.get("kind")) or {}
    return bool(d) and not d.get("made_as") and piece.get("kind") not in NOT_SOLID and not piece.get("_real") \
        and not (piece.get("relief") and not (piece.get("relief") or {}).get("solid"))


def asked_size(piece: dict, K: dict) -> dict:
    """What size the piece is asked at: {"longest": L} for a thing known by its longest side, else {"size": [x, y, z]}
    (the kind's, or as the place's picture shows it: places/pieces.py generation_request)."""
    import pieces as P
    sp = next(s["spec"] for s in P.generation_request(dict(piece, relief=None), K)["plan"]["steps"] if s["step"] == "spec")
    if sp.get("longest_m"):
        return {"longest": float(sp["longest_m"])}
    return {"size": [float(v) for v in sp["size_m"]]}


def prompt(piece: dict, K: dict) -> str:
    d = K[piece["kind"]]
    sz = asked_size(piece, K)
    name = str(piece.get("called") or piece["kind"].replace("_", " "))
    size = (f"its longest side is {sz['longest']:g} m; give it the proportions such a thing really has" if "longest" in sz
            else "about {:g} m wide (x), {:g} m deep (y) and {:g} m high (z)".format(*sz["size"]))
    need = d.get("needs")
    needs = NEED_ASK["seat"].format(a=SEAT_Z_M[0], b=SEAT_Z_M[1], m=SEAT_MIN_M) if need == "seat" else \
        NEED_ASK["lie"].format(a=LIE_Z_M[0], b=LIE_Z_M[1], w=lie_min(piece, K)[0], l=lie_min(piece, K)[1]) if need == "lie" else ""
    hung = "" if d.get("placement", "floor") == "floor" else \
        " (It hangs or stands on something in the place: build it as if it stood on the floor, its lowest point at z = 0.)"
    return ASK.format(name=name, look=str(piece.get("look") or name).strip(), size=size, needs=needs, most=MAX_PARTS,
                      hung=hung, schema=SCHEMA, materials=", ".join(MATERIALS))


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _vec(v, n=3) -> bool:
    return isinstance(v, list) and len(v) == n and all(_num(x) for x in v)


def _hex(c) -> bool:
    return isinstance(c, str) and bool(re.fullmatch(r"#[0-9a-fA-F]{6}", c))


def box_of(p: dict) -> list:
    """A part's box on the axes: [x0, y0, z0, x1, y1, z1] (a turned box by its turned footprint)."""
    if p["shape"] == "box":
        sx, sy, sz = p["size_m"]
        c, s = abs(math.cos(math.radians(p.get("yaw_deg") or 0))), abs(math.sin(math.radians(p.get("yaw_deg") or 0)))
        hx, hy = (sx * c + sy * s) / 2, (sx * s + sy * c) / 2
        x, y, z = p["at"]
        return [x - hx, y - hy, z, x + hx, y + hy, z + sz]
    if p["shape"] == "ball":
        r = p["diameter_m"] / 2
        return [p["at"][i] - r for i in range(3)] + [p["at"][i] + r for i in range(3)]
    r = p["diameter_m"] / 2
    a, b = p["from"], p["to"]
    ln = math.dist(a, b) or 1.0
    # (a bar's box is wider across its own axis only: a leg's box is its foot, a rail's its length)
    pad = [r * math.sqrt(max(0.0, 1 - ((b[i] - a[i]) / ln) ** 2)) for i in range(3)]
    return [min(a[i], b[i]) - pad[i] for i in range(3)] + [max(a[i], b[i]) + pad[i] for i in range(3)]


def _near(a: list, b: list, pad: float) -> bool:
    return all(a[i] <= b[i + 3] + pad and b[i] <= a[i + 3] + pad for i in range(3))


def extent(parts: list) -> list:
    bs = [box_of(p) for p in parts]
    return [min(b[i] for b in bs) for i in range(3)] + [max(b[i + 3] for b in bs) for i in range(3)]


def faults(plan, piece: dict, K: dict) -> list:
    """What is wrong with a piece's parts plan, in words the model can act on; [] when it can be built."""
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        return [f'the answer is not a JSON object with "schema": "{SCHEMA}"']
    parts = plan.get("parts")
    if not isinstance(parts, list) or not parts:
        return ['"parts" must list the thing\'s parts']
    f = []
    if len(parts) > MAX_PARTS:
        f.append(f"{len(parts)} parts: at most {MAX_PARTS}; the main forms only")
    for i, p in enumerate(parts):
        if not isinstance(p, dict):
            return [f"part {i} is not an object"]
        n, sh = p.get("name") or f"part {i}", p.get("shape")
        if sh == "box":
            if not _vec(p.get("at")) or not (_vec(p.get("size_m")) and all(v >= THIN_M for v in p["size_m"])):
                f.append(f'{n}: a box needs "at": [x, y, z] and "size_m": three sizes of at least {THIN_M} m')
            if p.get("yaw_deg") is not None and not _num(p["yaw_deg"]):
                f.append(f'{n}: "yaw_deg" must be a number')
        elif sh == "pole":
            if not (_vec(p.get("from")) and _vec(p.get("to")) and _num(p.get("diameter_m")) and p["diameter_m"] >= THIN_M):
                f.append(f'{n}: a pole needs "from", "to": [x, y, z] and "diameter_m" of at least {THIN_M} m')
            elif math.dist(p["from"], p["to"]) < THIN_M:
                f.append(f"{n}: its two ends are one point")
        elif sh == "ball":
            if not (_vec(p.get("at")) and _num(p.get("diameter_m")) and p["diameter_m"] >= THIN_M):
                f.append(f'{n}: a ball needs "at": [x, y, z] and "diameter_m" of at least {THIN_M} m')
        else:
            f.append(f'{n}: unknown shape "{sh}"; the shapes are box, pole, ball')
        if p.get("material") not in MATERIALS and not _hex(p.get("color")):
            f.append(f'{n}: unknown material "{p.get("material")}"')
        if p.get("color") is not None and not _hex(p["color"]):
            f.append(f'{n}: "color" must be "#rrggbb"')
    if f:
        return f
    lo = extent(parts)
    dims = [lo[3] - lo[0], lo[4] - lo[1], lo[5] - lo[2]]
    sz = asked_size(piece, K)
    if "longest" in sz:
        L = sz["longest"]
        if not LONGEST_K[0] * L <= max(dims) <= LONGEST_K[1] * L:
            f.append(f"its longest side comes to {max(dims):.2f} m: it is {L:g} m long; size every part to that")
    else:
        for ax, v, w in zip("xyz", dims, sz["size"]):
            # (a small thing is not held to a share of a few centimetres: a hand's width either way is its size)
            if not min(SIZE_K[0] * w, w - SIZE_SLACK_M) <= v <= max(SIZE_K[1] * w, w + SIZE_SLACK_M):
                f.append(f"along {ax} it comes to {v:.2f} m: about {w:g} m is its real size there")
    if lo[2] < -TOUCH_M:
        f.append(f"its lowest point is at z = {lo[2]:.2f}: it stands on the floor z = 0, nothing goes under it")
    # it holds together and stands: every part is reached from the floor through parts that touch
    bs = [box_of(p) for p in parts]
    low = min(b[2] for b in bs)
    held = {i for i, b in enumerate(bs) if b[2] <= low + TOUCH_M}
    grew = True
    while grew:
        grew = False
        for i, b in enumerate(bs):
            if i not in held and any(_near(b, bs[j], TOUCH_M) for j in held):
                held.add(i)
                grew = True
    loose = [parts[i].get("name") or f"part {i}" for i in range(len(parts)) if i not in held]
    if loose:
        f.append(f"these parts touch nothing that stands: {', '.join(loose[:6])}; every part touches another part "
                 "or the floor")
    need = K[piece["kind"]].get("needs")
    tops = [(b, p) for b, p in zip(bs, parts) if p["shape"] == "box" and not (p.get("yaw_deg") or 0) % 90]
    if need == "seat" and not any(SEAT_Z_M[0] <= b[5] <= SEAT_Z_M[1] and min(b[3] - b[0], b[4] - b[1]) >= SEAT_MIN_M
                                  for b, _ in tops):
        f.append(f"nothing to sit on: one box's flat top between {SEAT_Z_M[0]:g} and {SEAT_Z_M[1]:g} m above the "
                 f"floor, at least {SEAT_MIN_M:g} m wide and deep")
    if need == "lie":
        beds = [b for b, _ in tops if LIE_Z_M[0] <= b[5] <= LIE_Z_M[1]
                and min(b[3] - b[0], b[4] - b[1]) >= lie_min(piece, K)[0]
                and max(b[3] - b[0], b[4] - b[1]) >= lie_min(piece, K)[1]]
        if not beds:
            f.append(f"nothing to lie on: one box's flat top between {LIE_Z_M[0]:g} and {LIE_Z_M[1]:g} m above the "
                     f"floor, at least {lie_min(piece, K)[0]:g} by {lie_min(piece, K)[1]:g} m")
        else:
            b = max(beds, key=lambda b: b[5])           # (the top one of a frame and what lies on it)
            mid = [b[0] + (b[3] - b[0]) * 0.2, b[1] + (b[4] - b[1]) * 0.2, b[5] + 0.05,
                   b[3] - (b[3] - b[0]) * 0.2, b[4] - (b[4] - b[1]) * 0.2, b[5] + 1.0]
            over = [p.get("name") or "a part" for o, p in zip(bs, parts) if o is not b and _near(o, mid, 0.0)]
            if over:
                f.append(f"{', '.join(over[:4])} stand over the middle of the top a person lies on: it is open to "
                         "the ceiling; what rises there stands at its ends or edges only")
    return f


# -- the shape -----------------------------------------------------------------------------------------------------

def _box_mesh(p):
    sx, sy, sz = (v / 2 for v in p["size_m"])
    x0, y0, z0 = p["at"]
    c, s = math.cos(math.radians(p.get("yaw_deg") or 0)), math.sin(math.radians(p.get("yaw_deg") or 0))
    pt = lambda x, y, z: (x0 + x * c - y * s, y0 + x * s + y * c, z0 + z)    # noqa: E731
    nm = lambda x, y, z: (x * c - y * s, x * s + y * c, z)                   # noqa: E731
    h = sz * 2
    quads = [((-sx, -sy, 0), (sx, -sy, 0), (sx, -sy, h), (-sx, -sy, h), (0, -1, 0)),
             ((sx, sy, 0), (-sx, sy, 0), (-sx, sy, h), (sx, sy, h), (0, 1, 0)),
             ((sx, -sy, 0), (sx, sy, 0), (sx, sy, h), (sx, -sy, h), (1, 0, 0)),
             ((-sx, sy, 0), (-sx, -sy, 0), (-sx, -sy, h), (-sx, sy, h), (-1, 0, 0)),
             ((-sx, -sy, h), (sx, -sy, h), (sx, sy, h), (-sx, sy, h), (0, 0, 1)),
             ((-sx, sy, 0), (sx, sy, 0), (sx, -sy, 0), (-sx, -sy, 0), (0, 0, -1))]
    v, n, t = [], [], []
    for q in quads:
        b = len(v)
        v += [pt(*k) for k in q[:4]]
        n += [nm(*q[4])] * 4
        t += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    return v, n, t


def _frame(a, b):
    """Two unit vectors across the line a -> b, and the unit vector along it."""
    w = [b[i] - a[i] for i in range(3)]
    ln = math.sqrt(sum(x * x for x in w))
    w = [x / ln for x in w]
    ref = (1.0, 0.0, 0.0) if abs(w[0]) < 0.9 else (0.0, 1.0, 0.0)
    u = [w[1] * ref[2] - w[2] * ref[1], w[2] * ref[0] - w[0] * ref[2], w[0] * ref[1] - w[1] * ref[0]]
    lu = math.sqrt(sum(x * x for x in u))
    u = [x / lu for x in u]
    v = [w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]]
    return u, v, w


def _pole_mesh(p, sides=12):
    a, b, r = p["from"], p["to"], p["diameter_m"] / 2
    u, w_, ax = _frame(a, b)
    ring = [[math.cos(2 * math.pi * k / sides) * u[i] + math.sin(2 * math.pi * k / sides) * w_[i] for i in range(3)]
            for k in range(sides)]
    v, n, t = [], [], []
    for k in range(sides):                                   # the side
        k2 = (k + 1) % sides
        base = len(v)
        v += [tuple(a[i] + r * ring[k][i] for i in range(3)), tuple(a[i] + r * ring[k2][i] for i in range(3)),
              tuple(b[i] + r * ring[k2][i] for i in range(3)), tuple(b[i] + r * ring[k][i] for i in range(3))]
        n += [tuple(ring[k]), tuple(ring[k2]), tuple(ring[k2]), tuple(ring[k])]
        t += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    for end, sgn in ((a, -1.0), (b, 1.0)):                   # the two ends
        base = len(v)
        v.append(tuple(end))
        v += [tuple(end[i] + r * ring[k][i] for i in range(3)) for k in range(sides)]
        n += [tuple(sgn * x for x in ax)] * (sides + 1)
        for k in range(sides):
            k2 = (k + 1) % sides
            t.append((base, base + 1 + k, base + 1 + k2) if sgn > 0 else (base, base + 1 + k2, base + 1 + k))
    return v, n, t


def _ball_mesh(p, rings=8, sides=12):
    c, r = p["at"], p["diameter_m"] / 2
    v, n, t = [], [], []
    for i in range(rings + 1):
        la = math.pi * i / rings
        for k in range(sides + 1):
            lo = 2 * math.pi * k / sides
            d = (math.sin(la) * math.cos(lo), math.sin(la) * math.sin(lo), math.cos(la))
            v.append(tuple(c[j] + r * d[j] for j in range(3)))
            n.append(d)
    for i in range(rings):
        for k in range(sides):
            a, b = i * (sides + 1) + k, (i + 1) * (sides + 1) + k
            t += [(a, b, b + 1), (a, b + 1, a + 1)]
    return v, n, t


def colour_of(p: dict) -> str:
    return GLOW if p.get("glows") is True else (p.get("color") if _hex(p.get("color")) else MATERIALS[p["material"]])


def mesh(parts: list) -> dict:
    """The parts as one mesh in the asset frame (z up, front toward -y, standing on z 0, the middle of its footprint
    at the origin): {"v", "n", "uv", "tri", "colours", "grid", "size_m"}; each part's colour is one tile of a grid."""
    lo = extent(parts)
    off = ((lo[0] + lo[3]) / 2, (lo[1] + lo[4]) / 2, lo[2])
    cols = list(dict.fromkeys(colour_of(p) for p in parts))
    g = max(1, math.ceil(math.sqrt(len(cols))))
    V, N, UV, T = [], [], [], []
    for p in parts:
        v, n, t = {"box": _box_mesh, "pole": _pole_mesh, "ball": _ball_mesh}[p["shape"]](p)
        i = cols.index(colour_of(p))
        u0, v0 = (i % g + 0.5) / g, (i // g + 0.5) / g
        b = len(V)
        V += [(x - off[0], y - off[1], z - off[2]) for x, y, z in v]
        N += n
        # (each point a little apart inside its colour's tile: a face with one point for all its corners has no
        # direction on the picture to bake along)
        UV += [(u0 + 0.2 / g * math.cos(k * 2.399), v0 + 0.2 / g * math.sin(k * 2.399)) for k in range(len(v))]
        T += [(a + b, c + b, d + b) for a, c, d in t]
    return {"v": V, "n": N, "uv": UV, "tri": T, "colours": cols, "grid": g,
            "size_m": [round(lo[3] - lo[0], 3), round(lo[4] - lo[1], 3), round(lo[5] - lo[2], 3)]}


TILE_PX = 32
FLAT_PX = 1024                   # the side a flat thing's own picture is laid at
FLAT_EDGE = 0.01                 # of its picture, the rim its sides take their colour from


def flat_mesh(size_m: list, picture) -> dict:
    """A flat thing (a rug, a mat) as a slab of its size with its own picture over its top, seen from above; its
    sides take the picture's rim (12-04: shaped from a drawing at a slant, the study's rug came out a board)."""
    from PIL import Image
    sx, sy, sz = (float(v) for v in size_m)
    v, n, t = _box_mesh({"size_m": [sx, sy, sz], "at": [0.0, 0.0, 0.0], "shape": "box"})
    uv = []
    for k in range(len(v)):
        x, y, z = v[k]
        if n[k] == (0, 0, 1):                                   # the top: the whole picture, its top to the back
            uv.append((x / sx + 0.5, 0.5 - y / sy))
        else:                                                    # the sides and under: the picture's rim
            uv.append((min(max(x / sx + 0.5, 0.0), 1.0), FLAT_EDGE))
    im = Image.open(picture).convert("RGB").resize((FLAT_PX, FLAT_PX))
    return {"v": v, "n": n, "uv": uv, "tri": t, "image": im, "size_m": [round(sx, 3), round(sy, 3), round(sz, 3)]}


def write_glb(m: dict, out: Path) -> None:
    """The mesh as a .glb (written y-up, as the asset chain reads one), its colours as its base-colour picture."""
    from PIL import Image
    g = m.get("grid") or 1
    im = m.get("image")                     # (a picture laid over it: flat_mesh)
    if im is None:
        im = Image.new("RGB", (g * TILE_PX, g * TILE_PX), "#808080")
        for i, c in enumerate(m["colours"]):
            im.paste(c, (i % g * TILE_PX, i // g * TILE_PX, (i % g + 1) * TILE_PX, (i // g + 1) * TILE_PX))
    png = BytesIO()
    im.save(png, "PNG")
    yup = lambda p: (p[0], p[2], -p[1])                                     # noqa: E731
    pos = b"".join(struct.pack("<3f", *yup(p)) for p in m["v"])
    nor = b"".join(struct.pack("<3f", *yup(p)) for p in m["n"])
    tex = b"".join(struct.pack("<2f", *p) for p in m["uv"])
    idx = b"".join(struct.pack("<3I", *t) for t in m["tri"])
    chunks, views, at = [], [], 0
    for blob, target in ((pos, 34962), (nor, 34962), (tex, 34962), (idx, 34963), (png.getvalue(), None)):
        blob += b"\x00" * (-len(blob) % 4)
        views.append({"buffer": 0, "byteOffset": at, "byteLength": len(blob), **({"target": target} if target else {})})
        chunks.append(blob)
        at += len(blob)
    views[4]["byteLength"] = len(png.getvalue())
    ys = [yup(p) for p in m["v"]]
    j = {"asset": {"version": "2.0", "generator": "bookcaster piece_parts"}, "scene": 0, "scenes": [{"nodes": [0]}],
         "nodes": [{"mesh": 0, "name": "piece"}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3,
                                     "material": 0}]}],
         "materials": [{"name": "piece", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                                 "roughnessFactor": 0.8}}],
         "textures": [{"source": 0, "sampler": 0}],
         "samplers": [{"magFilter": 9729, "minFilter": 9729} if m.get("image") is not None
                      else {"magFilter": 9728, "minFilter": 9728}],
         "images": [{"bufferView": 4, "mimeType": "image/png"}],
         "accessors": [
             {"bufferView": 0, "componentType": 5126, "count": len(m["v"]), "type": "VEC3",
              "min": [min(p[i] for p in ys) for i in range(3)], "max": [max(p[i] for p in ys) for i in range(3)]},
             {"bufferView": 1, "componentType": 5126, "count": len(m["n"]), "type": "VEC3"},
             {"bufferView": 2, "componentType": 5126, "count": len(m["uv"]), "type": "VEC2"},
             {"bufferView": 3, "componentType": 5125, "count": len(m["tri"]) * 3, "type": "SCALAR"}],
         "bufferViews": views, "buffers": [{"byteLength": at}]}
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    body = b"".join(chunks)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(body))
                    + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(body), b"BIN\x00") + body)


# -- the asking ----------------------------------------------------------------------------------------------------

def parse(txt: str):
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except ValueError:
        return None


def ask(url: str, text: str, cache: Path | None) -> str:
    key = hashlib.sha256(f"{SCHEMA}\n{SEED}\n{text}".encode()).hexdigest()[:24]
    fp = cache / f"{key}.txt" if cache else None
    if fp and fp.exists():
        return fp.read_text()
    body = {"model": "default", "messages": [{"role": "user", "content": text}], "temperature": 0.0, "seed": SEED,
            "max_tokens": 5000, "chat_template_kwargs": {"enable_thinking": False}}
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=1800) as r:
        got = json.loads(r.read())["choices"][0]
        txt = got["message"]["content"].strip()
        # (an answer cut off at its limit is not kept: kept, every later run was handed the cut one again)
        whole = got.get("finish_reason") != "length"
    if fp and whole:
        cache.mkdir(parents=True, exist_ok=True)
        fp.write_text(txt)
    return txt


def write(piece: dict, K: dict, url: str, cache: Path | None, log=print, ask_=ask):
    """(plan or None, faults, asks): the first answer that can be built, else the last one with its faults."""
    text = prompt(piece, K)
    plan, fl, said = None, ["no answer"], text
    for n in range(MAX_ASKS):
        plan = parse(ask_(url, said, cache))
        fl = faults(plan, piece, K)
        if not fl:
            return plan, [], n + 1
        log(f"{piece.get('id')}: answer {n + 1} has {len(fl)} fault(s): {fl[:4]}")
        said = (text + "\nYour last answer had these faults; write the whole plan again without them:\n- "
                + "\n- ".join(fl[:20]) + ("\nYour last answer:\n" + json.dumps(plan)[:5000] if plan else ""))
    return plan, fl, MAX_ASKS


def check(spec: dict, listed: dict, library=None) -> tuple:
    """(the listed pieces whose asset the library has, the ids of those it lacks)."""
    import pieces as P
    K = P.kinds()
    have = {r["asset_id"] for r in P.load_records(library)}
    keep, gone = {}, []
    for p in spec.get("pieces") or []:
        if p.get("id") in listed:
            want = P.generation_request(dict(p, relief=dict(listed[p["id"]], solid=True)), K)["asset_id"]
            if want in have:
                keep[p["id"]] = listed[p["id"]]
            else:
                gone.append(p["id"])
    return keep, gone


def main():
    a = sys.argv[1:]
    spec = json.loads(Path(a[0]).read_text())
    spec = spec.get("sheet", spec)
    out = Path(a[1])
    if "--check" in a:
        listed = json.loads(out.read_text()) if out.exists() else {}
        keep, gone = check(spec, listed, Path(a[a.index("--library") + 1]) if "--library" in a else None)
        out.write_text(json.dumps(keep, indent=1))
        print(f"piece parts: {len(keep)} solid piece(s) in the library" + (f"; not made: {gone}" if gone else ""))
        return 0
    d = Path(a[a.index("--dir") + 1])
    url = a[a.index("--url") + 1] if "--url" in a else "http://127.0.0.1:18100/v1/chat/completions"
    cache = Path(a[a.index("--cache") + 1]) if "--cache" in a else None
    K = kinds()
    done = {}
    for p in spec.get("pieces") or []:
        if not p.get("id") or not solid_kind(p, K):
            continue
        plan, fl, n = write(p, K, url, cache)
        (d / f"{p['id']}.plan.json").parent.mkdir(parents=True, exist_ok=True)
        (d / f"{p['id']}.plan.json").write_text(json.dumps(dict(plan or {}, _faults=fl, _asks=n), indent=1))
        if fl:
            print(f"piece parts: {p['id']} ({p.get('called') or p['kind']}): no plan without faults after {n} ask(s); "
                  "from its picture")
            continue
        m = mesh(plan["parts"])
        write_glb(m, d / f"{p['id']}.glb")
        done[p["id"]] = {"glb": str(d / f"{p['id']}.glb"), "size_m": m["size_m"], "parts": len(plan["parts"])}
        print(f"piece parts: {p['id']} ({p.get('called') or p['kind']}): {len(plan['parts'])} parts, "
              f"{m['size_m'][0]:g} x {m['size_m'][1]:g} x {m['size_m'][2]:g} m after {n} ask(s)")
    out.write_text(json.dumps(done, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
