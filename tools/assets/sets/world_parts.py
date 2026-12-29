"""A place built as a solid world: a world plan's parts -> the set spec's structure, lights and solids.

A world plan (`world/1`) names the big things of a place by kind, real size and position; every kind here turns
into plain solids (boxes, slabs, poles, balls) at that size. Structure and scale: the drawing step paints the
surfaces, so a part carries a colour and a material name; what a surface is BUILT of where the people stand by it (a
rail's planks, posts and cap, a hull's strakes, a mast's parts and rigging) is built, since the drawing keeps a
built thing as the engine frame has it and drew a slab as a slab (12-21). Nothing here is a picture, so the place
looks right from every side and a camera may stand anywhere.

    {"schema": "world/1", "stage_m": [W, D, H], "ground": [...], "parts": [...], "lights": [...]}

Frame as in SETS.md: metres, X east, Y north, Z up, the stage's floor at z = 0 round the origin.

Part kinds (each: "kind", "name", "at": [x, y] or [x, y, z] = the middle of its base, "yaw_deg", and its own keys):
  ship      a whole sailing vessel from "length_m" (beam_m, masts, cabin, sails, mast_m, masts_x): "at" is the middle of
            its open main deck, the bow toward +x
  row       buildings side by side from [x, y, z] to [x, y, z], fronts toward "front" [x, y]; width_m [lo, hi],
            height_m [lo, hi], depth_m, gap_m, lit, walls [...], roofs [...]
  block     size_m [x, y, z], material
  deck      size_m [x, y], thickness_m, material, rail_m (a rail of that height round it), rail_open [sides]
  building  size_m [w, d, eaves_h], roof "gable" | "flat", pitch_deg, ridge "x" | "y", wall, roof_material,
            windows {"rows", "cols", "lit" 0..1, "sides"} (lit windows glow), door_side
  hull      length_m, beam_m, depth_m (keel to deck), material: a ship's body under a deck, pointed at +x
  mast      height_m, diameter_m, yards [{"z_m", "length_m", "sail": "furled" | "set" | None}], stays [[x, y, z], ...]
  pole      to [x, y, z] (from "at"), diameter_m, material
  lamp      height_m, lumens, kelvin: a post with a glowing head and its light
  lights    from [x, y, z], to [x, y, z], count, sag_m, nits: a string of small lamps
  hill      size_m [x, y, z]: far land, a smooth rounded rise
  tree      height_m, form "broad" | "tall" | "bare"; trees: count of them scattered over "area" [[x, y], [x, y]]
  rock      size_m (its width); rocks: count of them over "area", size_m [lo, hi]
  wall      a low wall from [x, y, z] to [x, y, z], height_m, thick_m, material; fence: posts and rails, the same
  fire      an open fire on the ground: burning logs, its glow and its light
  tent      size_m [width, depth, ridge height], material
  stack     a heap (hay, straw, sacks): diameter_m, height_m, material
  room      the shell of a place indoors, round the stage: size_m [width, depth, height to the roof's timbers],
            wall, floor, roof "beams" | "flat" | "none", open (the side left out for the camera, "south"),
            doors [{"side", "at_m", "width_m", "height_m"}], windows [{"side", "at_m", "width_m", "z_m", "height_m"}]
  stalls    a row of stalls for beasts along a wall: from, to (the wall's line), front [x, y] (the side they open
            to), count, depth_m, height_m: partitions, posts and a top rail, half-doors, a trough, straw bedding
  beast     one animal (an ox, a donkey, a horse, a goat) at "at": height_m (at the shoulder), material, lying
  town      a far village or town seen whole, its houses stepped up its own rising ground: size_m [across, deep],
            count, height_m [lo, hi], rise_m, roof "flat" | "gable", wall, lit
  sheaf     cut stalks standing tied in a bundle: height_m, diameter_m (its foot), material
  cart      a two-wheeled cart: size_m [length, width, height of its bed's rim], load "jars" | "sacks" | "hay" | none
  jars      count tall clay jars standing together: height_m, material
  flock     count grazing animals scattered over "area", height_m (at the shoulder), material
  stars     a clear night sky's stars, count
Dressing (small, at the people's own scale): bench and table (size_m), barrel (height_m, diameter_m), garland
(from, to, sag_m: greenery with red berries), star (a hung paper star at "at"), lantern (a hung or standing light
at "at").
A place is seen from its -y side looking toward +y, as a picture stage is: a story world turns each place
("yaw_deg") so that what should be behind the people lies to its +y. "camera_r_m": how far from the place's
origin a camera may stand (off the floor too: on the quay, out over the water); "all_round": true frees the side.

`build(plan)` -> {"structure": [...], "lights": [...], "materials": {...}, "solids": [...]}: `solids` are the
boxes people and cameras cannot pass through, [cx, cy, hx, hy, z0, z1, yaw_deg], for the staging facts.
"""
import json
import math
import re

SCHEMA = "world/1"
FAR_TILE_M = 40.0

# a material name a part may give, as a preset of presets.py with the colour the drawing step should read
MATERIALS = {
    "planks": {"preset": "wood_floor", "color": "#8a6238", "grime": 0.3},
    "timber": {"preset": "dark_wood", "color": "#4a3120", "color2": "#5c3d27"},
    "painted_timber": {"preset": "painted_wood", "color": "#7b2f22", "grime": 0.2},
    "tarred_timber": {"preset": "dark_wood", "color": "#241a14", "color2": "#2f231b"},
    "stone": {"preset": "worn_concrete", "color": "#6f6a62", "color2": "#857f75", "panel_m": [0.6, 0.6, 0.35]},
    "plaster": {"preset": "painted_plaster", "color": "#cfc6ae", "grime": 0.15},
    "brick": {"preset": "painted_plaster", "color": "#7c4a38", "color2": "#8a5642", "panel_m": [0.22, 0.22, 0.075],
              "joint_m": 0.012, "joint_darken": 0.25},
    "slate": {"preset": "worn_concrete", "color": "#3a3d42", "color2": "#474a50", "panel_m": [0.3, 0.3, 0.3]},
    "tile": {"preset": "painted_plaster", "color": "#8a4630", "color2": "#9a5238"},
    "thatch": {"preset": "fabric", "color": "#8f7a45", "color2": "#a08a52"},
    "canvas": {"preset": "fabric", "color": "#d8cfb4", "color2": "#e2dac2"},
    "rope": {"preset": "fabric", "color": "#6e5c3e"},
    "iron": {"preset": "bare_steel", "color": "#1d1c1b", "metallic": 0.6, "roughness": [0.45, 0.7]},
    "water": {"preset": "epoxy_floor", "color": "#0c1a26", "color2": "#10222f", "roughness": [0.05, 0.15],
              "panel_m": [0, 0, 0], "grime": 0.0},
    "grass": {"preset": "fabric", "color": "#3e5a2c", "color2": "#4a6a34", "feature_m": 3.0},
    "earth": {"preset": "worn_concrete", "color": "#5a4a38", "color2": "#6a5846", "panel_m": [0, 0, 0]},
    "sand": {"preset": "worn_concrete", "color": "#bfae84", "color2": "#cbbb92", "panel_m": [0, 0, 0]},
    "snow": {"preset": "painted_plaster", "color": "#e8ecef", "grime": 0.0},
    "greenery": {"preset": "fabric", "color": "#2f5a2a", "color2": "#3b6b33", "feature_m": 0.2},
    "conifer": {"preset": "fabric", "color": "#1f3b24", "color2": "#2a4a2c", "feature_m": 0.15},
    "berry_red": {"preset": "painted_wood", "color": "#a3201c", "roughness": [0.3, 0.5]},
    "ribbon_red": {"preset": "fabric", "color": "#9c1f1c"},
    "paper_gold": {"preset": "emissive", "color": "#ffd27a", "nits": 250.0},
    "glow_warm": {"preset": "emissive", "color": "#ffb866", "nits": 140.0},
    "window_frame": {"preset": "painted_wood", "color": "#2a211a", "roughness": [0.5, 0.7]},
    "glow_lamp": {"preset": "emissive", "color": "#ffd59a", "nits": 4000.0},
    "dry_grass": {"preset": "fabric", "color": "#8f8048", "color2": "#a39355", "feature_m": 3.0},
    "wool": {"preset": "fabric", "color": "#d6cfbc", "color2": "#c4bca8", "feature_m": 0.2},
    "crop": {"preset": "fabric", "color": "#b89a48", "color2": "#c9ad5a", "feature_m": 0.15},
    "rough_wall": {"preset": "worn_concrete", "color": "#8a7a62", "color2": "#74664f", "panel_m": [0, 0, 0],
                   "grime": 0.5},
    "hide_brown": {"preset": "fabric", "color": "#6b4a2f", "color2": "#7a5638", "feature_m": 0.3},
    "hide_grey": {"preset": "fabric", "color": "#7d7770", "color2": "#8a847c", "feature_m": 0.3},
    "scrub": {"preset": "fabric", "color": "#4d5a34", "color2": "#5b683c", "feature_m": 0.2},
    "glow_flame": {"preset": "emissive", "color": "#ffb45a", "nits": 900.0},
    "glow_fire": {"preset": "emissive", "color": "#ff8a3a", "nits": 3000.0},
    "glow_star": {"preset": "emissive", "color": "#e6ecff", "nits": 1500.0},
    "window_dark": {"preset": "painted_wood", "color": "#14161a", "roughness": [0.1, 0.2]},
    # (a doorway's dark is no pane: in the window's gloss the stable's doorway mirrored the room, 12-06)
    # (its own even dark, lit by nothing: as painted wood it took the room's light in pale blotches, 12-06)
    "doorway_dark": {"preset": "emissive", "color": "#0e0d0c", "nits": 0.6},
    "window_day": {"preset": "emissive", "color": "#dfe8f2", "nits": 900.0},
}


# a material in plain words with its colour, for the words a picture of the place is drawn from (surfaces_words)
MATERIAL_WORDS = {
    "planks": "bare wooden planks, warm mid-brown", "timber": "dark brown timber",
    "painted_timber": "timber painted a dull dark red", "tarred_timber": "tarred timber, nearly black",
    "stone": "grey stone", "plaster": "pale cream plaster", "brick": "red-brown brick", "slate": "dark grey slate",
    "tile": "red-brown clay tile", "thatch": "straw-coloured thatch", "canvas": "pale cream canvas",
    "earth": "bare brown earth", "sand": "pale sand", "snow": "white snow", "grass": "green grass",
    "dry_grass": "dry straw-coloured grass", "wool": "off-white wool", "crop": "ripe golden grain",
    "scrub": "dull grey-green scrub",
    "hide_brown": "brown hide", "hide_grey": "grey hide", "rough_wall": "rough old stone",
}
SURFACES_MOST = 8                # how many built things the words name, the largest first
SURFACES_NEAR_M = 3.0            # how far off the stage a built thing may stand and still be named
_SIDE = r"(_(north|south|east|west|[a-z]|\d+))+$"


def surfaces_words(structure: list, stage_m, changed=()) -> str:
    """One sentence for a picture's prompt: what the built things on and round the stage are made of and their
    colour, as the engine's frame has them (the largest first; a material the plan gave its own colour is named
    without one). "" when nothing built stands there. A solid world's place had the period's room walls in its
    words, papered above a panelled dado, and every key drew them on a ship's deckhouse in another colour (11-29)."""
    import re
    hx, hy = float(stage_m[0]) / 2 + SURFACES_NEAR_M, float(stage_m[1]) / 2 + SURFACES_NEAR_M
    seen = {}
    for e in structure:
        m, b, s = str(e.get("material") or ""), e.get("base"), e.get("whole_m") or e.get("size_m")
        if e.get("kind") != "box" or m not in MATERIAL_WORDS or not b or not s:
            continue
        if abs(b[0]) - s[0] / 2 > hx or abs(b[1]) - s[1] / 2 > hy:        # (wholly off the stage and its edge)
            continue
        name = re.sub(_SIDE, "", str(e.get("name") or "")).replace("_", " ").strip()
        if not name:
            continue
        w = m.replace("_", " ") if m in changed else MATERIAL_WORDS[m]
        k = (name, w)
        seen[k] = max(seen.get(k, 0.0), float(s[0]) * float(s[1]) * max(float(s[2]), 0.05))
    top = sorted(seen, key=lambda k: -seen[k])[:SURFACES_MOST]
    by = {}
    for name, w in top:
        by.setdefault(w, []).append(name)
    if not by:
        return ""
    said = "; ".join("the " + (", the ".join(ns[:-1]) + " and the " + ns[-1] if len(ns) > 1 else ns[0]) + (" is" if len(ns) == 1 else " are") + f" of {w}" for w, ns in by.items())
    return (f"What is built here keeps one material and one colour in every picture, as the engine frame has it: "
            f"{said}.")


def _rot(x, y, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return x * c - y * s, x * s + y * c


class _Out:
    def __init__(self, keep=()):
        self.structure, self.lights, self.solids, self.used = [], [], [], set()
        self.keep = list(keep)                # [x, y, r]: where scattered things never stand (the people, the spots)
        self.land = []                        # the solids that are land itself: things grow on them
        self.rises = []                       # the land's rises (x, y, half across, half deep, high): land_z
        self.ground = None                    # the material of the ground everything stands on
        self.written = False                  # the plan was written by the model (not by hand)
        self.rails = []                       # [(from xyz, to xyz)]: the top of every deck's rail, a garland's place
        self.dry = None                       # [(x, y, half)]: the land where a plan has water too (None: all land)
        self.night = False                    # the plan's hour is night: a room's windows are dark
        self.own = {}                         # materials made for this place alone (a window's own picture)

    def mat(self, m):
        self.used.add(m)
        return m

    def box(self, name, c, size, mat, yaw=0.0, solid=True, shadow=True):
        """A box by the middle of its base, its size in its own frame, turned by yaw."""
        self.structure.append({"kind": "box", "name": name, "base": [round(v, 3) for v in c],
                               "size_m": [round(v, 3) for v in size], "material": self.mat(mat),
                               **({"yaw_deg": round(yaw, 2)} if yaw % 360 else {}),
                               **({} if shadow else {"shadow": False}),
                               # (far and very large solids in one piece: tiles are for surfaces seen close)
                               **({"tile": False} if max(size[:2]) > FAR_TILE_M else {})})
        if solid and size[2] > 0.3:
            self.solids.append([round(c[0], 3), round(c[1], 3), round(size[0] / 2, 3), round(size[1] / 2, 3),
                                round(c[2], 3), round(c[2] + size[2], 3), round(yaw % 360, 2)])

    def beam(self, name, p0, p1, wh, mat):
        self.structure.append({"kind": "beam", "name": name, "from": [round(v, 3) for v in p0],
                               "to": [round(v, 3) for v in p1], "size_m": list(wh), "material": self.mat(mat)})

    def pole(self, name, p0, p1, d, mat):
        self.structure.append({"kind": "pole", "name": name, "from": [round(v, 3) for v in p0],
                               "to": [round(v, 3) for v in p1], "diameter_m": d, "material": self.mat(mat)})

    def ball(self, name, c, d, mat, size=None, up=None):
        """A ball; size [east, north, up]: its own width each way (pressed flat or drawn out), unturned; "up": the
        way its own up leans (a ball drawn out and leant is a blade)."""
        self.structure.append({"kind": "ball", "name": name, "center": [round(v, 3) for v in c], "diameter_m": d,
                               "material": self.mat(mat), **({"size_m": [round(v, 3) for v in size]} if size else {}),
                               **({"up": [round(v, 3) for v in up]} if up else {})})

    def cone(self, name, base, d, h, mat, up=None):
        """A cone on its round foot at `base`, `d` across, its point `h` along "up" (straight up unless given)."""
        self.structure.append({"kind": "cone", "name": name, "base": [round(v, 3) for v in base],
                               "diameter_m": round(d, 3), "height_m": round(h, 3), "material": self.mat(mat),
                               **({"up": [round(v, 3) for v in up]} if up else {})})


def _at(p):
    a = list(p.get("at") or [0, 0])
    return a + [0.0] if len(a) == 2 else a


def _local(p):
    """A function local (x, y, z) -> set frame, for a part at "at" turned by "yaw_deg"."""
    a, yaw = _at(p), float(p.get("yaw_deg") or 0.0)

    def f(x, y, z=0.0):
        rx, ry = _rot(x, y, yaw)
        return [a[0] + rx, a[1] + ry, a[2] + z]
    return f, yaw


def block(o, p):
    f, yaw = _local(p)
    o.box(p["name"], f(0, 0), p["size_m"], p.get("material", "stone"), yaw)


def deck(o, p):
    """A flat floor people stand on, its top at "at"'s height, with a rail round it."""
    f, yaw = _local(p)
    sx, sy = p["size_m"][:2]
    th = p.get("thickness_m", 0.3)
    o.box(p["name"], f(0, 0, -th), [sx, sy, th], p.get("material", "planks"), yaw, solid=False)
    h = p.get("rail_m") or 0.0
    if h:
        t, gone = RAIL_THICK_M, set(p.get("rail_open") or [])
        for side, (x, y, lx, ly) in {"north": (0, sy / 2, sx, t), "south": (0, -sy / 2, sx, t),
                                     "east": (sx / 2, 0, t, sy), "west": (-sx / 2, 0, t, sy)}.items():
            if side not in gone:
                _bulwark(o, f"{p['name']}_rail_{side}", f, yaw, x, y, lx, ly, h, p.get("rail_material", "timber"))
                ux, uy = (lx / 2, 0.0) if lx >= ly else (0.0, ly / 2)
                o.rails.append((f(x - ux, y - uy, h), f(x + ux, y + uy, h)))


RAIL_THICK_M = 0.15        # a deck's rail from its outer face to its posts' inner one
RAIL_PLANK_M = 0.2         # about how high one plank of it is
RAIL_POST_M = 1.1          # about how far apart its posts stand
RAIL_CAP_M = (0.22, 0.07)  # its cap: how wide, how thick
RAIL_LAP_M = 0.015         # every other plank stands this far out of the face: the seams are seen as shadow lines


def _bulwark(o, name, f, yaw, x, y, lx, ly, h, mat):
    """A deck's rail as it is built: planks one over another on posts that stand inboard, under a cap. As one slab
    of one colour, 20 m long and 1 m high, it read as a painted board and no picture drew planks on it (12-21).
    Every part goes by the rail's name and carries the whole's size ("whole_m": surfaces_words)."""
    along_x = lx >= ly
    ln = lx if along_x else ly
    inb = -1.0 if (y if along_x else x) > 0 else 1.0       # toward the deck's middle
    whole = [round(lx, 3), round(ly, 3), round(h, 3)]

    def part(u, v, z, su, sv, sz):                         # u along the rail, v across it (inboard +)
        cx, cy = (x + u, y + inb * v) if along_x else (x + inb * v, y + u)
        o.box(name, f(cx, cy, z), [su, sv, sz] if along_x else [sv, su, sz], mat, yaw, solid=False)
        o.structure[-1]["whole_m"] = whole

    capw, caph = RAIL_CAP_M
    body = max(h - caph, 0.05)
    n = max(1, round(body / RAIL_PLANK_M))
    skin = RAIL_THICK_M * 0.45
    for i in range(n):
        lap = RAIL_LAP_M if i % 2 else 0.0
        part(0.0, -(RAIL_THICK_M - skin) / 2 - lap / 2, body * i / n, ln, skin + lap, body / n)
    posts = max(2, round(ln / RAIL_POST_M) + 1)
    pw = RAIL_THICK_M - skin
    for i in range(posts):
        u = -ln / 2 + pw / 2 + (ln - pw) * i / (posts - 1)
        part(u, skin / 2, 0.0, pw, pw, body)
    part(0.0, 0.0, body, ln, capw, caph)
    c = f(x, y)                                            # (one solid for the whole of it, as the slab was)
    o.solids.append([round(c[0], 3), round(c[1], 3), round(lx / 2, 3), round(ly / 2, 3), round(c[2], 3),
                     round(c[2] + h, 3), round(yaw % 360, 2)])


def _panes(o, name, f, yaw, x, y, z, sz, shadow=True):
    """A window's frame and its bars over the pane (the pane's own box: sz, thin along the wall's normal). (A lit
    pane alone was a plain bright rectangle, and the drawing made a blank white panel of it, 11-28.)"""
    thin_x = sz[0] < sz[1]                    # (the pane is thin along x: its face lies in y and z)
    wide, tall, t = (sz[1] if thin_x else sz[0]), sz[2], 0.05
    d = max(sz[0], sz[1]) and (sz[0] if thin_x else sz[1]) + 0.04

    def bar(du, dz, lu, lz):
        size = [d, lu, lz] if thin_x else [lu, d, lz]
        o.box(f"{name}_bar", f(x + (0 if thin_x else du), y + (du if thin_x else 0), z + dz), size, "window_frame",
              yaw, solid=False, shadow=shadow)
    for du in (-wide / 2, 0.0, wide / 2):                         # the two sides and the middle bar
        bar(du, 0.0, t, tall)
    for dz in (0.0, tall / 2 - t / 2, tall - t):                  # sill, middle rail, head
        bar(0.0, dz, wide + t, t)


def building(o, p):
    """Four walls as one solid to the eaves, a pitched or flat roof, windows that glow or are dark."""
    f, yaw = _local(p)
    w, d, h = p["size_m"]
    n = p["name"]
    o.box(n, f(0, 0), [w, d, h], p.get("wall", "plaster"), yaw)
    roof = p.get("roof", "gable")
    if roof == "gable":
        pitch = math.radians(p.get("pitch_deg", 42))
        along_x = p.get("ridge", "x" if w >= d else "y") == "x"
        span, run = (d, w) if along_x else (w, d)          # (span: across the ridge; run: along it)
        rise = math.tan(pitch) * span / 2
        over, th = 0.35, 0.18
        slope = math.hypot(span / 2 + over, rise * (span / 2 + over) / (span / 2))
        for sgn in (-1, 1):                                # the two slopes: slabs whose long side is the ridge
            mid_s = sgn * (span / 2 + over) / 2
            mid_z = h + rise - rise * (abs(mid_s) / (span / 2))
            nrm = (0.0, sgn * math.sin(pitch), math.cos(pitch))       # (in the ridge's frame: along, across, up)
            a = (-run / 2 - over, mid_s, mid_z)
            b = (run / 2 + over, mid_s, mid_z)
            if along_x:
                p0, p1 = f(*a), f(*b)
                up = _rot(nrm[0], nrm[1], yaw) + (nrm[2],)
            else:
                p0, p1 = f(a[1], a[0], a[2]), f(b[1], b[0], b[2])
                up = _rot(nrm[1], nrm[0], yaw) + (nrm[2],)
            o.structure.append({"kind": "beam", "name": f"{n}_roof", "from": [round(v, 3) for v in p0],
                                "to": [round(v, 3) for v in p1], "size_m": [round(slope, 3), th],
                                "up": [round(v, 4) for v in up], "material": o.mat(p.get("roof_material", "slate"))})
        steps = max(3, int(rise / 0.5))                    # the gable ends: the wall carried up in steps
        for i in range(steps):
            z0 = h + rise * i / steps
            half = (span / 2) * (1 - (i + 0.5) / steps)
            sz = [run, 2 * half, rise / steps] if along_x else [2 * half, run, rise / steps]
            o.box(f"{n}_gable", f(0, 0, z0), sz, p.get("wall", "plaster"), yaw, solid=False)
        o.solids[-1][5] = round(_at(p)[2] + h + rise, 3)    # (the building's solid: as tall as its ridge)
    else:
        o.box(f"{n}_roof", f(0, 0, h), [w + 0.4, d + 0.4, 0.25], p.get("roof_material", "slate"), yaw, solid=False)
    win = p.get("windows") or {}
    rows, cols = int(win.get("rows", 0)), int(win.get("cols", 0))
    if rows and cols:
        lit = float(win.get("lit", 0.5))
        k = 0
        for side in win.get("sides") or ["south", "north", "east", "west"]:
            length = w if side in ("south", "north") else d
            for r in range(rows):
                for c in range(cols):
                    k += 1
                    u = -length / 2 + length * (c + 0.5) / cols
                    z = h * (r + 0.55) / rows - 0.6
                    glow = ((k * 7919 + len(n) * 104729) % 100) / 100.0 < lit     # (the same windows every build)
                    x, y, sz = {"south": (u, -d / 2, [0.8, 0.08, 1.1]), "north": (u, d / 2, [0.8, 0.08, 1.1]),
                                "east": (w / 2, u, [0.08, 0.8, 1.1]), "west": (-w / 2, u, [0.08, 0.8, 1.1])}[side]
                    o.box(f"{n}_window", f(x, y, max(z, 0.9)), sz, "glow_warm" if glow else "window_dark", yaw,
                          solid=False)
                    _panes(o, f"{n}_window", f, yaw, x, y, max(z, 0.9), sz)
    ds = p.get("door_side")
    if ds:
        x, y, sz = {"south": (0, -d / 2, [1.0, 0.1, 2.0]), "north": (0, d / 2, [1.0, 0.1, 2.0]),
                    "east": (w / 2, 0, [0.1, 1.0, 2.0]), "west": (-w / 2, 0, [0.1, 1.0, 2.0])}[ds]
        o.box(f"{n}_door", f(x, y, 0), sz, "timber", yaw, solid=False)


HULL_BOW_SLICES = 12       # the slices a bow narrows in (in 5 it read as a flight of steps)
HULL_STRAKE_M = 0.6        # every so far down a hull's side a strake of its planking stands out of it
HULL_STRAKE_OUT_M = 0.03   # ... this far, and this high:
HULL_STRAKE_HIGH_M = 0.3
HULL_WALE_M = (0.22, 0.07) # the rubbing strake under the deck line: how high, how far out


def _strakes(o, name, f, yaw, x, wide, long_, Dp, m):
    """The planking's lines on one length of a hull: a wale under the deck line and a strake every so far down."""
    wh, wo = HULL_WALE_M
    o.box(name, f(x, 0, -0.1 - wh), [long_, wide + 2 * wo, wh], m, yaw, solid=False)
    z = -0.1 - wh - HULL_STRAKE_M
    while z - HULL_STRAKE_HIGH_M > -Dp:
        o.box(name, f(x, 0, z - HULL_STRAKE_HIGH_M), [long_, wide + 2 * HULL_STRAKE_OUT_M, HULL_STRAKE_HIGH_M], m,
              yaw, solid=False)
        z -= HULL_STRAKE_M


def hull(o, p):
    """A ship's body, its deck line at "at"'s height: a straight middle and a bow that narrows, pointed at +x; its
    planking's strakes stand out of its sides (a smooth black slab read as a wall, 12-21)."""
    f, yaw = _local(p)
    L, B, Dp = p["length_m"], p["beam_m"], p.get("depth_m", 4.0)
    m = p.get("material", "tarred_timber")
    mid = L * 0.7
    o.box(p["name"], f(-(L - mid) / 2, 0, -Dp), [mid, B, Dp - 0.05], m, yaw, solid=False)
    _strakes(o, p["name"], f, yaw, -(L - mid) / 2, B, mid, Dp, m)
    bow, n_ = L - mid, HULL_BOW_SLICES
    for i in range(n_):                                     # (the bow in slices, each narrower)
        x0 = -L / 2 + mid + bow * i / n_
        wd = max(B * (1 - ((i + 0.5) / n_) ** 1.6), 0.4)
        o.box(f"{p['name']}_bow", f(x0 + bow / n_ / 2, 0, -Dp), [bow / n_, wd, Dp - 0.05], m, yaw, solid=False)
        _strakes(o, f"{p['name']}_bow", f, yaw, x0 + bow / n_ / 2, wd, bow / n_, Dp, m)


MAST_PARTS = ((0.0, 0.46, 1.0), (0.42, 0.76, 0.72), (0.72, 1.0, 0.48))   # from, to (of its height), how thick
MAST_PARTS_LOW = ((0.0, 0.64, 1.0), (0.6, 1.0, 0.66))                    # ... of a mast no higher than MAST_LOW_M
MAST_LOW_M = 10.0
MAST_HOOP_M = 1.5          # an iron hoop every so far up the lower mast
SHROUDS = 4                # the shrouds on each side of a mast, their feet this far apart along the rail:
SHROUD_FOOT_M = 0.55
RATLINE_M = 0.45           # the rungs across them, this far apart


def mast(o, p):
    """A mast as it is made: a lower mast, a topmast and a topgallant, each thinner and stepped before the head of
    the one under it, a top where the first two meet, iron hoops, yards thinner at their arms, and with "shrouds"
    [half the beam, the rail's height] the shrouds to each rail with their ratlines. One pole of one thickness
    from deck to truck read as a pipe (12-21)."""
    f, yaw = _local(p)
    H, d = p["height_m"], p.get("diameter_m", 0.5)
    n, m = p["name"], p.get("material", "timber")
    parts = MAST_PARTS if H > MAST_LOW_M else MAST_PARTS_LOW
    x = 0.0
    for i, (a, b, k) in enumerate(parts):
        if i:
            x += d * (parts[i - 1][2] + k) / 2          # (stepped before the one under it)
        o.pole(n, f(x, 0, H * a), f(x, 0, H * b), round(d * k, 3), m)
        if i:                                           # the cap that holds it to the head under it
            o.box(n, f(x - d * k / 2, 0, H * parts[i - 1][1] - 0.12), [d * (parts[i - 1][2] + k) * 1.25, d * 1.3, 0.12],
                  m, yaw, solid=False)
    o.pole(n, f(0, 0, 0), f(0, 0, 0.2), round(d * 1.3, 3), m)                      # its collar at the deck
    z = MAST_HOOP_M
    while z < H * parts[0][1] - 0.5:
        o.pole(f"{n}_hoop", f(0, 0, z), f(0, 0, z + 0.06), round(d * 1.06, 3), "iron")
        z += MAST_HOOP_M
    top_z = H * parts[1][0]
    top_w = max(1.0, d * 3.2)
    if H > MAST_LOW_M:
        o.box(f"{n}_top", f(d * 0.4, 0, top_z), [top_w * 0.8, top_w, 0.08], m, yaw, solid=False)
        for k in (-1, 1):                               # the crosstrees where the topgallant is stepped
            o.box(f"{n}_top", f(x + k * d * 0.3, 0, H * parts[2][0]), [0.1, top_w * 0.7, 0.08], m, yaw, solid=False)
    a = _at(p)
    o.solids.append([round(a[0], 3), round(a[1], 3), d / 2, d / 2, round(a[2], 3), round(a[2] + H, 3), 0.0])
    for y_ in p.get("yards") or []:
        z, ln = y_["z_m"], y_["length_m"]
        yx = next(xx for (a_, b_, k_), xx in zip(parts, _mast_xs(parts, d)) if z <= H * b_ + 1e-6) + 0.2
        o.pole(f"{n}_yard", f(yx, -ln / 4, z), f(yx, ln / 4, z), 0.22, "timber")
        for k in (-1, 1):                               # (its arms thinner)
            o.pole(f"{n}_yard", f(yx, k * ln / 4, z), f(yx, k * ln / 2, z), 0.15, "timber")
        if y_.get("sail") == "furled":
            # (a furled sail is a thin roll lashed under its yard: half a metre thick, it read as a white pipe, 12-15)
            o.pole(f"{n}_sail", f(yx, -ln * 0.46, z - 0.2), f(yx, ln * 0.46, z - 0.2), FURLED_M, "canvas")
        elif y_.get("sail") == "set":
            dz = y_.get("drop_m", 5.0)
            o.beam(f"{n}_sail", f(yx + 0.05, 0, z - 0.3), f(yx + 0.05, 0, z - 0.3 - dz), [ln * 0.92, 0.06], "canvas")
    for s in p.get("stays") or []:
        o.pole(f"{n}_stay", f(x, 0, H * 0.92), list(s), 0.05, "rope")
    sh = p.get("shrouds")
    if sh and H > MAST_LOW_M:
        hb, rz = float(sh[0]), float(sh[1])
        for k in (-1, 1):
            head = (d * 0.4, k * top_w / 2, top_z)
            feet = [(-(i + 0.5) * SHROUD_FOOT_M, k * hb, rz) for i in range(SHROUDS)]
            for ft in feet:
                o.pole(f"{n}_shroud", f(*ft), f(*head), 0.04, "rope")
            z = rz + 0.6
            while z < top_z - 1.0:                      # a ratline from the first shroud to the last, at one height
                t = (z - rz) / (top_z - rz)
                ends = [tuple(ft[j] + (head[j] - ft[j]) * t for j in range(3)) for ft in (feet[0], feet[-1])]
                o.pole(f"{n}_ratline", f(*ends[0]), f(*ends[1]), 0.025, "rope")
                z += RATLINE_M


def _mast_xs(parts, d) -> list:
    """How far before the mast's foot each of its parts stands."""
    xs, x = [], 0.0
    for i, (_a, _b, k) in enumerate(parts):
        if i:
            x += d * (parts[i - 1][2] + k) / 2
        xs.append(x)
    return xs


def pole(o, p):
    o.pole(p["name"], _at(p), p["to"], p.get("diameter_m", 0.15), p.get("material", "timber"))


def lamp(o, p):
    f, _ = _local(p)
    H = p.get("height_m", 3.0)
    # its head: a flame in a holder (a torch, a cresset, a fire basket on a post) or a glass globe. A plan the
    # model wrote that does not say has a flame: a white glass globe on an iron post stood in a field of 4 BC (12-01)
    head = p.get("head") or ("flame" if o.written else "globe")
    if head == "flame":
        o.pole(p["name"], f(0, 0, 0), f(0, 0, H), 0.09, "timber")
        o.ball(f"{p['name']}_holder", f(0, 0, H), 0.24, "iron", size=[0.24, 0.24, 0.12])
        o.ball(f"{p['name']}_head", f(0, 0, H + 0.13), 0.14, "glow_flame", size=[0.12, 0.12, 0.24])
    else:
        o.pole(p["name"], f(0, 0, 0), f(0, 0, H), 0.1, "iron")
        o.ball(f"{p['name']}_head", f(0, 0, H + 0.15), 0.3, "glow_lamp")
    o.lights.append({"type": "point", "position": [round(v, 3) for v in f(0, 0, H + 0.15)],
                     "lumens": p.get("lumens", 1200), "kelvin": p.get("kelvin", 2400), "radius_m": p.get("radius_m", 14),
                     "source_radius_m": 0.12, "shadows": bool(p.get("shadows", True))})


def lights(o, p):
    """A string of small lamps hanging between two points; every `light_every`-th one also lights the place."""
    a, b = p["from"], p["to"]
    n, sag = int(p.get("count", 12)), p.get("sag_m", 0.6)
    o.used.add("glow_lamp")
    for i in range(n):
        t = (i + 0.5) / n
        c = [a[j] + (b[j] - a[j]) * t for j in range(3)]
        c[2] -= sag * 4 * t * (1 - t)
        o.ball(p["name"], c, p.get("bulb_m", 0.12), "glow_lamp")
        if p.get("light_every") and i % int(p["light_every"]) == int(p["light_every"]) // 2:
            o.lights.append({"type": "point", "position": [round(v, 3) for v in c], "lumens": p.get("lumens", 300),
                             "kelvin": 2500, "radius_m": 9, "source_radius_m": 0.06, "shadows": False})


def bench(o, p):
    """A plain bench: a seat board on two ends. "size_m": [length, depth, seat height]."""
    f, yaw = _local(p)
    ln, dp, h = p.get("size_m") or (1.6, 0.4, 0.45)
    m = p.get("material", "timber")
    o.box(p["name"], f(0, 0, h - 0.06), [ln, dp, 0.06], m, yaw, solid=False)
    for sx in (-1, 1):
        o.box(f"{p['name']}_end", f(sx * (ln / 2 - 0.08), 0, 0), [0.08, dp * 0.9, h - 0.06], m, yaw, solid=False)
    a = _at(p)
    o.solids.append([round(a[0], 3), round(a[1], 3), ln / 2, dp / 2, round(a[2], 3), round(a[2] + h, 3), round(yaw % 360, 2)])


def table(o, p):
    """A table: a top on four legs. "size_m": [length, width, height]."""
    f, yaw = _local(p)
    ln, wd, h = p.get("size_m") or (1.6, 0.8, 0.76)
    m = p.get("material", "timber")
    o.box(p["name"], f(0, 0, h - 0.05), [ln, wd, 0.05], m, yaw, solid=False)
    for sx in (-1, 1):
        for sy in (-1, 1):
            o.box(f"{p['name']}_leg", f(sx * (ln / 2 - 0.08), sy * (wd / 2 - 0.08), 0), [0.07, 0.07, h - 0.05], m, yaw,
                  solid=False)
    a = _at(p)
    o.solids.append([round(a[0], 3), round(a[1], 3), ln / 2, wd / 2, round(a[2], 3), round(a[2] + h, 3), round(yaw % 360, 2)])


def barrel(o, p):
    f, _ = _local(p)
    h, d = p.get("height_m", 0.9), p.get("diameter_m", 0.6)
    o.pole(p["name"], f(0, 0, 0), f(0, 0, h), d, p.get("material", "timber"))
    a = _at(p)
    o.solids.append([round(a[0], 3), round(a[1], 3), d / 2, d / 2, round(a[2], 3), round(a[2] + h, 3), 0.0])


def garland(o, p):
    """A swag of greenery hung between two points: a dark rope of overlapping sprigs, each drawn out along the swag
    and leant with it, berries in small clusters and a red bow at each end. (Built as a string of green balls a
    fist wide, with a red ball every fifth, it was drawn as a row of baubles on both ships' rails, 12-14.)"""
    a, b = p["from"], p["to"]
    ln = math.dist(a, b)
    if ln < 1e-6:
        return
    sag = float(p.get("sag_m", 0.25))
    thick = float(p.get("thick_m", 0.2))
    r = _rnd(p["name"])

    def at(t):
        c = [a[j] + (b[j] - a[j]) * t for j in range(3)]
        c[2] -= sag * 4 * t * (1 - t)
        return c

    def along(t):
        c0, c1 = at(max(0.0, t - 0.01)), at(min(1.0, t + 0.01))
        d = [c1[j] - c0[j] for j in range(3)]
        n = math.sqrt(sum(v * v for v in d)) or 1.0
        return [v / n for v in d]

    segs = max(2, int(ln / 0.5))                           # the rope under the sprigs, so no light shows through
    for i in range(segs):
        o.pole(f"{p['name']}_rope", at(i / segs), at((i + 1) / segs), round(thick * 0.45, 3), "conifer")
    # (thin dark sprigs, many: fist-wide ones of the kit's bright green read as a string of green balloons under a
    # cabin's beams, 12-15)
    step = max(0.03, float(p.get("step_m", thick * 0.22)))
    n = max(6, int(ln / step))
    side = [-(b[1] - a[1]) / ln, (b[0] - a[0]) / ln, 0.0]   # across the swag, level
    for i in range(n):
        t = (i + r()) / n
        c = at(t)
        u = along(t)
        off = (r() - 0.5) * thick * 0.5
        dz = (r() - 0.7) * thick * 0.4                     # (more below the rope than above: sprigs hang)
        c = [c[0] + side[0] * off, c[1] + side[1] * off, c[2] + dz]
        w = thick * (0.14 + 0.12 * r())
        lean = [u[j] + (r() - 0.5) * 1.1 for j in range(3)]
        r()
        o.ball(p["name"], c, round(w * 4.5, 3), "conifer", size=[w, w, w * 4.5], up=lean)
    if p.get("berries", True):
        every = max(0.3, float(p.get("berry_m", 0.7)))
        for k in range(max(1, int(ln / every))):
            c = at((k + 0.5) / max(1, int(ln / every)))
            for _ in range(3):
                o.ball(f"{p['name']}_berry", [c[0] + (r() - 0.5) * thick * 0.4, c[1] + (r() - 0.5) * thick * 0.4,
                                               c[2] - thick * (0.2 + 0.2 * r())], 0.035, "berry_red")
    if p.get("bows", True):
        for c in (at(0.0), at(1.0)):
            _bow(o, f"{p['name']}_bow", c, thick, side)


def _bow(o, name, c, thick, side):
    """A ribbon bow at a point: two loops out to the sides and two tails hanging down."""
    w = max(0.08, thick * 0.6)
    for sgn in (-1, 1):
        lc = [c[0] + side[0] * sgn * w * 0.5, c[1] + side[1] * sgn * w * 0.5, c[2] + w * 0.1]
        o.ball(name, lc, round(w, 3), "ribbon_red", size=[w * 0.35, w * 0.35, w],
               up=[side[0] * sgn, side[1] * sgn, 0.4])
        o.pole(name, c, [c[0] + side[0] * sgn * w * 0.35, c[1] + side[1] * sgn * w * 0.35, c[2] - w * 1.6],
               round(w * 0.22, 3), "ribbon_red")
    o.ball(name, c, round(w * 0.3, 3), "ribbon_red")


def star(o, p):
    """A paper star hung at a point: a small glowing heart with rays in the plane it is seen in."""
    c = _at(p)
    d = p.get("diameter_m", 0.45)
    yaw = math.radians(float(p.get("yaw_deg") or 0.0))
    ux, uy = math.cos(yaw), math.sin(yaw)
    o.ball(p["name"], c, round(d * 0.45, 3), "paper_gold")
    # (a flat square behind the ball was what a camera saw: a glowing sheet, 11-29)
    for i in range(5):
        a = math.radians(90 + 72 * i)
        r = d * 0.75
        o.pole(f"{p['name']}_ray", c, [c[0] + ux * math.cos(a) * r, c[1] + uy * math.cos(a) * r, c[2] + math.sin(a) * r],
               round(d * 0.16, 3), "paper_gold")


def lantern(o, p):
    """A small lamp hung at a point or standing on something there: a dark holder, a small flame, and its light.
    (A lit box a hand wide stood in a close room as a glaring white cube, 11-30.)"""
    c = _at(p)
    o.ball(p["name"], [c[0], c[1], c[2] - 0.06], 0.2, p.get("material", "iron"), size=[0.2, 0.2, 0.09])
    o.ball(f"{p['name']}_flame", [c[0], c[1], c[2] + 0.03], 0.06, "glow_flame", size=[0.05, 0.05, 0.1])
    o.lights.append({"type": "point", "position": [round(v, 3) for v in c], "lumens": p.get("lumens", 700),
                     "kelvin": p.get("kelvin", 2300), "radius_m": p.get("radius_m", 9), "source_radius_m": 0.08,
                     "shadows": bool(p.get("shadows", False))})


HILL_FLAT = 6.0            # a rise is at least this many times as wide as it is high
HILL_DOMES = 5             # the rounded rises one hill is made of, side by side along its length
STAR_R_M = 900.0           # how far off the stars of a night sky hang
SCATTER_MID_M = 5.0        # a scattered thing stands at least this far from the middle of the stage, where the
SCATTER_SPOT_M = 2.0       # people are, and this far from every spot a thing of the place stands on


def _rnd(name):
    """Numbers in 0..1 from a part's name: the same scatter at every build."""
    seed = [sum(ord(c) * (i + 1) for i, c in enumerate(name)) or 1]

    def r():
        seed[0] = (seed[0] * 1103515245 + 12345) % 2147483648
        return seed[0] / 2147483648.0
    return r


def _scatter(o, p, n):
    """n points over a part's "area" [[x, y], [x, y]], none where the people or the place's own things stand."""
    (x0, y0), (x1, y1) = [list(v)[:2] for v in p["area"]]
    z = (list(p.get("at") or [0, 0, 0]) + [0.0, 0.0])[2]
    r, out, tries = _rnd(p["name"]), [], 0
    while len(out) < n and tries < n * 30:
        tries += 1
        x, y = x0 + (x1 - x0) * r(), y0 + (y1 - y0) * r()
        if any(math.hypot(x - k[0], y - k[1]) < k[2] for k in o.keep):
            continue
        out.append((x, y, z, r))
    return out


RISE_SINK = 1.5            # how far under the ground a rise's ball is sunk, in rise heights: only its low cap shows


def _dome(o, name, c, width, height, mat, depth=None):
    """A rounded rise `width` (by `depth`) across at the ground and `height` high: the low cap of a flattened ball
    sunk in the ground, so its edge meets the ground at a slope. (The upper half of a ball met it upright: far
    hills stood behind a field as great boulders, 11-29.)"""
    up = height * (1 + RISE_SINK)                                  # the ball's half height
    k = 1 / math.sqrt(1 - (RISE_SINK / (1 + RISE_SINK)) ** 2)      # its width, for `width` where it meets the ground
    o.ball(name, [c[0], c[1], c[2] - height * RISE_SINK], round(width * k, 3), mat,
           size=[width * k, (depth or width) * k, 2 * up])


def rise(o, p):
    """One rounded rise of the land ("size_m": [across, deep, high]); what grows stands on it (land_z)."""
    sx, sy, sz = p["size_m"]
    c = _at(p)
    _dome(o, p["name"], [c[0], c[1], 0.0], sx, sz, p.get("material", "grass"), depth=sy)
    o.rises.append((c[0], c[1], sx / 2, sy / 2, sz))
    if sz > RISE_STOPS_M:                  # (high land stops a camera where it stands higher than a head)
        k = math.sqrt(max(0.0, 1 - RISE_STOPS_M / sz))
        o.solids.append([round(c[0], 3), round(c[1], 3), round(sx / 2 * k, 3), round(sy / 2 * k, 3), 0.0, round(sz, 3), 0.0])
        o.land.append(o.solids[-1])


RISE_STOPS_M = 1.6


def land_z(o, x, y):
    """How high the land stands at a point: the highest of its rises there (each the low cap of a sunk ball)."""
    z = 0.0
    for cx, cy, a, b, h in o.rises:
        k = 1 / math.sqrt(1 - (RISE_SINK / (1 + RISE_SINK)) ** 2)
        q = 1 - ((x - cx) / (a * k)) ** 2 - ((y - cy) / (b * k)) ** 2
        if q > 0:
            z = max(z, h * (1 + RISE_SINK) * math.sqrt(q) - h * RISE_SINK)
    return z


# what grows or lies, by its form, as the things of one 4 m tile when it stands thick: (how many, each one's width
# least and most, its height least and most, a low bed under them as a share of the tile or None)
# (no form stands on a bed: the crop's 0.55 m boxes under pegs a hand thick read as blocks and pegs, never a field,
# 12-02; tools/tests/test_cover_shapes_1202.py holds every form to thin things and no bed)
TILES = {"crop": (6, (0.5, 0.9), (0.9, 1.3), None), "grass": (10, (0.4, 0.8), (0.35, 0.7), None),
         "straw": (5, (0.9, 1.7), (0.05, 0.09), None), "bush": (2, (0.8, 1.6), (0.5, 1.1), None),
         "stones": (3, (0.3, 0.9), (0.2, 0.5), None), "snow": (8, (0.35, 1.0), (0.02, 0.035), None)}     # (fewer and larger, a quay's drifts read as white plates, 12-15)
SNOW_ON_M = 0.2            # snow lies on what is built no higher than this (a quay's slab), never under what stands
TILE_KINDS = 3             # how many different tiles of a form are made; each clone is one of them, turned
FURLED_M = 0.28            # how thick a furled sail's roll is under its yard
LOW_M = 0.3                # on the stage and by a spot nothing grows higher than this (the people stand there)
THIN = 0.45                # of a thick cover's clones, the share a thin one keeps
COVER_MOST = 900           # the clones one cover may hold
BLADES = 5                 # the blades of one tuft of grass, fanned from its root
BLADE_M = 0.05             # a blade's width on a 4 m tile
CROP_STALKS = 5            # the stalks of one clump of a standing crop
STALKS = 6                 # the cut stalks lying by one patch of straw


def _thing(form, r, x, y, w, h, wide):
    """One thing of a tile, as plain shapes round the tile's middle: ("ball", [x, y, z], [w, w, h], up or None) and
    ("pole", [x, y, z], [x, y, z], d). Heights are the thing's own: a clone on low ground presses them down."""
    out = []
    if form == "grass":            # a tuft: a low root mass and blades fanned out of it
        # (its root in a flat patch of its own litter: the ground between tufts is not swept bare)
        # (barely proud of the ground: thicker, each patch stood as a plate with a rim of shadow)
        r(), r()                           # (no flat patch under a tuft: however thin, it stood as a plate, 12-01)
        for i in range(BLADES):
            a, lean = 2 * math.pi * (i + r()) / BLADES, 0.15 + 0.6 * r()
            ln = h * (0.7 + 0.6 * r())
            u = [math.cos(a) * lean, math.sin(a) * lean, 1.0]
            k = math.sqrt(sum(v * v for v in u))
            u = [v / k for v in u]
            out.append(("ball", [x + u[0] * ln * 0.45, y + u[1] * ln * 0.45, u[2] * ln * 0.45],
                        [BLADE_M * wide, BLADE_M * wide, ln], u))
    elif form == "straw":          # strewn: a flat patch and cut stalks lying by it, every way
        r()                                # (no flat patch: the stalks alone lie strewn)
        for _ in range(STALKS):
            a, ln = 2 * math.pi * r(), w * (0.5 + 0.5 * r())
            cx, cy = x + (r() - 0.5) * w, y + (r() - 0.5) * w
            dx, dy = math.cos(a) * ln / 2, math.sin(a) * ln / 2
            out.append(("pole", [cx - dx, cy - dy, 0.03], [cx + dx, cy + dy, 0.05 + 0.06 * r()], 0.05 * wide))
    elif form == "crop":           # a clump of standing stalks, each with its ear: thin, upright, nodding a little
        # (one stalk a fifth of a metre thick under a ball for its ear stood as a peg with a knob, 12-02)
        for _ in range(CROP_STALKS):
            cx, cy = x + (r() - 0.5) * w * 0.6, y + (r() - 0.5) * w * 0.6
            u = [(r() - 0.5) * 0.25, (r() - 0.5) * 0.25, 1.0]
            k = math.sqrt(sum(v * v for v in u))
            u = [v / k for v in u]
            ln = h * (0.8 + 0.3 * r())
            out.append(("ball", [cx + u[0] * ln / 2, cy + u[1] * ln / 2, u[2] * ln / 2],
                        [BLADE_M * 0.6 * wide, BLADE_M * 0.6 * wide, ln], u))
            out.append(("ball", [cx + u[0] * ln * 0.93, cy + u[1] * ln * 0.93, u[2] * ln * 0.93],
                        [BLADE_M * 1.2 * wide, BLADE_M * 1.2 * wide, ln * 0.16], u))
    elif form == "bush":           # a low bush: a few rounded masses grown into one
        out.append(("ball", [x, y, h * 0.4], [w, w, h], None))
        for i in range(2):
            a = 2 * math.pi * (i + r()) / 2
            out.append(("ball", [x + math.cos(a) * w * 0.35, y + math.sin(a) * w * 0.35, h * 0.3],
                        [w * 0.65, w * 0.65, h * 0.7], None))
    elif form == "snow":           # a thin drift lying on the ground: a few flat patches run into one
        for _ in range(2 + int(r() * 2)):
            a, d_ = 2 * math.pi * r(), w * 0.3 * r()
            out.append(("ball", [x + math.cos(a) * d_, y + math.sin(a) * d_, 0.0],
                        [w * (0.5 + 0.5 * r()), w * (0.35 + 0.4 * r()), h], None))
    else:                          # a stone, sunk a little
        out.append(("ball", [x, y, h * 0.3], [w, w * (0.7 + 0.3 * r()), h * 1.4], None))
    return out


FAR_WIDE = 3.0


def _tile(form, side, seed, wide, high, times=1):
    """One tile: its things (each a list of shapes, with the thing's middle and height), and its bed's height or
    None. `wide` and `high`: a far tile's things are larger masses."""
    n, ws, hs, bed = TILES[form]
    r = _rnd(f"tile|{form}|{seed}")
    out = []
    for _ in range(n * times):
        x, y = (r() - 0.5) * side * 0.8, (r() - 0.5) * side * 0.8
        w, h = (ws[0] + (ws[1] - ws[0]) * r()) * wide, (hs[0] + (hs[1] - hs[0]) * r()) * high
        out.append((x, y, w, h, _thing(form, r, 0.0, 0.0, w, h, wide)))
    return out, bed


def _turned(v, turn):
    x, y = v[0], v[1]
    for _ in range(turn):
        x, y = -y, x
    return [x, y] + list(v[2:])


def cover(o, p):
    """What grows over a stretch of land: a few tiles built once and cloned over it on a grid, each clone one of
    the tiles turned by quarter turns, standing on the land's own height. The stretch is a ring round the stage
    ("ring_m": from and to, beyond a stage "stage_m" wide and deep) between two bearings ("bearing_deg").
    Nothing of it stops anyone; on the stage it stays low, and no clone stands where a solid or a spot is."""
    form = p.get("form") if p.get("form") in TILES else "grass"
    side = float(p.get("tile_m", 4.0))
    # (far tiles: fewer, larger masses, not as much higher; never more than FAR_WIDE: a wider tile holds more)
    wide = min(side / 4.0, FAR_WIDE) if p.get("far") else 1.0
    high = math.sqrt(wide)
    tiles = [_tile(form, side, i, wide, high, int(round((side / (4.0 * wide)) ** 2))) for i in range(TILE_KINDS)]
    sw, sd = [float(v) / 2 for v in (p.get("stage_m") or [0, 0])[:2]]
    r0, r1 = [float(v) for v in p["ring_m"]]               # (how far beyond the stage's edge; from 0: the stage too)
    a0, a1 = [float(v) for v in p["bearing_deg"]]
    m, r, n = p.get("material", "dry_grass"), _rnd(p["name"]), 0
    built = [q for q in o.solids if not any(q is g for g in o.land)]
    snow = form == "snow"
    if snow:                               # (snow lies on a low slab as on the ground, and on no water)
        built = [q for q in built if q[5] > SNOW_ON_M]
    k = int((max(sw, sd) + r1) // side) + 1
    for i in range(-k, k):
        for j in range(-k, k):
            x, y = (i + 0.5) * side, (j + 0.5) * side
            off = max(abs(x) - sw, abs(y) - sd)
            a = math.degrees(math.atan2(y, x))
            if not any(a0 <= a + t < a1 for t in (-360.0, 0.0, 360.0)):
                continue
            if not (r0 <= off < r1 or (off < 0 and r0 == 0)):
                continue
            pick, turn = r(), int(r() * 4)
            if p.get("thick") != "thick" and r() > THIN:
                continue
            if n >= COVER_MOST:
                return
            things, bed = tiles[int(pick * TILE_KINDS) % TILE_KINDS]
            on_stage = abs(x) <= sw + side / 2 and abs(y) <= sd + side / 2
            n += 1
            if bed and not on_stage:
                z = land_z(o, x, y)
                if not any(abs(x - s[0]) < s[2] + side / 2 and abs(y - s[1]) < s[3] + side / 2 for s in built):
                    o.box(p["name"], [x, y, z - 0.3], [side, side, bed * high + 0.3], m, solid=False)
            for dx, dy, w, h, shapes in things:
                dx, dy = _turned([dx, dy], turn)
                px, py = x + dx, y + dy
                if any(abs(px - s[0]) < s[2] + w / 2 and abs(py - s[1]) < s[3] + w / 2 for s in built):
                    continue
                if snow and o.dry is not None and not any(abs(px - c[0]) <= c[2] - w / 2 and abs(py - c[1]) <= c[2] - w / 2
                                                          for c in o.dry):
                    continue
                if any(math.hypot(px - q[0], py - q[1]) < q[2] * 0.4 for q in o.keep):
                    continue
                low = on_stage or any(math.hypot(px - q[0], py - q[1]) < q[2] for q in o.keep)
                kz = min(1.0, LOW_M / h) if low else 1.0   # (pressed low where the people stand)
                z = land_z(o, px, py)
                for sh in shapes:          # (each shape is given round the thing's own root)
                    if sh[0] == "pole":
                        a_, b_ = _turned(sh[1], turn), _turned(sh[2], turn)
                        o.pole(p["name"], [px + a_[0], py + a_[1], z + a_[2] * kz], [px + b_[0], py + b_[1], z + b_[2] * kz],
                               round(sh[3], 3), m)
                    else:
                        c, sz = _turned(sh[1], turn), sh[2]
                        up = _turned(sh[3], turn) if sh[3] else None
                        o.ball(p["name"], [px + c[0] * kz, py + c[1] * kz, z + c[2] * kz], round(sz[0], 3), m,
                               size=[sz[0], sz[1], sz[2] * kz], up=up)


def hill(o, p):
    f, yaw = _local(p)
    sx, sy, sz = p["size_m"]
    # far land: rounded rises side by side along its length, each its own height (a mound of steps read as a
    # flight of giant stairs behind a field, 11-29)
    # (a ball's own widths are unturned: a hill turned by "yaw_deg" keeps its middle and stands unturned)
    long_x = sx >= sy
    ln, wd = (sx, sy) if long_x else (sy, sx)
    # rolling land is far wider than it is high: asked 40 m high on 100 m, each rise stood as a great dome (11-29)
    sz = min(sz, wd / HILL_FLAT)
    n = 1 if ln < 1.4 * wd else HILL_DOMES
    r = _rnd(p["name"])
    for i in range(n):
        t = 0.0 if n == 1 else (i / (n - 1) - 0.5) * ln * 0.7
        k = 1.0 if n == 1 else 0.55 + 0.45 * r()
        along = ln if n == 1 else ln * 0.55
        c = f(t, 0) if long_x else f(0, t)
        c[2] = min(c[2], 0.0)              # (a rise stands on the ground: lifted, its under half hung in the air)
        _dome(o, p["name"], c, along if long_x else wd, sz * k, p.get("material", "grass"),
              depth=wd if long_x else along)


def _tree(o, name, c, h, form, r):
    d = max(0.12, 0.05 * h)
    if form == "bare":
        o.pole(name, c, [c[0], c[1], c[2] + h * 0.7], d, "timber")
        for i in range(4):
            a = math.radians(90 * i + 40 * r())
            o.pole(f"{name}_branch", [c[0], c[1], c[2] + h * (0.45 + 0.08 * i)],
                   [c[0] + math.cos(a) * h * 0.3, c[1] + math.sin(a) * h * 0.3, c[2] + h * (0.8 + 0.05 * i)],
                   d * 0.5, "timber")
    elif form == "tall":                   # a fir: tiers of drooping cones, each narrower, on a short trunk
        # (one ball over another stood as a stack of green beads, lollipops along a ship's shore, 12-14)
        o.pole(name, c, [c[0], c[1], c[2] + h * 0.3], d, "timber")
        tiers = 5
        for i in range(tiers):
            z = h * (0.12 + 0.15 * i)
            w = h * (0.46 - 0.075 * i) * (0.9 + 0.2 * r())
            o.cone(f"{name}_crown", [c[0], c[1], c[2] + z], round(w, 3), round(h - z if i == tiers - 1 else h * 0.32, 3),
                   "conifer")
    else:                                  # a broad crown: limbs forking from the trunk, each under its own mass
        # (one ball with three more sunk in it stood as a ball on a post, and a key drawn near its engine frame
        # painted balls on posts along a temple court, 12-28: the crown is wider than high and uneven, its masses
        # apart enough to show against the sky, the limbs seen under them)
        o.pole(name, c, [c[0], c[1], c[2] + h * 0.5], d, "timber")
        n = 5
        for i in range(n):
            a = math.radians(360.0 * i / n + 50 * r())
            out = h * (0.2 + 0.14 * r())
            top = [c[0] + math.cos(a) * out, c[1] + math.sin(a) * out, c[2] + h * (0.6 + 0.14 * r())]
            o.pole(f"{name}_limb", [c[0], c[1], c[2] + h * (0.34 + 0.1 * r())], top, d * 0.45, "timber")
            w = h * (0.3 + 0.14 * r())
            o.ball(f"{name}_crown", [top[0], top[1], top[2] + w * 0.15], round(w, 3), "greenery",
                   size=[w, w * (0.8 + 0.3 * r()), w * (0.55 + 0.2 * r())])
        w = h * 0.34
        o.ball(f"{name}_crown", [c[0], c[1], c[2] + h - w * 0.3], round(w, 3), "greenery", size=[w, w, w * 0.6])
    o.solids.append([round(c[0], 3), round(c[1], 3), d, d, round(c[2], 3), round(c[2] + h, 3), 0.0])


BUSH_BELOW_M = 1.5         # a "tree" lower than this is a bush: no trunk, rounded masses from the ground


def _bush(o, name, c, h, r):
    w = h * (1.2 + 0.6 * r())
    o.ball(name, [c[0], c[1], c[2] + h * 0.4], round(w, 3), "scrub", size=[w, w, h])
    for i in range(2):
        a = 2 * math.pi * (i + r()) / 2
        o.ball(name, [c[0] + math.cos(a) * w * 0.35, c[1] + math.sin(a) * w * 0.35, c[2] + h * 0.3],
               round(w * 0.65, 3), "scrub", size=[w * 0.65, w * 0.65, h * 0.7])


def _grown(o, name, c, h, form, r):
    c = [c[0], c[1], max(c[2], land_z(o, c[0], c[1]))]     # (on the land where it rises)
    if h < BUSH_BELOW_M:
        _bush(o, name, c, h, r)
    else:
        _tree(o, name, c, h, form, r)


def tree(o, p):
    _grown(o, p["name"], _at(p), float(p.get("height_m", 6.0)), p.get("form", "broad"), _rnd(p["name"]))


def _range(v, lo, hi):
    return (float(v[0]), float(v[1])) if isinstance(v, list) and len(v) == 2 else \
        (float(v), float(v)) if isinstance(v, (int, float)) else (lo, hi)


def trees(o, p):
    lo, hi = _range(p.get("height_m"), 4.0, 8.0)
    for x, y, z, r in _scatter(o, p, int(p.get("count", 8))):
        _grown(o, p["name"], [x, y, z], lo + (hi - lo) * r(), p.get("form", "broad"), r)


def _rock(o, name, c, w, mat):
    o.ball(name, [c[0], c[1], c[2] + w * 0.15], round(w, 3), mat)       # (sunk: a third of it under the ground)
    if w > 0.5:
        o.solids.append([round(c[0], 3), round(c[1], 3), w * 0.45, w * 0.45, round(c[2], 3), round(c[2] + w * 0.65, 3), 0.0])


def _one_size(v, default: float = 1.0) -> float:
    """A size given as one number, or as several ([w, d, h] or [least, most]): the largest (a plan gave a rock's
    size as [w, d, h], the build failed on it three times, and a ship's deck was built without its world, 12-14)."""
    if isinstance(v, (list, tuple)):
        nums = [float(x) for x in v if isinstance(x, (int, float))]
        return max(nums) if nums else default
    return float(v if v is not None else default)


def rock(o, p):
    sz = p.get("size_m", 1.0)
    nums = [float(x) for x in sz if isinstance(x, (int, float))] if isinstance(sz, (list, tuple)) else []
    if len(nums) == 3 and max(nums) > 0:
        # (a rock given its size every way is that shape, sunk a third: taken at its largest, a shoreline's
        # 150 x 25 x 4 m granite stood as a ball 150 m across, a great white dome beside a ship's deck, 12-14)
        c = _at(p)
        w, d, h = nums
        o.ball(p["name"], [c[0], c[1], c[2] + h * 0.15], round(max(nums), 3), p.get("material", "stone"),
               size=[w, d, h])
        if max(w, d) > 0.5:
            o.solids.append([round(c[0], 3), round(c[1], 3), w * 0.45, d * 0.45, round(c[2], 3),
                             round(c[2] + h * 0.65, 3), 0.0])
        return
    _rock(o, p["name"], _at(p), _one_size(sz), p.get("material", "stone"))


def rocks(o, p):
    lo, hi = _range(p.get("size_m"), 0.5, 1.6)
    for x, y, z, r in _scatter(o, p, int(p.get("count", 8))):
        _rock(o, p["name"], [x, y, max(z, land_z(o, x, y))], lo + (hi - lo) * r(), p.get("material", "stone"))


def _line(p):
    a, b = (list(p["from"]) + [0.0])[:3], (list(p["to"]) + [0.0])[:3]
    ln = math.hypot(b[0] - a[0], b[1] - a[1])
    return a, b, ln, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) if ln else 0.0


def wall(o, p):
    """A low wall along a line (a field wall, a garden wall, a parapet)."""
    a, b, ln, yaw = _line(p)
    if ln < 0.3:
        return
    o.box(p["name"], [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(a[2], b[2])],
          [ln, float(p.get("thick_m", 0.5)), float(p.get("height_m", 1.0))], p.get("material", "stone"), yaw)


def fence(o, p):
    """Posts and two rails along a line."""
    a, b, ln, yaw = _line(p)
    if ln < 0.5:
        return
    h, m = float(p.get("height_m", 1.1)), p.get("material", "timber")
    n = max(1, int(round(ln / float(p.get("post_m", 2.2)))))
    for i in range(n + 1):
        c = [a[j] + (b[j] - a[j]) * i / n for j in range(3)]
        o.pole(p["name"], c, [c[0], c[1], c[2] + h], 0.1, m)
    for k in (0.45, 0.9):
        o.pole(f"{p['name']}_rail", [a[0], a[1], a[2] + h * k], [b[0], b[1], b[2] + h * k], 0.06, m)
    o.solids.append([round((a[0] + b[0]) / 2, 3), round((a[1] + b[1]) / 2, 3), ln / 2, 0.08, round(min(a[2], b[2]), 3),
                     round(min(a[2], b[2]) + h, 3), round(yaw % 360, 2)])


FLAMES = 6                 # the tongues of an open fire


def fire(o, p):
    """An open fire on the ground: crossed logs, its glow, and the light it throws."""
    c = _at(p)
    d = float(p.get("diameter_m", 0.9))
    for i in range(3):
        a = math.radians(60 * i)
        dx, dy = math.cos(a) * d / 2, math.sin(a) * d / 2
        o.pole(p["name"], [c[0] - dx, c[1] - dy, c[2] + 0.06], [c[0] + dx, c[1] + dy, c[2] + 0.14], 0.12, "timber")
    # its glow: a low bed of embers and tongues of flame, each a cone leaning a little inward (two glowing balls one
    # on the other were drawn as a white snowman by the fire in every key, 12-02)
    o.ball(f"{p['name']}_glow", [c[0], c[1], c[2] + 0.1], round(d * 0.55, 3), "glow_fire",
           size=[d * 0.55, d * 0.55, 0.1])
    r = _rnd(p["name"])
    for i in range(FLAMES):
        a = 2 * math.pi * (i + 0.5 * r()) / FLAMES
        off = d * (0.08 + 0.12 * r())
        h = d * (0.45 + 0.35 * r()) if i else d * 0.85
        bx, by = (c[0] + math.cos(a) * off, c[1] + math.sin(a) * off) if i else (c[0], c[1])
        lean = 0.15 + 0.15 * r()
        up = [-math.cos(a) * lean, -math.sin(a) * lean, 1.0] if i else [0.0, 0.0, 1.0]
        o.cone(f"{p['name']}_glow", [bx, by, c[2] + 0.1], d * (0.14 + 0.08 * r()), h, "glow_fire", up=up)
    o.lights.append({"type": "point", "position": [round(c[0], 3), round(c[1], 3), round(c[2] + 0.5, 3)],
                     "lumens": p.get("lumens", 2500), "kelvin": p.get("kelvin", 1900),
                     "radius_m": p.get("radius_m", 16), "source_radius_m": 0.2, "shadows": bool(p.get("shadows", True))})
    o.solids.append([round(c[0], 3), round(c[1], 3), d / 2, d / 2, round(c[2], 3), round(c[2] + 0.6, 3), 0.0])


def tent(o, p):
    """A ridge tent: low sides and a pitched cloth roof. "size_m": [width, depth, ridge height]."""
    w, d, h = p.get("size_m") or (2.4, 3.0, 1.9)
    eaves = min(0.5, h * 0.25)
    m = p.get("material", "canvas")
    building(o, {"name": p["name"], "at": _at(p), "yaw_deg": p.get("yaw_deg", 0.0), "size_m": [w, d, eaves],
                 "roof": "gable", "ridge": "y", "pitch_deg": math.degrees(math.atan2(h - eaves, w / 2)),
                 "wall": m, "roof_material": m})


STEP_RISE_M = 0.2           # a step's rise
STEPS_MOST = 14             # ... a tall flight is built in at most this many (the draw step finishes each as a step)
UPS = {"north": (0.0, 1.0), "south": (0.0, -1.0), "east": (1.0, 0.0), "west": (-1.0, 0.0)}


def steps(o, p):
    """A flight of steps people climb: "size_m": [width, depth, height], rising toward "up" ("north", "south",
    "east" or "west" before its "yaw_deg"; its width lies across that), "material". Built step on step, not as one
    block (12-27: a temple's wide stair, the only kind for it a "block", stood as a plain stone box before its
    door)."""
    f, yaw = _local(p)
    w, d, h = p["size_m"]
    m = p.get("material", "stone")
    ux, uy = UPS.get(str(p.get("up") or "north"), UPS["north"])
    k = max(2, min(STEPS_MOST, int(round(h / STEP_RISE_M))))
    for i in range(k):
        ln = d * (k - i) / k                           # this course: from its own front to the flight's back
        c = d / 2 - ln / 2                             # ... its middle, along the way up
        size = [w, ln, h / k] if ux == 0 else [ln, w, h / k]
        o.box(p["name"], f(ux * c, uy * c, h * i / k), size, m, yaw, solid=False)
    a = _at(p)
    o.solids.append([round(a[0], 3), round(a[1], 3), round((w if ux == 0 else d) / 2, 3), round((d if ux == 0 else w) / 2, 3),
                     round(a[2], 3), round(a[2] + h, 3), round(yaw % 360, 2)])


ARCADE_POST_M = 0.35        # a post's thickness, where the plan gives none
ARCADE_BAY_M = 3.0          # ... and how far apart posts stand, where it gives no count


def arcade(o, p):
    """A roof on posts with open sides, people walking under it (a colonnade, a porch, a roofed walkway, a market
    shelter, a lychgate): "size_m": [x, y, height to the eaves], "posts": how many along each long side,
    "post_m": their thickness, "back": the one side closed by a wall ("north", "south", "east", "west"; none when
    left out), "material" (posts and wall), "roof_material". A flat roof slab on beams. The only kinds for one were
    a "block" and a "building": a walkway open between its pillars stood as a solid stone wall (12-27)."""
    f, yaw = _local(p)
    w, d, h = p["size_m"]
    n = p["name"]
    m, rm = p.get("material", "stone"), p.get("roof_material", "tile")
    t = float(p.get("post_m") or ARCADE_POST_M)
    along_x = w >= d
    run, span = (w, d) if along_x else (d, w)
    k = max(2, int(p.get("posts") or round(run / ARCADE_BAY_M) + 1))
    back = str(p.get("back") or "")
    a = _at(p)
    for side, sgn in (("south" if along_x else "west", -1), ("north" if along_x else "east", 1)):
        e = sgn * (span / 2 - t / 2)
        if side == back:                               # the closed side: a wall its whole length
            c, size = ((0, e), [run, t, h]) if along_x else ((e, 0), [t, run, h])
            o.box(f"{n}_wall", f(c[0], c[1], 0), size, m, yaw)
            continue
        for i in range(k):
            u = -run / 2 + t / 2 + (run - t) * i / (k - 1)
            x, y = (u, e) if along_x else (e, u)
            o.pole(f"{n}_post", f(x, y, 0), f(x, y, h), t, m)
            q = f(x, y, 0)
            o.solids.append([round(q[0], 3), round(q[1], 3), t / 2, t / 2, round(a[2], 3), round(a[2] + h, 3), 0.0])
        c, size = ((0, e), [run, t, 0.25]) if along_x else ((e, 0), [t, run, 0.25])
        o.box(f"{n}_beam", f(c[0], c[1], h - 0.25), size, "timber", yaw, solid=False)
    o.box(f"{n}_roof", f(0, 0, h), [w + 0.5, d + 0.5, 0.22], rm, yaw, solid=False)


def stack(o, p):
    """A heap standing on the ground (hay, straw, sacks, nets): a rounded body drawn up to a blunt point."""
    c = _at(p)
    d, h = float(p.get("diameter_m", 2.0)), float(p.get("height_m", 1.6))
    m = p.get("material", "thatch")
    # (a heap is one mass: a ball set on a low mound read as a great ball floating over the ground, and a ball
    # drawn up to the heap's height stood as a great egg, 11-29)
    o.ball(p["name"], [c[0], c[1], c[2] + h * 0.12], round(d, 3), m, size=[d, d, h * 0.7])
    o.cone(p["name"], [c[0], c[1], c[2] + h * 0.15], d * 0.93, h * 0.85, m)
    o.solids.append([round(c[0], 3), round(c[1], 3), d / 2, d / 2, round(c[2], 3), round(c[2] + h, 3), 0.0])


SHEAF_TIE = 0.6            # how far up a sheaf its band is
SHEAF_STRAYS = 10          # the stalks that stand out of its head


def sheaf(o, p):
    """Cut stalks standing tied in a bundle: spread at the foot, drawn in at the band, spread again at the head."""
    c = _at(p)
    h = float(p.get("height_m", 1.4))
    d = float(p.get("diameter_m") or h * 0.7)
    d = max(d, h * 0.6)                                    # (narrow, it stood as a vase)
    m, r = p.get("material", "crop"), _rnd(p["name"])
    tie = h * SHEAF_TIE
    o.cone(p["name"], c, d, h * 0.95, m)                                               # the foot, narrowing upward
    o.cone(p["name"], [c[0], c[1], c[2] + h], d, h * 0.7, m, up=[0, 0, -1])      # the head, widening upward
    o.pole(f"{p['name']}_band", [c[0], c[1], c[2] + tie - 0.05], [c[0], c[1], c[2] + tie + 0.05], d * 0.42, "rope")
    # (its head is rounded over, the ears standing out of it: cut flat it stood as a cup)
    o.ball(p["name"], [c[0], c[1], c[2] + h], round(d, 3), m, size=[d * 0.98, d * 0.98, h * 0.3])
    for i in range(SHEAF_STRAYS):
        a = 2 * math.pi * (i + r()) / SHEAF_STRAYS
        o.pole(p["name"], [c[0], c[1], c[2] + tie], [c[0] + math.cos(a) * d * 0.55, c[1] + math.sin(a) * d * 0.55,
                                                    c[2] + h * (1.12 + 0.15 * r())], round(max(0.02, h * 0.025), 3), m)
    o.solids.append([round(c[0], 3), round(c[1], 3), d / 2, d / 2, round(c[2], 3), round(c[2] + h * 1.15, 3), 0.0])


def _jar(o, name, c, h, m):
    o.ball(name, [c[0], c[1], c[2] + h * 0.42], round(h * 0.55, 3), m, size=[h * 0.55, h * 0.55, h * 0.84])
    o.pole(name, [c[0], c[1], c[2] + h * 0.7], [c[0], c[1], c[2] + h], round(h * 0.2, 3), m)


def jars(o, p):
    """Tall clay jars standing together (amphorae, oil jars, pots), each a body and a neck."""
    c = _at(p)
    n, h, m = int(p.get("count", 4)), float(p.get("height_m", 0.8)), p.get("material", "tile")
    step = h * 0.62
    cols = max(1, int(math.ceil(math.sqrt(n))))
    for i in range(n):
        x, y = (i % cols - (cols - 1) / 2) * step, (i // cols - ((n - 1) // cols) / 2) * step
        _jar(o, p["name"], [c[0] + x, c[1] + y, c[2]], h, m)
    half = cols * step / 2
    o.solids.append([round(c[0], 3), round(c[1], 3), half, half, round(c[2], 3), round(c[2] + h, 3), 0.0])


def cart(o, p):
    """A two-wheeled cart: an open bed with low sides on an axle, its shafts down to the ground in front (+x
    before "yaw_deg"). "size_m": [length, width, height of the bed's rim]; "load": what stands in it."""
    f, yaw = _local(p)
    ln, wd, top = p.get("size_m") or (2.4, 1.3, 1.2)
    m = p.get("material", "timber")
    wheel = min(1.3, max(0.7, top * 0.85))
    floor = wheel * 0.55
    c = f(0, 0, floor)
    o.box(p["name"], c, [ln, wd, 0.1], m, yaw)
    for sy in (-1, 1):
        o.box(f"{p['name']}_side", f(0, sy * (wd / 2 - 0.03), floor), [ln, 0.06, max(0.25, top - floor)], m, yaw, solid=False)
        o.pole(f"{p['name']}_wheel", f(0, sy * (wd / 2 + 0.04), wheel / 2), f(0, sy * (wd / 2 + 0.14), wheel / 2), round(wheel, 3), m)
        o.pole(f"{p['name']}_shaft", f(ln / 2, sy * wd * 0.35, floor), f(ln / 2 + 1.5, sy * wd * 0.35, 0.08), 0.07, m)
    for sx in (-1, 1):
        o.box(f"{p['name']}_end", f(sx * (ln / 2 - 0.03), 0, floor), [0.06, wd, max(0.25, top - floor)], m, yaw, solid=False)
    o.pole(f"{p['name']}_axle", f(0, -wd / 2, wheel / 2), f(0, wd / 2, wheel / 2), 0.09, m)
    load = str(p.get("load") or "")
    if load == "jars":
        n = max(2, int(ln / 0.45))
        for i in range(n):
            _jar(o, f"{p['name']}_jar", f((i - (n - 1) / 2) * (ln * 0.8 / n), 0.12 * (-1) ** i, floor + 0.1), 0.75, "tile")
    elif load in ("sacks", "hay"):
        o.ball(f"{p['name']}_load", f(0, 0, floor + 0.35), round(wd * 0.95, 3), "canvas" if load == "sacks" else "thatch",
               size=[ln * 0.9, wd * 0.95, 0.9])
    o.solids.append([round(c[0], 3), round(c[1], 3), ln / 2, wd / 2 + 0.15, round(c[2] - floor, 3),
                     round(c[2] - floor + max(top, wheel), 3), round(yaw % 360, 2)])


def _beast(o, name, x, y, z, a, h, m, low=False, lying=False):
    """One four-legged animal at its real height: a body, a neck and head, four legs (folded under it lying)."""
    ux, uy = math.cos(a), math.sin(a)
    body = h * 0.62
    top = body * 0.62 if lying else h                      # (lying, its belly on the ground)
    for s in (-0.5, 0.5):
        o.ball(name, [x + ux * s * body * 0.55, y + uy * s * body * 0.55, z + top - body / 2], round(body, 3), m)
    hz = z + (top - body * 0.2 if lying else h * 0.45 if low else h * 0.95)
    o.ball(f"{name}_head", [x + ux * body * 1.0, y + uy * body * 1.0, hz], round(h * 0.3, 3), m)
    if h >= BEAST_NECK_M:                                  # (a large beast: its head stands out on a neck)
        o.pole(f"{name}_neck", [x + ux * body * 0.7, y + uy * body * 0.7, z + top - body * 0.35],
               [x + ux * body * 1.0, y + uy * body * 1.0, hz], round(h * 0.2, 3), m)
    if not lying:
        for s in (-0.6, 0.6):
            for t in (-0.2, 0.2):
                fx, fy = x + ux * s * body * 0.55 - uy * t * body, y + uy * s * body * 0.55 + ux * t * body
                o.pole(f"{name}_leg", [fx, fy, z], [fx, fy, z + h * 0.5], round(h * 0.09, 3), m)
    o.solids.append([round(x, 3), round(y, 3), body, body * 0.5, round(z, 3), round(z + top, 3), round(math.degrees(a) % 360, 2)])


BEAST_NECK_M = 1.0
FLOCK_NEAR_M = 20.0        # a flock's animals, each a few balls on four pegs, stand at least this far from the stage's
#                            middle: they are the distance's scenery. Nearer, an animal is one of the plan's own
#                            "beast"s, made as a model (place_build.world_props). (12-26: a plan's flock of twelve
#                            laid over the front of the fields' stage stood as white balls at the camera's feet,
#                            among the seven sheep made as models, in every wide key of the shepherds.)


def flock(o, p):
    """Grazing animals scattered over an area, each a body, a head and four legs at its real height."""
    h = float(p.get("height_m", 0.7))
    m = p.get("material", "wool")
    o.keep.append([0.0, 0.0, FLOCK_NEAR_M])      # (scenery for the distance: none of them near the stage)
    try:
        pts = _scatter(o, p, int(p.get("count", 8)))
    finally:
        o.keep.pop()
    for x, y, z, r in pts:
        a = math.radians(360 * r())
        _beast(o, p["name"], x, y, z, a, h, m, low=r() < 0.5)       # (half of them with the head down, grazing)


BIRD_RX = (r"\b(birds?|gulls?|seagulls?|hens?|chickens?|doves?|pigeons?|ravens?|crows?|rooks?|owls?|parrots?|ducks?|"
           r"geese|goose|swans?|cockerels?|roosters?|hawks?|falcons?|eagles?|herons?|sparrows?|robins?)\b")
BIRD_MOST_M = 1.2          # a "bird" asked taller than this is built as any beast


def _bird(o, name, x, y, z, a, h, m):
    """One bird standing at its real height: a body lying along its heading, a tail, a head with its beak, two thin
    legs. Built as the four-legged animal, a quay's gulls stood on their pilings as pairs of pale balls on four
    pegs (12-15)."""
    ux, uy = math.cos(a), math.sin(a)
    L, w, leg = h * 0.95, h * 0.42, h * 0.3
    bz = z + leg + w * 0.45
    o.ball(name, [x, y, bz], round(w, 3), m, size=[w, w, L], up=[ux, uy, 0.25])
    o.ball(f"{name}_tail", [x - ux * L * 0.5, y - uy * L * 0.5, bz - w * 0.05], round(w * 0.5, 3), m,
           size=[w * 0.55, w * 0.2, L * 0.45], up=[ux, uy, -0.1])
    hx, hy, hz = x + ux * L * 0.42, y + uy * L * 0.42, bz + w * 0.55
    o.ball(f"{name}_head", [hx, hy, hz], round(h * 0.24, 3), m)
    o.pole(f"{name}_beak", [hx + ux * h * 0.1, hy + uy * h * 0.1, hz], [hx + ux * h * 0.26, hy + uy * h * 0.26, hz - h * 0.03],
           round(h * 0.06, 3), "crop")
    for t in (-0.3, 0.3):
        fx, fy = x - uy * t * w, y + ux * t * w
        o.pole(f"{name}_leg", [fx, fy, z], [fx, fy, z + leg + w * 0.1], round(max(0.012, h * 0.035), 3), "crop")


def beast(o, p):
    """One animal where the plan stands it, facing "yaw_deg" (0: east)."""
    c = _at(p)
    if re.search(BIRD_RX, str(p.get("name") or "").lower()) and float(p.get("height_m", 1.3)) <= BIRD_MOST_M:
        _bird(o, p["name"], c[0], c[1], c[2], math.radians(float(p.get("yaw_deg") or 0.0)), float(p.get("height_m", 0.4)),
              p.get("material", "hide_grey"))
        return
    _beast(o, p["name"], c[0], c[1], c[2], math.radians(float(p.get("yaw_deg") or 0.0)), float(p.get("height_m", 1.3)),
           p.get("material", "hide_brown"), lying=bool(p.get("lying")))


STALL_POST_M = 2.1         # how high a stall's front posts stand; its partitions and half-doors are lower
STALL_TROUGH_M = (0.45, 0.5)   # a stall's feeding trough against its wall: how deep, how high


def stalls(o, p):
    """A row of stalls along a wall: a partition between each two, a post at the front of every partition with a
    rail across their tops, a half-door over half of each stall's front, a feeding trough along the wall and straw
    on each stall's floor. "from" "to": the wall's line; they open toward "front" (the stage, unless said)."""
    a, b, ln, yaw = _line(p)
    n = max(1, int(p.get("count") or round(ln / 2.2)))
    if ln < 1.2:
        return
    depth, h = float(p.get("depth_m") or 2.2), float(p.get("height_m") or 1.35)
    ux, uy = (b[0] - a[0]) / ln, (b[1] - a[1]) / ln
    fr = p.get("front") or [0.0, 0.0]
    side = 1.0 if (-uy) * (fr[0] - a[0]) + ux * (fr[1] - a[1]) >= 0 else -1.0
    nx, ny = -uy * side, ux * side                          # from the wall out to the stalls' fronts
    z, name, m = min(a[2], b[2]), p["name"], p.get("material", "timber")
    at = lambda t, d: [a[0] + ux * t + nx * d, a[1] + uy * t + ny * d]       # noqa: E731
    w = ln / n
    for i in range(n + 1):                                  # partitions, and a post at each one's front
        c = at(i * w, depth / 2)
        o.box(f"{name}_partition", [c[0], c[1], z], [0.08, depth, h], m, yaw)
        q = at(i * w, depth)
        o.pole(f"{name}_post", [q[0], q[1], z], [q[0], q[1], z + STALL_POST_M], 0.12, m)
    q0, q1 = at(0, depth), at(ln, depth)
    o.pole(f"{name}_rail", [q0[0], q0[1], z + STALL_POST_M - 0.06], [q1[0], q1[1], z + STALL_POST_M - 0.06], 0.1, m)
    for i in range(n):
        c = at((i + 0.3) * w, depth)                        # its half-door, standing closed over half its front
        o.box(f"{name}_door", [c[0], c[1], z], [w * 0.5, 0.06, h * 0.85], m, yaw)
        t = at((i + 0.5) * w, STALL_TROUGH_M[0] / 2 + 0.05)
        o.box(f"{name}_trough", [t[0], t[1], z + 0.25], [w * 0.7, STALL_TROUGH_M[0], STALL_TROUGH_M[1] - 0.25], m, yaw)
        s = at((i + 0.5) * w, depth / 2)                    # bedding: a low bed of straw over its floor
        o.box(f"{name}_straw", [s[0], s[1], z], [w - 0.12, depth - 0.1, 0.07], p.get("bedding", "crop"), yaw, solid=False)
    mid = at(ln / 2, depth / 2)
    o.solids.append([round(mid[0], 3), round(mid[1], 3), ln / 2, depth / 2, round(z, 3), round(z + h, 3), round(yaw % 360, 2)])


ROOM_WALL_M = 0.35         # how thick a room's walls are
PARTITION_WALL_M = 0.15    # ... and a wall inside it
ROOM_BEAM_M = 1.6          # its roof's timbers lie this far apart
WINDOW_DAY_LM = 2500          # the daylight one window lets into a room (lumens; the period kit's window 1300)
ROOM_SIDES = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}


DOOR_LEAF_M = 0.05      # a doorway's closed door: this thick ...
FOURTH_BOTH_M = 3.0     # the wall the place is seen through takes a door and a window when it is this long
DOOR_SET_K = 0.3        # ... set into the wall this share of its thickness from the room's side


def room(o, p):
    """The shell of a place indoors, round the stage: its floor (the top at z = 0), its walls with their doorways
    and windows, the roof's timbers and the roof over them. One side is left out ("open", the south unless said):
    the place is a stage, seen through its fourth wall. The roof is seen and casts no shadow: the stage's key
    lights the people under it."""
    c = _at(p)
    w, d, h = [float(v) for v in p["size_m"]]
    wall, n, t = p.get("wall", "rough_wall"), p["name"], ROOM_WALL_M
    dd = p.get("dado") if isinstance(p.get("dado"), dict) else {}
    low = (dd["material"], min(float(dd.get("height_m") or 1.0), h)) if dd.get("material") else None
    open_ = p.get("open", "south")
    # the side the place is seen through is built too, with a door in it where the plan gives it none (the user,
    # 12-08: "default to putting a door in and a back wall"): a camera looking back across the room saw the stage's
    # edge and the sky. Its pieces are filed by their side (layout.py), and a camera standing beyond a wall has that
    # wall hidden for its picture (ue/set_server.py, scenes/ue/scene_job.py), so the place is still seen through it.
    # "fourth_wall": false leaves it out, as before.
    closed = p.get("fourth_wall", True) is not False
    doors = [g for g in p.get("doors") or [] if isinstance(g, dict)]
    if closed and open_ in ROOM_SIDES and not any(g.get("side") == open_ for g in doors):
        ln_ = w if ROOM_SIDES[open_][1] else d
        # (beside a window that wall is given below, where it is long enough for both: the door a quarter along)
        doors.append({"side": open_, "at_m": round(-ln_ / 4, 2) if ln_ >= FOURTH_BOTH_M else 0.0,
                      "width_m": round(min(1.0, max(0.6, ln_ - 0.6)), 2), "height_m": round(min(2.0, h - 0.1), 2)})
    # ... and a window like the room's others, where it has one and the plan gives that side none (the user, 12-09:
    # "the back wall in the rooms are sparse... a random copy from other walls to get maybe a window"): a close shot
    # looking back had a man before a bare wall. The copy is the first of the room's windows, its own picture on its
    # pane where it has one, no wider than a third of the wall, and it lets in no light of its own (the room is lit
    # as its drawing is).
    windows = [g for g in p.get("windows") or [] if isinstance(g, dict)]
    if closed and open_ in ROOM_SIDES and windows and not any(g.get("side") == open_ for g in windows):
        ln_ = w if ROOM_SIDES[open_][1] else d
        src = next((g for g in windows if g.get("side") in ROOM_SIDES and g.get("picture")), None) or \
            next((g for g in windows if g.get("side") in ROOM_SIDES), None)
        if src and ln_ >= FOURTH_BOTH_M:
            windows.append(dict(src, side=open_, at_m=round(ln_ / 4, 2),
                                width_m=round(min(float(src.get("width_m") or 0.6), ln_ / 3), 2), lit=0.0, _copy=True))
    o.box(f"{n}_floor", [c[0], c[1], c[2] - 0.2], [w + 2 * t, d + 2 * t, 0.2], p.get("floor", "earth"), solid=False)
    gaps = {}
    for g in doors:
        if isinstance(g, dict) and g.get("side") in ROOM_SIDES:
            gaps.setdefault(g["side"], []).append((float(g.get("at_m") or 0.0), float(g.get("width_m") or 1.2),
                                                   0.0, float(g.get("height_m") or 2.0)))
    for g in windows:
        if isinstance(g, dict) and g.get("side") in ROOM_SIDES:
            gaps.setdefault(g["side"], []).append((float(g.get("at_m") or 0.0), float(g.get("width_m") or 0.6),
                                                   float(g.get("z_m") or 1.3), float(g.get("height_m") or 0.6)))
    for side, (nx, ny) in ROOM_SIDES.items():
        if side == open_ and not closed:
            continue
        # each window glazed: a pane of daylight (dark at night) in the wall's middle, its sash and bars over it
        # (12-04: a room's windows were holes in its walls, black, with nothing in them, and nobody saw a window)
        for g in windows:
            if not isinstance(g, dict) or g.get("side") != side:
                continue
            a, gw = float(g.get("at_m") or 0.0), float(g.get("width_m") or 0.6)
            z0, gh = float(g.get("z_m") or 1.3), float(g.get("height_m") or 0.6)
            wx, wy = c[0] + nx * (w / 2 + t / 2), c[1] + ny * (d / 2 + t / 2)
            if ny:
                wx += a
            else:
                wy += a
            sz = [gw, 0.03, gh] if ny else [0.03, gw, gh]
            if g.get("picture"):
                # a window its drawing shows: its pane shines with the drawing's own picture of it, and lets in
                # as much light as the drawing shows it bright (place_build.py drawn_openings). Its own sash and
                # bars are in the picture: none are built over it
                m = f"pane_{n}_{side}_{len(o.own)}"
                # (the picture runs left to right as the room sees the wall: east along x on its back wall, toward
                # the eye on its right wall, away from it on its left)
                o.own[m] = {"preset": "pane", "texture": str(g["picture"]), "nits": float(g.get("nits") or 300.0),
                            "u_axis": [1.0, 0.0, 0.0] if ny else [0.0, -float(nx), 0.0],
                            "u0": round(wx - gw / 2 if ny else -(wy + gw / 2) if nx > 0 else wy - gw / 2, 4),
                            "width_m": round(gw, 4), "top_m": round(c[2] + z0 + gh, 4), "height_m": round(gh, 4)}
                o.box(f"{n}_window_{side}", [wx, wy, c[2] + z0], sz, m, shadow=False, solid=False)
                lit = float(g.get("lit") if g.get("lit") is not None else 1.0)
                if lit > 0.05:
                    ix, iy = wx - nx * (t / 2 + 0.08), wy - ny * (t / 2 + 0.08)
                    zc = c[2] + z0 + gh / 2
                    o.lights.append({"type": "rect", "position": [round(ix, 3), round(iy, 3), round(zc, 3)],
                                     "toward": [round(ix - nx, 3), round(iy - ny, 3), round(zc - 0.3, 3)],
                                     "size_m": [round(gw, 3), round(gh, 3)], "lumens": round(WINDOW_DAY_LM * lit),
                                     "kelvin": 6200, "shadows": True})
                continue
            o.box(f"{n}_window_{side}", [wx, wy, c[2] + z0], sz, "window_dark" if o.night else "window_day",
                  shadow=False, solid=False)
            _panes(o, f"{n}_window_{side}", lambda x_, y_, z_=0.0: [x_, y_, z_], 0.0, wx, wy, c[2] + z0, sz,
                   shadow=False)
            if not o.night and not g.get("_copy"):
                # daylight in through it: a soft panel of light on the window, facing into the room
                ix, iy = wx - nx * (t / 2 + 0.08), wy - ny * (t / 2 + 0.08)
                zc = c[2] + z0 + gh / 2
                o.lights.append({"type": "rect", "position": [round(ix, 3), round(iy, 3), round(zc, 3)],
                                 "toward": [round(ix - nx, 3), round(iy - ny, 3), round(zc - 0.3, 3)],
                                 "size_m": [round(gw, 3), round(gh, 3)], "lumens": WINDOW_DAY_LM,
                                 "kelvin": 6200, "shadows": True})
        # each doorway with its door in it, closed (unless "open"): a leaf set a little into the wall, in the plan's
        # door material or the wall's (12-04: the quarters' sealed door was a black hole in the wall)
        for g in doors:
            if not isinstance(g, dict) or g.get("side") != side or g.get("open"):
                continue
            a, gw, gh = float(g.get("at_m") or 0.0), float(g.get("width_m") or 1.2), float(g.get("height_m") or 2.0)
            dx, dy = c[0] + nx * (w / 2 + t * DOOR_SET_K), c[1] + ny * (d / 2 + t * DOOR_SET_K)
            if ny:
                dx += a
            else:
                dy += a
            sz = [gw, DOOR_LEAF_M, min(gh, h)] if ny else [DOOR_LEAF_M, gw, min(gh, h)]
            mat = g.get("material") or p.get("door_material") or wall
            if g.get("picture"):
                # a doorway its drawing shows: what lies beyond it is the drawing's own picture of it, dim
                # (place_build.py drawn_openings), laid on the leaf as a drawn window's is on its pane
                mat = f"pane_{n}_door_{side}_{len(o.own)}"
                o.own[mat] = {"preset": "pane", "texture": str(g["picture"]), "nits": float(g.get("nits") or 30.0),
                              "u_axis": [1.0, 0.0, 0.0] if ny else [0.0, -float(nx), 0.0],
                              "u0": round(dx - gw / 2 if ny else -(dy + gw / 2) if nx > 0 else dy - gw / 2, 4),
                              "width_m": round(gw, 4), "top_m": round(c[2] + min(gh, h), 4),
                              "height_m": round(min(gh, h), 4)}
            o.box(f"{n}_door_{side}", [dx, dy, c[2]], sz, mat, shadow=False, solid=False)
        ln = (w if ny else d) + 2 * t                       # the wall's length, its corners with it
        mid = [c[0] + nx * (w / 2 + t / 2), c[1] + ny * (d / 2 + t / 2)]
        along = (1, 0) if ny else (0, 1)

        def piece(u0, u1, z0, z1, mat=None):
            if u1 - u0 < 0.05 or z1 - z0 < 0.05:
                return
            if mat is None and low and z0 < low[1] < z1:
                # a wall of two finishes (panelling below, paper or plaster above, as its drawing shows): each band
                # its own (12-04: the study's walls were one texture, cut from its stone chimney breast)
                piece(u0, u1, z0, low[1], low[0])
                piece(u0, u1, low[1], z1, wall)
                return
            um = (u0 + u1) / 2
            size = [u1 - u0, t, z1 - z0] if ny else [t, u1 - u0, z1 - z0]
            # (the shell shades nothing: the stage is lit through it, as a film set's is)
            # (the wall the place is seen through is in no camera's way: one stands beyond it, as beyond the
            # stage's edge before, and has it hidden for its picture)
            o.box(f"{n}_wall_{side}", [mid[0] + along[0] * um, mid[1] + along[1] * um, c[2] + z0], size,
                  mat or (low[0] if low and z1 <= low[1] + 1e-6 else wall), shadow=False, solid=side != open_)
        cuts = sorted((max(-ln / 2, a - gw / 2), min(ln / 2, a + gw / 2), z0, min(h, z0 + gh))
                      for a, gw, z0, gh in gaps.get(side, []))
        u = -ln / 2
        for u0, u1, z0, z1 in cuts:
            if u0 < u:                                     # (openings that overlap: the later one is left out)
                continue
            piece(u, u0, 0.0, h)
            piece(u0, u1, 0.0, z0)                         # under a window
            piece(u0, u1, z1, h)                           # over a doorway or a window
            u = u1
        piece(u, ln / 2, 0.0, h)
    # a wall inside the room, along one of its sides and "inset_m" in from it, with its doorways open in it: the
    # room narrows there and what lies beyond, out to that side's own wall, is the next room, seen through the
    # doorway (the user, 12-08: the bedroom's drawing has its right wall come out, an open door in it and a room
    # behind; "intermediate walls with a final wall further beyond")
    for k_, q in enumerate(p.get("partitions") or []):
        if not isinstance(q, dict) or q.get("side") not in ROOM_SIDES:
            continue
        nx, ny = ROOM_SIDES[q["side"]]
        half = d / 2 if ny else w / 2
        inset = max(0.3, min(2 * half - 0.3, float(q.get("inset_m") or 0.0)))
        tp = PARTITION_WALL_M
        ln = w if ny else d
        mid = [c[0] + nx * (half - inset), c[1] + ny * (half - inset)]
        along = (1, 0) if ny else (0, 1)

        def part(u0, u1, z0, z1, mat=None, nm=f"{n}_wall_{q['side']}_partition{k_}"):
            if u1 - u0 < 0.05 or z1 - z0 < 0.05:
                return
            if mat is None and low and z0 < low[1] < z1:
                part(u0, u1, z0, low[1], low[0])
                part(u0, u1, low[1], z1, wall)
                return
            um = (u0 + u1) / 2
            size = [u1 - u0, tp, z1 - z0] if ny else [tp, u1 - u0, z1 - z0]
            o.box(nm, [mid[0] + along[0] * um, mid[1] + along[1] * um, c[2] + z0], size,
                  mat or (low[0] if low and z1 <= low[1] + 1e-6 else wall), shadow=False)
        cuts = sorted((max(-ln / 2, float(g.get("at_m") or 0.0) - float(g.get("width_m") or 1.0) / 2),
                       min(ln / 2, float(g.get("at_m") or 0.0) + float(g.get("width_m") or 1.0) / 2),
                       min(h, float(g.get("height_m") or 2.0))) for g in q.get("doors") or [] if isinstance(g, dict))
        u = -ln / 2
        for u0, u1, z1 in cuts:
            if u0 < u:
                continue
            part(u, u0, 0.0, h)
            part(u0, u1, z1, h)                            # over the doorway
            u = u1
        part(u, ln / 2, 0.0, h)
    roof = p.get("roof", "beams")
    if roof != "none":
        across_x = w <= d                                  # the timbers span the room's short way
        run = d if across_x else w
        k = max(2, int(round(run / ROOM_BEAM_M)))
        for i in range(k + 1):
            v = -run / 2 + run * i / k
            if roof == "beams":
                o.box(f"{n}_beam", [c[0] if across_x else c[0] + v, c[1] + v if across_x else c[1], c[2] + h],
                      [w + 2 * t, 0.2, 0.25] if across_x else [0.2, d + 2 * t, 0.25], "timber", solid=False, shadow=False)
        o.box(f"{n}_roof", [c[0], c[1], c[2] + h + 0.25], [w + 2 * t + 0.6, d + 2 * t + 0.6, 0.15],
              p.get("roof_material", "thatch"), solid=False, shadow=False)


def stars(o, p):
    """A clear night sky: small lights scattered over the whole sky, far off, more of them high than low."""
    r = _rnd(p.get("name") or "stars")
    for _ in range(int(p.get("count", 160))):
        az, el = 2 * math.pi * r(), math.radians(6 + 80 * r() ** 1.3)
        o.ball(p.get("name") or "stars", [STAR_R_M * math.cos(el) * math.cos(az), STAR_R_M * math.cos(el) * math.sin(az),
                                           STAR_R_M * math.sin(el)], round(1.4 + 2.2 * r() ** 3, 2), "glow_star")


def _sub(p, f, yaw, **kw):
    """A part of a whole thing, given in the whole's own frame."""
    q = dict(kw)
    q["at"] = f(*q["at"])
    q["yaw_deg"] = yaw + q.get("yaw_deg", 0.0)
    for k in ("to", "from"):
        if k in q:
            q[k] = f(*q[k])
    if "stays" in q:
        q["stays"] = [f(*s) for s in q["stays"]]
    q["name"] = f"{p['name']}_{q['name']}"
    return q


def ship_deck(p: dict) -> dict:
    """A ship part's open main deck, where people stand, as ship() builds it: {"at": [x, y], "size_m": [along its
    length, across it, inside its rails], "yaw_deg"}."""
    f, yaw = _local(p)
    L = float(p["length_m"])
    B = float(p.get("beam_m") or max(2.0, L / 4.2))
    x_stern, x_bow = -0.42 * L, 0.58 * L
    cab = 0.16 * L if p.get("cabin", L >= 14) else 0.0
    x0, x1 = x_stern + cab, x_bow - 0.14 * L - 0.12 * L
    c = f((x0 + x1) / 2, 0)
    return {"at": [round(c[0], 3), round(c[1], 3)], "size_m": [round(x1 - x0, 3), round(B - 0.3, 3)], "yaw_deg": yaw}


def ship(o, p):
    """A whole sailing vessel from its length: hull, an open main deck with rails, a raised stern over a cabin, a
    foredeck, masts with yards and stays, a bowsprit. "at" is the middle of the OPEN main deck (its top), the bow
    toward +x before "yaw_deg"; the masts stand clear of that middle."""
    f, yaw = _local(p)
    L = float(p["length_m"])
    B = float(p.get("beam_m") or max(2.0, L / 4.2))
    n = int(p.get("masts") or (1 if L < 12 else 2 if L < 24 else 3))
    sail = p.get("sails", "furled")
    x_stern, x_bow = -0.42 * L, 0.58 * L                    # (the open deck's middle sits aft of the hull's)
    cab = 0.16 * L if p.get("cabin", L >= 14) else 0.0
    fore = 0.14 * L
    hull(o, _sub(p, f, yaw, name="hull", at=[(x_stern + x_bow) / 2, 0, 0], length_m=L, beam_m=B,
                 depth_m=p.get("depth_m") or max(1.2, L * 0.13), material=p.get("material", "tarred_timber")))
    x0, x1 = x_stern + cab, x_bow - fore - 0.12 * L
    deck(o, _sub(p, f, yaw, name="deck", at=[(x0 + x1) / 2, 0, 0], size_m=[x1 - x0, B], rail_m=1.0 if L >= 8 else 0.5,
                 rail_open=["east", "west"]))
    if cab:
        ch = 2.4
        block(o, _sub(p, f, yaw, name="cabin", at=[x_stern + cab / 2, 0, 0], size_m=[cab, B, ch],
                      material=p.get("cabin_material", "timber")))
        deck(o, _sub(p, f, yaw, name="stern_deck", at=[x_stern + cab / 2, 0, ch + 0.3], size_m=[cab, B], rail_m=1.0))
        block(o, _sub(p, f, yaw, name="cabin_door", at=[x0 + 0.05, 0, 0], size_m=[0.1, 0.9, 1.9],
                      material="painted_timber"))
        for sy in (-1, 1):
            block(o, _sub(p, f, yaw, name="cabin_window", at=[x0 + 0.04, sy * B * 0.28, 1.0], size_m=[0.08, B * 0.16, 0.8],
                          material="glow_warm" if p.get("lit", True) else "window_dark"))
            _panes(o, f"{p['name']}_cabin_window", f, yaw, x0 + 0.04, sy * B * 0.28, 1.0, [0.08, B * 0.16, 0.8])
        block(o, _sub(p, f, yaw, name="stern_steps", at=[x0 + 0.8, B / 2 - 0.9, 0], size_m=[1.6, 1.0, ch / 2],
                      material="timber"))
    deck(o, _sub(p, f, yaw, name="foredeck", at=[x1 + fore / 2, 0, 0.0], size_m=[fore, B * 0.75], rail_m=0.9,
                 rail_open=["west"]))
    H = float(p.get("mast_m") or L * 0.75)
    spots = {1: [0.22], 2: [0.30, -0.02 if not cab else None], 3: [0.20, 0.42, None]}[min(n, 3)]
    own_x = [float(v) for v in p.get("masts_x") or [] if isinstance(v, (int, float))]
    for i, fx in enumerate(spots):
        on_stern = fx is None
        mx = x_stern + cab * 0.6 if on_stern else fx * L
        if i < len(own_x) and not on_stern:
            # (where the place's drawing has it: "masts_x", along the ship from "at", the bow +; place_build
            # ship_as_drawn. At its usual third of the length a deck's mainmast stood 9 m off where its drawing
            # has it 4 m before the eye, 12-14)
            mx = max(x_stern + cab + 0.5, min(x_bow - 0.14 * L - 0.5, own_x[i]))
        mz = (2.7 if cab else 0.0) if on_stern else 0.0
        mh = H * (1.0 if i == 0 else 0.85 if not on_stern else 0.62)
        yards = [{"z_m": round(mh * k, 2), "length_m": round(B * w, 2), "sail": sail}
                 for k, w in ((0.35, 2.0), (0.62, 1.5), (0.85, 1.0))][:3 if mh > 12 else 2 if mh > 6 else 1]
        mast(o, _sub(p, f, yaw, name=f"mast_{i + 1}", at=[mx, 0, mz], height_m=mh,
                     diameter_m=round(max(0.15, mh / 55), 2), yards=yards,
                     shrouds=[B / 2, mz + (1.0 if L >= 8 else 0.5)],
                     stays=[[mx - 0.12 * L, B / 2, mz + 1.0], [mx - 0.12 * L, -B / 2, mz + 1.0],
                            [mx + 0.06 * L, B / 2, mz + 1.0], [mx + 0.06 * L, -B / 2, mz + 1.0]]))
    if L >= 10:
        pole(o, _sub(p, f, yaw, name="bowsprit", at=[x_bow - 0.06 * L, 0, 0.5], to=[x_bow + 0.2 * L, 0, 0.5 + 0.09 * L],
                     diameter_m=round(max(0.15, L / 90), 2)))


def row(o, p):
    """Buildings side by side along a line, their fronts toward "front" (a point they look at): a street, a
    waterfront, a far town's edge. Sizes vary inside the ranges, the same at every build."""
    a, b = p["from"], p["to"]
    a, b = (list(a) + [0.0])[:3], (list(b) + [0.0])[:3]
    ln = math.hypot(b[0] - a[0], b[1] - a[1])
    if ln < 1.0:
        return
    ux, uy = (b[0] - a[0]) / ln, (b[1] - a[1]) / ln
    yaw = math.degrees(math.atan2(uy, ux))
    fr = p.get("front") or [0.0, 0.0]
    side = "south" if (-uy) * (fr[0] - a[0]) + ux * (fr[1] - a[1]) < 0 else "north"   # (which long wall faces it)
    w_lo, w_hi = p.get("width_m") or [6.0, 11.0]
    h_lo, h_hi = p.get("height_m") or [5.5, 8.5]
    d = float(p.get("depth_m") or 9.0)
    seed = sum(ord(c) * (i + 1) for i, c in enumerate(p["name"])) or 1

    def rnd():
        nonlocal seed
        seed = (seed * 1103515245 + 12345) % 2147483648
        return seed / 2147483648.0
    walls, roofs = p.get("walls") or ["plaster", "brick", "stone"], p.get("roofs") or ["slate", "tile"]
    t, i = 0.0, 0
    while t < ln - w_lo * 0.6 and i < 60:
        w = min(w_lo + (w_hi - w_lo) * rnd(), ln - t)
        h = h_lo + (h_hi - h_lo) * rnd()
        m = t + w / 2
        off = d / 2 * (1 if side == "south" else -1)       # (the front wall on the line, the house behind it)
        cx, cy = a[0] + ux * m - uy * off, a[1] + uy * m + ux * off
        building(o, {"kind": "building", "name": f"{p['name']}_{i}", "at": [cx, cy, a[2] + (b[2] - a[2]) * m / ln],
                     "yaw_deg": yaw, "size_m": [round(w, 2), d, round(h, 2)], "roof": "gable",
                     "ridge": "x" if rnd() < 0.6 else "y", "pitch_deg": 38 + 14 * rnd(),
                     "wall": walls[int(rnd() * len(walls)) % len(walls)],
                     "roof_material": roofs[int(rnd() * len(roofs)) % len(roofs)],
                     "windows": {"rows": max(1, int(h // 2.8)), "cols": max(2, int(w // 2.5)),
                                 "lit": p.get("lit", 0.4), "sides": [side]}, "door_side": side})
        t += w + (float(p.get("gap_m") or 0.0) if rnd() < 0.7 else 2.5)
        i += 1


TOWN_SEEN = 0.5            # a far town is at least this wide for every metre it stands off: small, it is not seen
TOWN_LEAST = 36           # the houses a far town has at the least
TOWN_TIERS = 6             # the rows its houses stand in, each higher than the one before it


def town(o, p):
    """A far village or town seen whole from the stage: plain houses in rows, each row behind and above the one
    before it on the town's own rising ground, a lit window or two toward the stage. (A row of small houses on
    level ground far off stood hidden behind the first rise of the land, 11-29.)"""
    c = _at(p)
    dist = math.hypot(c[0], c[1]) or 1.0
    ux, uy = -c[0] / dist, -c[1] / dist                    # toward the stage
    sx, sy = (list(p.get("size_m") or [80, 50]) + [50])[:2]
    across, deep = max(float(sx), dist * TOWN_SEEN), max(float(sy), dist * TOWN_SEEN * 0.5)
    lo, hi = _range(p.get("height_m"), 3.0, 7.0)
    up = float(p.get("rise_m") or max(across * 0.12, 3 * hi))
    # (a town is many houses: a dozen far off read as a farm)
    n, r = max(TOWN_LEAST, int(p.get("count", 48))), _rnd(p["name"])
    wall, lit, flat = p.get("wall", "plaster"), float(p.get("lit", 0.7)), p.get("roof", "flat") != "gable"
    yaw = math.degrees(math.atan2(uy, ux))
    z0 = land_z(o, c[0], c[1])
    # its own rising ground, of the land's own colour; every house stands on it where it is
    rise(o, {"name": f"{p['name']}_ground", "at": [c[0] - ux * deep * 0.7, c[1] - uy * deep * 0.7],     # (its top behind the last row: every house on the slope that faces the stage)
             "size_m": [max(across, deep) * 1.7, max(across, deep) * 1.7, z0 + up],   # (over the land it stands on)
             "material": p.get("ground") or o.ground or "earth"})
    per = max(1, -(-n // TOWN_TIERS))
    for i in range(n):
        tier, k = i // per, i % per
        w, d, h = 5.0 + 5.0 * r(), 5.0 + 3.0 * r(), lo + (hi - lo) * r()
        t = (k + 0.5 + (r() - 0.5) * 0.5) / per - 0.5      # along the town
        back = (tier + 0.3 * r()) / TOWN_TIERS - 0.4       # from its front to its back
        x, y = c[0] - uy * t * across - ux * back * deep, c[1] + ux * t * across - uy * back * deep
        z = land_z(o, x, y)
        name = f"{p['name']}_{i}"
        if flat:
            o.box(name, [x, y, z - 2.0], [d, w, h + 2.0], wall, yaw)
        else:
            building(o, {"name": name, "at": [x, y, z - 2.0], "yaw_deg": yaw, "size_m": [d, w, h + 2.0],
                         "roof": "gable", "ridge": "y", "wall": wall, "roof_material": p.get("roof_material", "tile")})
        for q in range(2):                                 # its windows toward the stage, lit or dark: large enough to be a light from afar
            if r() < lit:
                off = (q - 0.5) * w * 0.45
                o.box(f"{name}_window", [x + ux * (d / 2 + 0.03) - uy * off, y + uy * (d / 2 + 0.03) + ux * off,
                                         z + h * 0.45], [0.12, 1.2, 1.4], "glow_warm", yaw, solid=False)


KINDS = {"ship": ship, "row": row, "bench": bench, "table": table, "barrel": barrel, "garland": garland,
         "star": star, "lantern": lantern, "block": block, "deck": deck, "building": building, "hull": hull, "mast": mast, "pole": pole, "lamp": lamp,
         "lights": lights, "hill": hill, "tree": tree, "trees": trees, "rock": rock, "rocks": rocks, "wall": wall,
         "fence": fence, "fire": fire, "tent": tent, "stack": stack, "flock": flock, "stars": stars,
         "room": room, "stalls": stalls, "beast": beast, "town": town, "sheaf": sheaf, "cart": cart, "jars": jars, "rise": rise, "cover": cover,
         "steps": steps, "arcade": arcade}


LAND_KINDS = ("rise", "cover")       # laid by rule from the place's sheet (world_land.py), never asked of the plan's writer


POST_FROM_M = 1.0          # a thing hung this high or higher hangs from something
POST_NEAR_M = 0.7          # ... a solid that reaches its height within this of it, else a post is stood under it


def _posts(o, parts):
    """A post under every hung thing nothing holds up: the ends of a garland or a string of lights, a hung lantern
    or star (in the air with nothing under them they floated)."""
    ends = []
    for p in parts:
        k = p.get("kind")
        if k in ("garland", "lights"):
            ends += [list(p["from"]), list(p["to"])]
        elif k in ("lantern", "star"):
            ends.append(_at(p))
    done = []
    # under a roof a hung thing hangs from the roof's timbers, on a cord: no post stands on the floor for it
    roofs = [p for p in parts if p.get("kind") == "room" and p.get("roof", "beams") != "none"]
    for e in ends:
        e = (list(e) + [0.0])[:3]
        over = next((r for r in roofs if abs(e[0] - _at(r)[0]) <= r["size_m"][0] / 2
                     and abs(e[1] - _at(r)[1]) <= r["size_m"][1] / 2 and e[2] < r["size_m"][2]), None)
        if over and e[2] >= POST_FROM_M:
            o.pole("cord", [e[0], e[1], e[2] + 0.15], [e[0], e[1], _at(over)[2] + over["size_m"][2]], 0.03, "rope")
            continue
        if e[2] < POST_FROM_M or any(math.hypot(e[0] - d[0], e[1] - d[1]) < POST_NEAR_M for d in done):
            continue
        held = False
        for cx, cy, hx, hy, z0, z1, yaw in o.solids:
            lx, ly = _rot(e[0] - cx, e[1] - cy, -yaw)
            if abs(lx) <= hx + POST_NEAR_M and abs(ly) <= hy + POST_NEAR_M and z1 >= e[2] - 0.3:
                held = True
                break
        if not held:
            done.append(e)
            o.pole("post", [e[0], e[1], 0.0], [e[0], e[1], e[2] + 0.2], 0.09, "timber")
            o.solids.append([round(e[0], 3), round(e[1], 3), 0.06, 0.06, 0.0, round(e[2] + 0.2, 3), 0.0])


def _on_land(o, p):
    """A part written on level ground, stood on the land where the land rises under it (a far village, a wall,
    a tree: written at z = 0, it stood buried in a hill or hidden behind one)."""
    q = p
    for k in ("at", "from", "to"):
        v = p.get(k)
        if isinstance(v, list) and len(v) >= 2 and (len(v) == 2 or not v[2]):
            z = land_z(o, v[0], v[1])
            if z > 0.05:
                q = dict(q, **{k: [v[0], v[1], round(z, 3)]})
    return q


RAIL_SNAP_M = 4.0          # a garland whose middle is this near a rail hangs along that rail
RAIL_ON_M = 0.5            # ... unless both its ends are already this near it
RAIL_ALONG_COS = math.cos(math.radians(30))   # ... and only one running along it: one across it is across the deck


def _seg_dist(q, a, b):
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    ll = dx * dx + dy * dy or 1e-9
    t = max(0.0, min(1.0, ((q[0] - ax) * dx + (q[1] - ay) * dy) / ll))
    return math.hypot(q[0] - (ax + t * dx), q[1] - (ay + t * dy)), t


RAIL_HELD_M = 0.5          # a garland end this near a post, pole or solid is held there: it is left as put


def _held(o, e) -> bool:
    """Whether something built holds a hung end: a pole passing near it, or a solid it rests on or against."""
    for s_ in o.structure:
        if s_.get("kind") == "pole":
            a, b = s_["from"], s_["to"]
            d = [b[j] - a[j] for j in range(3)]
            ll = sum(v * v for v in d) or 1e-9
            t = max(0.0, min(1.0, sum((e[j] - a[j]) * d[j] for j in range(3)) / ll))
            if math.dist(e, [a[j] + t * d[j] for j in range(3)]) <= RAIL_HELD_M:
                return True
    for cx, cy, hx, hy, z0, z1, yaw in o.solids:
        lx, ly = _rot(e[0] - cx, e[1] - cy, -yaw)
        if abs(lx) <= hx + RAIL_HELD_M and abs(ly) <= hy + RAIL_HELD_M and z0 - RAIL_HELD_M <= e[2] <= z1 + RAIL_HELD_M:
            return True
    return False


def on_rail(p: dict, rails: list) -> dict | None:
    """A garland hung along the nearest deck rail, where a plan put it near one: along the rail's top, as long as it
    was (no longer than the rail), its middle where its own middle falls on the rail. One across the deck between
    two rails is not hung (None). A garland far from any rail hangs where it was put. (A plan hung a ship's four
    garlands in a 13 m square round a deck 7.5 m wide: two stood on posts out over the sea and two across the deck,
    12-14.)"""
    a, b = [float(v) for v in p["from"]], [float(v) for v in p["to"]]
    if not rails:
        return p
    mid = [(a[j] + b[j]) / 2 for j in range(3)]
    best = min(rails, key=lambda r: _seg_dist(mid, r[0], r[1])[0])
    d, t = _seg_dist(mid, best[0], best[1])
    if d > RAIL_SNAP_M or (_seg_dist(a, *best)[0] <= RAIL_ON_M and _seg_dist(b, *best)[0] <= RAIL_ON_M):
        return p
    r0, r1 = best
    rl = math.dist(r0[:2], r1[:2]) or 1e-9
    u = [(r1[0] - r0[0]) / rl, (r1[1] - r0[1]) / rl]
    gl = math.dist(a[:2], b[:2])
    if gl > 1e-6 and abs(((b[0] - a[0]) * u[0] + (b[1] - a[1]) * u[1]) / gl) < RAIL_ALONG_COS:
        return None
    half = min(gl, rl) / 2
    c = max(half, min(rl - half, t * rl))
    z = max(r0[2], r1[2])
    at = lambda s_: [round(r0[0] + u[0] * s_, 3), round(r0[1] + u[1] * s_, 3), round(z, 3)]  # noqa: E731
    return dict(p, **{"from": at(c - half), "to": at(c + half), "sag_m": min(float(p.get("sag_m", 0.25)), 0.2)})


def build(plan: dict) -> dict:
    if plan.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} plan")
    o = _Out([[0.0, 0.0, SCATTER_MID_M]] + [
        [sp["at"][0], sp["at"][1], SCATTER_SPOT_M] for sp in (plan.get("spots") or {}).values()
        if isinstance(sp, dict) and isinstance(sp.get("at"), list) and len(sp["at"]) >= 2])
    o.ground = next((g["material"] for g in plan.get("ground") or [] if g.get("material") != "water"), None)
    o.written = bool(plan.get("posts"))
    o.night = bool(plan.get("night"))
    for g in plan.get("ground") or []:      # the far ground and water, out to the horizon
        o.structure.append({"kind": "ground", "name": g.get("name", "ground"), "material": o.mat(g["material"]),
                            "extent_m": g.get("extent_m", 6000), "z_m": g.get("z_m", -0.1),
                            **({"center": g["center"]} if g.get("center") else {})})
    if any(g.get("material") == "water" for g in plan.get("ground") or []):
        o.dry = [(float((g.get("center") or [0, 0])[0]), float((g.get("center") or [0, 0])[1]),
                  float(g.get("extent_m", 6000)) / 2) for g in plan["ground"] if g.get("material") != "water"]
    parts = list(plan.get("parts") or [])
    for p in parts:
        if p.get("kind") not in KINDS:
            raise ValueError(f"unknown part kind {p.get('kind')!r}")
    # (the land's rises first, then what stands on the land, then what grows round what stands; garlands last, on
    # the rails built before them)
    for p in sorted(parts, key=lambda q: {"rise": 0, "cover": 2, "garland": 3}.get(q["kind"], 1)):
        if p["kind"] == "garland" and o.rails and isinstance(p.get("from"), list) and isinstance(p.get("to"), list) \
                and not (_held(o, [float(v) for v in (list(p["from"]) + [0.0])[:3]])
                         and _held(o, [float(v) for v in (list(p["to"]) + [0.0])[:3]])):
            # (one strung between posts, pilings or walls stays where it is strung: only a loose one goes to a rail)
            q = on_rail(p, o.rails)
            parts[parts.index(p)] = q if q is not None else {"kind": "_gone"}
            if q is None:
                continue
            p = q
        try:
            KINDS[p["kind"]](o, _on_land(o, p) if o.rises and p["kind"] not in LAND_KINDS else p)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            # (said with the part and what it was given: a bare "TypeError float() argument ... not 'list'" told the
            # plan's writer nothing to mend, and it failed the same way twice more, 12-14)
            given = {k: v for k, v in p.items() if not str(k).startswith("_") and k not in ("kind", "name")}
            raise ValueError(f'part "{p.get("name")}" ({p["kind"]}) cannot be built from {json.dumps(given)[:300]}: '
                             f'{type(exc).__name__} {exc}') from exc
    parts = [p for p in parts if p.get("kind") != "_gone"]
    if plan.get("posts"):               # (a plan the model wrote; a world written by hand hangs things as it says)
        _posts(o, parts)
    mats = {m: dict(MATERIALS[m]) for m in sorted(o.used) if m in MATERIALS}
    for m, over in (plan.get("materials") or {}).items():   # (a plan's own colour for a material of the list)
        mats.setdefault(m, dict(MATERIALS.get(over.get("like", m), {})))
        mats[m].update({k: v for k, v in over.items() if k != "like"})
    mats.update(o.own)
    return {"structure": o.structure, "lights": o.lights + list(plan.get("lights") or []), "materials": mats,
            "solids": o.solids}


def for_place(world: dict, place: str) -> dict | None:
    """A story's world as one of its places sees it: the same parts in that place's frame (the place's origin at
    [0, 0, 0], turned by its "yaw_deg"), with the place's stage and spots. None for a place the world does not hold.

    A story world is a world/1 plan with "places": {name: {"origin": [x, y, z], "yaw_deg", "stage_m": [W, D, H],
    "spots": {piece id: {"at": [x, y], "facing": [dx, dy]}}}}: every place of the story stands in the one world."""
    pl = (world.get("places") or {}).get(place)
    if not pl:
        return None
    ox, oy, oz = (list(pl.get("origin") or [0, 0, 0]) + [0.0])[:3]
    yaw = float(pl.get("yaw_deg") or 0.0)

    def pt(v):
        v = list(v)
        x, y = _rot(v[0] - ox, v[1] - oy, -yaw)
        return [round(x, 4), round(y, 4)] + ([round(v[2] - oz, 4)] if len(v) > 2 else [])
    parts = []
    for q in world.get("parts") or []:
        q = dict(q)
        if isinstance(q.get("area"), list):
            q["area"] = [pt(list(v)[:2] + [0.0])[:2] for v in q["area"]]
        for k in ("at", "to", "from", "front", "center"):
            if isinstance(q.get(k), list):
                q[k] = pt(q[k] if k == "front" or len(q[k]) > 2 else list(q[k]) + [0.0])
        if isinstance(q.get("stays"), list):
            q["stays"] = [pt(v) for v in q["stays"]]
        if yaw and q.get("kind") not in ("pole", "lights"):
            q["yaw_deg"] = float(q.get("yaw_deg") or 0.0) - yaw
        parts.append(q)
    ground = [dict(g, z_m=round(float(g.get("z_m", -0.1)) - oz, 4)) for g in world.get("ground") or []]
    return {"schema": SCHEMA, "stage_m": list(pl["stage_m"]), "ground": ground, "parts": parts,
            "spots": dict(pl.get("spots") or {}), "night": world.get("night"),
            **({"camera_r_m": pl["camera_r_m"]} if pl.get("camera_r_m") else {}),
            **({"all_round": True} if pl.get("all_round") else {}),
            **({"materials": world["materials"]} if world.get("materials") else {})}



# 12-13: a place's piece that is far off is its land, never a thing on its stage. Savior's fields spec gave its one
# piece as "A stone village ... on the distant horizon", 80 m: given a spot, it was built as one solid on the stage,
# over the drawing's huts and walls, a grey lump in every shot (the plan's own "town" part is the village, far off)
import re as _re_  # noqa: E402
import sys as _sys_  # noqa: E402
FAR_LANDMARK_M = 25.0        # a landmark longer than this is land, not a thing to stand by
# A trial (12-26), off unless STORY_KEYS_BIG_M is set to a length in metres: a landmark longer than THAT is left to
# the place's plan to build from its parts (a mast, a hull, a building, a wall) and is not drawn and shaped as one
# object. Asked for as single objects, a deck's 20 m "tall wooden mast rising through the deck" was made a whole
# sailing ship and stood on the deck, and a quay's 12 m "low stone warehouse with a wreath on its door" a wreath
# 12 m high. BIG_TRIAL tells scenes/world_plan.py to say so to the plan's writer.
import os as _os_  # noqa: E402
try:
    BIG_TRIAL = float(_os_.environ.get("STORY_KEYS_BIG_M") or 0) > 0
    FAR_LANDMARK_M = float(_os_.environ.get("STORY_KEYS_BIG_M") or 0) or FAR_LANDMARK_M
except ValueError:
    BIG_TRIAL = False
FAR_WORDS = _re_.compile(r"\b(distant|distance|horizon|far[- ]off|far away|afar|faraway)\b", _re_.I)


def far_off(p: dict) -> bool:
    """Is this spec piece far land (a landmark beyond the stage) and not a thing that stands on it?"""
    if not isinstance(p, dict) or p.get("kind") != "landmark":
        return False
    lm = p.get("longest_m")
    return (isinstance(lm, (int, float)) and lm > FAR_LANDMARK_M) or bool(FAR_WORDS.search(str(p.get("look") or "")))


def without_far(spec: dict) -> dict:
    """The spec with its far-off pieces left to the land (far_off): each place phrase that named one names the
    floor, as a phrase naming the land does."""
    far = {p.get("id") for p in spec.get("pieces") or [] if far_off(p)}
    if not far:
        return spec
    named = {ph: ("floor" if v in far else v) for ph, v in (spec.get("named_places") or {}).items()}
    print(f"far off, left to the land: {', '.join(sorted(far))}", file=_sys_.stderr)
    return dict(spec, pieces=[p for p in spec["pieces"] if p.get("id") not in far], named_places=named,
                _far_left_out=sorted(far))
