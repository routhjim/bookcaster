"""The land of a solid world, laid from its drawn sheet: how the ground lies and what grows on it.

The sheet is read as nine parts (near, middle and far; left, centre and right): what covers the ground in each, how
thickly, and how the land lies there (concept.read_sheet "land"). Each part's own colour is taken from the picture.
From that, code lays the land round the stage by rule, so no ground is left bare for want of a named part:

- "rise" parts: the land's rolling, as rounded rises of the height the picture shows, each its part's colour;
- "cover" parts: what grows, as a few tiles built once and cloned over the ground (world_parts.cover).

The camera of the sheet stands south of the stage looking north: left is west, near is the stage and its rim. What
lies behind that camera is not in the picture: it is laid as what lies before it, turned about.

    lay(plan, read) -> the plan with its land (its own far hills left out: the land's rises stand for them)
"""
import hashlib
import math
import os
import random
import re
import sys

COLS = ("left", "centre", "right")
ROWS = ("near", "middle", "far")
# a row of the picture as a ring round the stage's middle: from and to, in metres beyond the stage's edge
RISE_WIDE_MOST_M = 160.0   # a rise of the land is no wider than this (wider, it reads as a slab, not a hill)
RINGS = {"near": (0.0, 18.0), "middle": (18.0, 80.0), "far": (80.0, 420.0)}
# how the land lies, as metres of height in each ring
LIES = {"level": (0, 0, 0), "slope": (0.6, 4, 18), "low hills": (1.2, 8, 35), "high hills": (1.8, 16, 80)}
# what covers the ground, as a form world_parts.cover builds (None: nothing stands on it) and a material like it
COVERS = {"grain": ("crop", "crop"), "tall grass": ("crop", "dry_grass"), "short grass": ("grass", "grass"),
          "dry grass": ("grass", "dry_grass"), "straw": ("straw", "crop"),
          "bushes": ("bush", "scrub"), "stones": ("stones", "stone"), "trees": ("bush", "scrub"),
          "paving": (None, "stone"), "bare earth": (None, "earth"), "sand": (None, "sand"), "snow": (None, "snow"), "water": (None, "water")}
# what else stands scattered on it, as a second thin cover of its own material
ALSO = {"bushes": ("bush", "scrub"), "stones": ("stones", "stone"), "trees": ("bush", "scrub")}
# a ground its words say is laid (cobbles, paving, flags): its near and middle "stones" are the paving itself, not
# loose stones lying on it (a cobbled quay was built as a field of scattered grey-white lumps, 12-13)
SNOW_RX = r"(?<!no )(?<!without )\bsnow(y|s|ed|fall|drifts?)?\b|\bsnow-\w+"      # a place's words lay snow on its ground
SNOW_DEEP_RX = r"\b(deep|thick|heavy) snow|snow-?(covered|bound|drifts?)|(covered|blanketed|buried) (in|with|by|under) snow"
PAVED_RX = r"\b(cobble\w*|paved|paving|flagstones?|flags|setts)\b"
LAND_EXTENT_M = 6000.0     # a land ground cut back from the water: this wide, its edge at the stage's edge
ALSO_OWN = 0.35            # what stands scattered keeps this much of its own kind's colour, the rest the drawing's there
ALSO_SHADE = 0.75          # ... and is this much as light: it reads against the ground it stands on
ALSO_KIT = {"scrub": "#4d5a34", "stone": "#6f6a62"}     # (sets/world_parts.py MATERIALS: their own colours)


def also_colour(kind: str, drawn: str) -> str:
    """The colour of a thing scattered over the land (ALSO): its kind's own colour taken most of the way to the
    drawing's colour where it stands, a shade darker."""
    a, b = ALSO_KIT.get(kind, drawn).lstrip("#"), drawn.lstrip("#")
    mix = [int(a[i:i + 2], 16) * ALSO_OWN + int(b[i:i + 2], 16) * (1 - ALSO_OWN) for i in (0, 2, 4)]
    return "#" + "".join(f"{max(0, min(255, round(v * ALSO_SHADE))):02x}" for v in mix)
BUILT_ROUGH = ("stone", "plaster", "brick")
TILE_M = {"near": 4.0, "middle": 12.0}        # a ground cover's tile in each ring
FAR_TILE_M = 36.0          # the far ring: its colour, its rises, and scrub as few large masses on tiles this wide ...
FAR_COVER_M = 260.0        # ... out to this far beyond the stage's edge
STAGE_CLEAR_M = 3.0        # the land stays level this far beyond the stage's edge
RISES_PER_PART = 3         # a part's rolling: this many rounded rises over one another
BAND_NEAR = 0.45           # of the picture's land (below its horizon), the lowest share is "near" ...
BAND_MID = 0.35            # ... the next "middle", the rest up to the horizon "far"


def _rnd(*k):
    return random.Random(int(hashlib.sha1("|".join(map(str, k)).encode()).hexdigest()[:8], 16)).random


def bands(h: int, horizon: float) -> dict:
    """The rows of a picture h high whose sky ends at `horizon` (a share of h from the top): {row: (y0, y1)}."""
    top = int(h * min(max(horizon, 0.05), 0.8))
    land = h - top
    a, b = top + int(land * (1 - BAND_NEAR - BAND_MID)), top + int(land * (1 - BAND_NEAR))
    return {"far": (top, max(a, top + 1)), "middle": (a, max(b, a + 1)), "near": (b, h)}


def crops(picture, horizon: float, out_dir) -> dict:
    """{(row, col): file}: the picture's nine parts cut out, each to be looked at alone. A far part is cut with the
    sky over it, so what stands against the sky is seen as it stands."""
    from pathlib import Path
    from PIL import Image
    im = Image.open(picture).convert("RGB")
    w, h = im.size
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for r, (y0, y1) in bands(h, horizon).items():
        if r == "far":
            y0 = max(0, y0 - (y1 - y0) * 2)
        for i, c in enumerate(COLS):
            f = out_dir / f"{r}_{c}.png"
            im.crop((w * i // 3, y0, w * (i + 1) // 3, y1)).save(f)
            out[(r, c)] = f
    return out


SKY_TOP = 0.08             # a picture's sky colour: the brighter part of its top rows ...
SKY_NEAR = 45.0            # ... and a far part's pixel this near it (RGB 0-255) is sky, not land
SKY_LAND_LEAST = 0.15      # ... unless the land left would be less than this share of the part


THING_BOX_MOST = 0.5       # a "thing" boxed over more of the picture than this is the land itself (a field, a quay)


def colours(picture, horizon: float, boxes: list | None = None) -> dict:
    """{(row, col): "#rrggbb"}: the middle colour of each of the nine parts of the picture's land. `boxes`: where
    the picture's things stand (x0, y0, x1, y1 as shares): the land's colour is taken clear of them."""
    from PIL import Image
    im = Image.open(picture).convert("RGB")
    im.thumbnail((240, 240))
    w, h = im.size
    out = {}
    # (the far land's colour without the sky's: a horizon read too high left a ship's far shore of dark rocks and
    # firs mostly sky in its cell, and the hills were built a pale tan, 12-14)
    top = sorted(zip(*[iter(im.crop((0, 0, w, max(1, int(h * SKY_TOP)))).tobytes())] * 3), key=sum)
    sky = top[len(top) * 3 // 4] if top else None
    # (nor what stands before it: a harbour's far shore of snowy rock, behind a moored boat's tan sail and its
    # mast, was built as tan dunes, 12-15)
    bx = [[float(v) for v in b[:4]] for b in boxes or [] if isinstance(b, (list, tuple)) and len(b) >= 4]
    bx = [b for b in bx if (b[2] - b[0]) * (b[3] - b[1]) <= THING_BOX_MOST]
    data = im.load()
    for r, (y0, y1) in bands(h, horizon).items():
        hidden = []
        for i, c in enumerate(COLS):
            xs, ys = range(w * i // 3, w * (i + 1) // 3), range(y0, max(y1, y0 + 1))
            at = [(x, y) for y in ys if y < h for x in xs]
            if not at:
                continue
            clear = [(x, y) for x, y in at
                     if not any(b[0] <= (x + 0.5) / w <= b[2] and b[1] <= (y + 0.5) / h <= b[3] for b in bx)] if bx else at
            if len(clear) < len(at) * SKY_LAND_LEAST:
                hidden.append(c)
            else:
                at = clear
            px = sorted((data[x, y] for x, y in at), key=sum)
            if r == "far" and sky:
                land_ = [q for q in px if math.dist(q, sky) > SKY_NEAR]
                px = land_ if len(land_) >= len(px) * SKY_LAND_LEAST else px
            # (the middle of the brighter half: a night picture's ground is mostly shadow, and its colour is the
            # lit part's)
            m = px[len(px) * 3 // 4]
            out[(r, c)] = "#%02x%02x%02x" % m
        # (a part of the row all behind its things is the colour of the nearest part of the row that is seen)
        seen = [c for c in COLS if (r, c) in out and c not in hidden]
        for c in hidden:
            if seen:
                out[(r, c)] = out[(r, min(seen, key=lambda s_: abs(COLS.index(s_) - COLS.index(c))))]
    return out


def thing_boxes(picture) -> list:
    """The boxes of the things a picture's reader found in it (scenes/concept.py boxes_file), as one list; none
    where it was never boxed."""
    import json
    from pathlib import Path
    try:
        f = sorted(Path(picture).parent.glob(f"{Path(picture).stem}.boxes*.json"))[-1]
        return [b for bs in json.loads(f.read_text()).get("boxes") or [] for b in bs if len(b) >= 4]
    except Exception:                     # noqa: BLE001  (no boxes: the whole part's colour, as before)
        return []


# a room's own surfaces in its sheet, seen through the fourth wall: where each is looked for (shares of the
# picture: x from, x to, y from, y to), clear of most of what stands against it
ROOM_PARTS = {"wall": (0.3, 0.7, 0.14, 0.4), "floor": (0.25, 0.75, 0.82, 0.98), "roof": (0.2, 0.8, 0.0, 0.08)}
FREE_SHARES = (0.2, 0.14, 0.1)   # the patch sizes tried, largest first (shares of the picture's height)
FREE_COVER_MOST = 0.03     # a wall's patch may lie this much under a box's edge (a fireplace's box reaches up its breast)
ROOM_PARTS_WALL_BAND = (0.0, 1.0, 0.06, 0.55)   # where a room's sheet shows its walls (x from, x to, y from, y to)
ROOM_LIKE = {"wall": "rough_wall", "floor": "earth", "roof": "timber"}
DADO_M = 1.0               # how high a room's lower band of walls stands, where its sheet shows one


def room_colours(picture) -> dict:
    """{"wall" | "floor" | "roof": "#rrggbb"}: the colour of each of a room's surfaces in its drawn sheet (the
    middle of the brighter half, as the land's)."""
    from PIL import Image
    im = Image.open(picture).convert("RGB")
    im.thumbnail((240, 240))
    w, h = im.size
    out = {}
    for k, (x0, x1, y0, y1) in ROOM_PARTS.items():
        px = sorted(im.crop((int(w * x0), int(h * y0), max(int(w * x1), int(w * x0) + 1),
                             max(int(h * y1), int(h * y0) + 1))).getdata(), key=sum)
        if px:
            out[k] = "#%02x%02x%02x" % px[len(px) * 3 // 4]
    return out


SWATCH_SHARE = 0.2         # a swatch is a square this share of the picture's height on a side
SWATCH_STEP = 0.25         # ... looked for at steps of this share of its own side
SWATCH_EDGES = 0.6         # how much a patch's outlines count against it, beside how its blocks differ
SWATCH_EDGE = 0.22         # of a tile's side, the rim where the patch gives way to itself moved (the seam's cover)
SWATCH_PX = 512            # the size a swatch's tile is saved at
# how much of the sheet's height a room's back wall stands in, and how much nearer than it the floor in front lies:
# what one swatch's side is in metres follows from them and the room's height
ROOM_WALL_SHARE = 0.55
ROOM_FLOOR_NEARER = 1.6


def swatch(picture, part, out):
    """The evenest square patch of one part of a picture (x from, x to, y from, y to, as shares): the piece of a
    wall or a floor with the least standing against it, cut out and mirrored into a tile that repeats without a
    seam. -> (file, the patch's side as a share of the picture's height), or None."""
    from pathlib import Path
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat
    im = Image.open(picture).convert("RGB")
    W, H = im.size
    x0, x1, y0, y1 = int(W * part[0]), int(W * part[1]), int(H * part[2]), int(H * part[3])
    side = int(min(H * SWATCH_SHARE, x1 - x0, y1 - y0))
    if side < 24:
        return None
    step = max(4, int(side * SWATCH_STEP))
    found = []
    for y in range(y0, y1 - side + 1, step):
        for x in range(x0, x1 - side + 1, step):
            c = im.crop((x, y, x + side, y + side))
            # (even: its coarse blocks all of one colour, and no hard outline in it; a door, a lamp, a hung bunch
            # or a thing against it makes the blocks differ or draws an edge)
            small = c.resize((8, 8), Image.BOX)
            edges = ImageStat.Stat(c.convert("L").filter(ImageFilter.FIND_EDGES).crop((2, 2, side - 2, side - 2))).mean[0]
            found.append((sum(ImageStat.Stat(small).stddev) + SWATCH_EDGES * edges,
                          -sum(ImageStat.Stat(small).mean), len(found), c))
    if not found:
        return None
    # of the evenest fifth, the best lit: the evenest of all is the corner in deepest shadow
    even = sorted(found)[:max(1, len(found) // 5)]
    c = min(even, key=lambda t: t[1])[3]
    # made to repeat without a seam: the patch in its middle, and toward its edges the same patch moved half its
    # own width and height (whose edges meet themselves). (Mirrored instead, a wall read as patterned paper and a
    # floor as a carpet, 11-30.)
    c = c.resize((SWATCH_PX, SWATCH_PX), Image.LANCZOS)
    moved = ImageChops.offset(c, SWATCH_PX // 2, SWATCH_PX // 2)
    mask = Image.new("L", (SWATCH_PX, SWATCH_PX), 0)
    m = int(SWATCH_PX * SWATCH_EDGE)
    ImageDraw.Draw(mask).rectangle((m, m, SWATCH_PX - m, SWATCH_PX - m), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(m * 0.45))
    tile = Image.composite(c, moved, mask)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tile.save(out)
    return out, side / H


def bare_parts(bare: dict | None) -> dict:
    """The parts of a room's sheet its surfaces are cut from: where the sheet was seen to show each bare
    (concept.read_bare: "wall", "low", "floor" boxes), else the fixed shares of ROOM_PARTS. The lower band only
    where the walls were seen to have two finishes."""
    parts = dict(ROOM_PARTS)
    for k in ("wall", "low", "floor"):
        b = (bare or {}).get(k)
        if (bare or {}).get("checked") and not b:
            parts.pop(k, None)              # (seen not to be bare where the sheet shows it: no swatch, its words')
            continue
        if k == "low" and not (bare or {}).get("two"):
            continue
        if isinstance(b, list) and len(b) == 4:
            parts[k] = (float(b[0]), float(b[2]), float(b[1]), float(b[3]))
    return parts


# a room's surface as its drawing's words name it, where no bare patch of it could be cut: (pattern, material)
WALL_SAID = ((r"panell?(ed|ing)|wainscot", "timber"), (r"wall ?paper|papered", "plaster"), (r"plaster", "plaster"),
             (r"brick", "brick"), (r"stone|masonry", "stone"), (r"timber|wood|plank", "timber"))
FLOOR_SAID = ((r"carpet", "wool"), (r"oak|board|plank|wood|parquet", "planks"), (r"flag|stone|tile", "stone"),
              (r"earth|dirt|mud", "earth"), (r"straw|rush", "dry_grass"))


def said_finish(said: str, k: str):
    """The material the drawing's own words give a room's "wall", "floor" or "roof" (its ceiling), from their
    statement of it ("the walls are papered in a dark green pattern" -> plaster; "the floor is wide oak boards" ->
    planks), or None. (12-04: the first sentence naming a wall was taken, "built into the wall, a stone
    fireplace", and the study's papered walls were built of stone.)"""
    tail = said_statement(said, k)
    if not tail:
        return None
    if k == "roof":
        return "plaster" if re.search(r"plaster|white|plain|painted", tail) else "timber" if re.search(
            r"beam|timber|rafter", tail) else None
    for rx, m in (WALL_SAID if k == "wall" else FLOOR_SAID):
        if re.search(rx, tail):
            return m
    return None


def said_statement(said: str, k: str) -> str:
    """The words of the drawing's statement of a room's walls, floor or ceiling ("the walls are papered in a dark
    green pattern"), lower case, or ""."""
    word = {"wall": r"walls?", "floor": r"floors?", "roof": r"(?:ceiling|roof)"}[k]
    m = re.search(rf"\bthe {word}\s+(?:is|are|was|were|of|in)\b([^.;]*)", str(said or "").lower())
    if not m:
        return ""
    return re.split(r",\s*(?:and\s+)?the\s+", m.group(1))[0].strip()


SAID_SHADES = {"dark": 0.55, "deep": 0.65, "pale": 1.35, "light": 1.25}
SAID_CHROMA = 0.5          # a room's surfaces are this much less vivid than the colour word's own
NOT_COLOURS = ("oak", "pine", "walnut", "mahogany", "iron")


def said_colour(said: str, k: str):
    """The colour the drawing's statement of a room's walls, floor or ceiling names ("papered in a dark green
    pattern" -> a dark green), as "#rrggbb", or None."""
    tail = said_statement(said, k)
    if not tail:
        return None
    try:
        import sys as _sys
        from pathlib import Path as _P
        _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "places"))   # (run from any step: its words table)
        import pieces as PC
    except ImportError:
        return None
    toks = re.findall(r"[a-z]+", tail)
    # (a wood's name is no colour for a wall's paper; for a floor of boards it is: "wide oak boards" are oak's)
    ok = lambda t: t in PC.COLOURS and (k == "floor" or t not in NOT_COLOURS)   # noqa: E731
    first = next((i for i, t in enumerate(toks) if ok(t)), None)
    if first is None:
        return None
    # (a compound colour is both its words: "grey-brown" planks and stone "in grey and tan" were said grey, and the
    # hall's brown planks and the stable's tan stone were then too far from it to be its walls, 12-05)
    labs = [PC.COLOURS[toks[first]]]
    for t in toks[first + 1:]:
        if ok(t):
            labs.append(PC.COLOURS[t])
        elif t not in SAID_JOINS:
            break
    lab = [sum(c[i] for c in labs) / len(labs) for i in range(3)]
    sh = next((SAID_SHADES[t] for t in toks if t in SAID_SHADES), 1.0)
    lab[0] = max(5.0, min(95.0, lab[0] * sh))
    lab[1], lab[2] = lab[1] * SAID_CHROMA, lab[2] * SAID_CHROMA   # (a room's paper and paint, muted: not a flag's)
    return "#%02x%02x%02x" % tuple(PC._lab_srgb(lab))


def even_patches(picture, part, k: int = 3, share: float = None, scored: bool = False) -> list:
    """The k evenest square patches of a part of a picture (x from, x to, y from, y to, as shares), apart from each
    other: [x0, y0, x1, y1] boxes in shares, evenest first. (Candidates for a room's bare wall or floor beside the
    one the judge points at: one patch held a candlestick and the study's papered walls were never cut, 12-04.)"""
    from PIL import Image, ImageFilter, ImageStat
    im = Image.open(picture).convert("RGB")
    W, H = im.size
    x0, x1, y0, y1 = int(W * part[0]), int(W * part[1]), int(H * part[2]), int(H * part[3])
    side = int(min(H * (share or SWATCH_SHARE), x1 - x0, y1 - y0))
    if side < 24:
        return []
    step = max(4, int(side * SWATCH_STEP))
    found = []
    for y in range(y0, y1 - side + 1, step):
        for x in range(x0, x1 - side + 1, step):
            c = im.crop((x, y, x + side, y + side))
            small = c.resize((8, 8), Image.BOX)
            edges = ImageStat.Stat(c.convert("L").filter(ImageFilter.FIND_EDGES).crop((2, 2, side - 2, side - 2))).mean[0]
            # (its unevenness for its light: in the dark everything is even, and rows of books in shadow were
            # taken for the study's papered wall, 12-04)
            lum = max(ImageStat.Stat(small.convert("L")).mean[0], 25.0)
            found.append(((sum(ImageStat.Stat(small).stddev) + SWATCH_EDGES * edges) / lum, x, y))
    out = []
    for sc, x, y in sorted(found):
        if all(abs(x - a) >= side or abs(y - b) >= side for _, a, b in out):
            out.append((sc, x, y))
        if len(out) >= k:
            break
    boxes = [[x / W, y / H, (x + side) / W, (y + side) / H] for _, x, y in out]
    return [(sc, b) for (sc, _, _), b in zip(out, boxes)] if scored else boxes


def free_patch(picture, part, avoid: list, out, near: str | None = None) -> tuple | None:
    """The evenest square patch of a part of a picture that overlaps none of the boxes to avoid (everything the
    sheet shows: its pieces, its windows), cut into a seamless tile as swatch() does: -> (file, side as a share of
    the picture's height), or None. Bare wall by construction, not by a question (12-04: asked, the judge called a
    row of books plain wall, and the study was papered with bookshelves)."""
    def covered(b):              # (the share of the patch under any box: a box's edge may reach over bare wall)
        ar = (b[2] - b[0]) * (b[3] - b[1])
        return max([max(0.0, min(b[2], a[2]) - max(b[0], a[0])) * max(0.0, min(b[3], a[3]) - max(b[1], a[1])) / ar
                    for a in avoid] + [0.0])
    # (clear of every box, at the largest size that fits between them: a patch reaching under the fireplace's box
    # took in the candlestick on its mantel)
    cands = sorted((sc, b) for share in FREE_SHARES for sc, b in even_patches(picture, part, 40, share, scored=True)
                   if covered(b) <= FREE_COVER_MOST)
    # (the evenest of every size, together: largest first, a bookcase the judge gave no box held the one large
    # patch clear of every box, and the paper between the boxes was never tried)
    # (not one in deep shadow: the evenest is often the darkest, and with its lightness counting half against the
    # named colour, the forge's stone walls were cut from the dark of its doorway and stood black, 12-05)
    lums = _lums(picture, [b for _, b in cands])
    floor_l = sorted(lums)[len(lums) // 2] * FREE_DARK_K if lums else 0.0
    for (_, b), lu in zip(cands, lums):
        if lu < floor_l:
            continue
        got = swatch(picture, (b[0], b[2], b[1], b[3]), out)
        # near: the colour the drawing's words name for it ("#rrggbb"): a patch far from it is something unboxed
        # standing there (the study's floor patch was its curtains' burgundy hem, 12-04)
        if not near or not got or _lab_dist(patch_colour(got[0]), near, FREE_NEAR_L) <= FREE_NEAR_DE:
            return at_middle(got, picture, [c for _, c in cands]) if got else got
    return None


FREE_DARK_K = 0.6     # a wall's patch is no darker than this share of its clear patches' middle lightness


def _lums(picture, boxes: list) -> list:
    """The median luminance (0-255) of each box of a picture."""
    from PIL import Image, ImageStat
    im = Image.open(picture).convert("L")
    W, H = im.size
    return [ImageStat.Stat(im.crop((int(b[0] * W), int(b[1] * H), max(int(b[2] * W), int(b[0] * W) + 1),
                                    max(int(b[3] * H), int(b[1] * H) + 1)))).median[0] for b in boxes]


def at_middle(got, picture, boxes: list):
    """The cut tile's colours scaled so its middle is the middle of every bare patch of its part (the median of
    their medians): the evenest patch is often the one a lamp lights (the quarters' was 40% lighter than their
    grey walls, and lit again by the set's lamps it stood beige, 12-04)."""
    try:
        from PIL import Image
        import numpy as np
        im = np.asarray(Image.open(picture).convert("RGB"), dtype=np.float32)
        H, W = im.shape[:2]
        meds = [np.median(im[int(b[1] * H):max(int(b[3] * H), int(b[1] * H) + 1),
                             int(b[0] * W):max(int(b[2] * W), int(b[0] * W) + 1)].reshape(-1, 3), axis=0) for b in boxes]
        tile = np.asarray(Image.open(got[0]).convert("RGB"), dtype=np.float32)
        have = np.median(tile.reshape(-1, 3), axis=0)
        # (only the patches of its own hue: an unboxed bookcase's dark wood is no part of the paper's light, 12-04)
        lab = lambda c: _lab_of(tuple(int(v) for v in c))   # noqa: E731
        hl = lab(have)
        same = [lab(m)[0] for m in meds if math.hypot(lab(m)[1] - hl[1], lab(m)[2] - hl[2]) <= FREE_HUE_DE]
        if len(same) < FREE_MIDDLE_LEAST:
            return got
        want_l = float(np.median(same))
        k = float(np.clip(_lum_of_l(want_l) / max(_lum_of_l(hl[0]), 1e-4), *FREE_MIDDLE_K)) ** (1 / 2.2)
        Image.fromarray(np.clip(tile * k, 0, 255).astype(np.uint8)).save(got[0])
    except Exception:                    # noqa: BLE001  (unscaled: the tile as cut)
        return got
    return got


FREE_HUE_DE = 8.0              # ... of the patches whose hue (Lab a, b) is this near the tile's
FREE_MIDDLE_LEAST = 4          # the tile is brought to its part's middle colour when this many bare patches say it
FREE_MIDDLE_K = (0.5, 1.5)     # ... by no more than these factors


FREE_NEAR_DE = 30.0     # a patch this far (CIE76) from the colour named for it is not it
# ... its lightness counted at this weight: words name a hue, the drawing's light sets how light it is (the hall's
# "grey-brown" planks stood in deep shadow, 12-05)
FREE_NEAR_L = 0.5
SAID_JOINS = {"and", "or", "with"}   # words a compound colour's words may stand on either side of


def _lab_of(rgb: tuple) -> tuple:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "places"))
    import pieces as PC
    return PC._srgb_lab(rgb)


def _lum_of_l(L: float) -> float:
    """CIE lightness -> relative luminance."""
    f = (L + 16) / 116
    return f ** 3 if f > 0.2069 else (f - 16 / 116) / 7.787


def _lab_dist(a, b, l_weight: float = 1.0) -> float:
    """CIE76 between two "#rrggbb", its lightness counted l_weight times."""
    if not a or not b:
        return 0.0
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "places"))
    import pieces as PC
    h = lambda x: tuple(int(x[i:i + 2], 16) for i in (1, 3, 5))   # noqa: E731
    la, lb = PC._srgb_lab(h(a)), PC._srgb_lab(h(b))
    return math.dist((la[0] * l_weight, la[1], la[2]), (lb[0] * l_weight, lb[1], lb[2]))


def room_swatches(picture, room_h: float, out_dir, bare: dict | None = None) -> dict:
    """{"wall" | "low" | "floor" | "roof": {"texture": file, "tile_m": metres to one repeat}}: a room's own
    surfaces cut from its drawn sheet, each a tile the engine lays over the solids."""
    from pathlib import Path
    out = {}
    for k, part in bare_parts(bare).items():
        got = swatch(picture, part, Path(out_dir) / f"{k}.png")
        if not got:
            continue
        m = got[1] / ROOM_WALL_SHARE * float(room_h) / (ROOM_FLOOR_NEARER if k == "floor" else 1.0)
        out[k] = {"texture": str(got[0]), "tile_m": round(max(0.6, m), 2)}
    return out


def finish_room(plan: dict, read: dict, cols: dict = None, swatches: dict = None) -> dict:
    """A place indoors, finished as its sheet shows it: the room's walls, floor and roof take their colour from
    the drawing and stand rough and unjointed (built of the plain stone of the list, a stable was a room of clean
    pale blocks, 11-30). -> the plan with the room's own materials."""
    rooms = [p for p in plan.get("parts") or [] if isinstance(p, dict) and p.get("kind") == "room"]
    if len(rooms) != 1:
        return plan
    if cols is None:
        try:
            cols = room_colours(read["sheet"])
        except Exception:                 # noqa: BLE001  (no picture to take colours from: the rough materials' own)
            cols = {}
    if swatches is None:
        try:                              # (the surfaces themselves, cut from the drawing: the room wears them)
            from pathlib import Path
            sheet = Path(read["sheet"])
            swatches = room_swatches(sheet, rooms[0]["size_m"][2], sheet.with_name(sheet.stem + "_swatches"),
                                     bare=read.get("bare"))
        except Exception:                 # noqa: BLE001  (no picture to cut: the colours alone)
            swatches = {}
    mats = dict(plan.get("materials") or {})
    room = dict(rooms[0])
    checked = bool((read.get("bare") or {}).get("checked"))
    for k, key in (("wall", "wall"), ("floor", "floor"), ("roof", "roof_material")):
        m = f"room_{k}"
        said = said_finish(read.get("said") or read.get("ground") or "", k) if k not in swatches \
            and checked else None
        floor_said = said_finish(read.get("said") or read.get("ground") or "", k) if k in ("floor", "roof") else None
        if floor_said and k in swatches:
            # a floor is seen at a slant in its drawing: cut out, its boards ran askew and its shadows tiled into
            # blotches (12-04). The material its words name, in the colour of the bare patch
            mats[m] = {"like": floor_said, "grime": 0.1}
            col = patch_colour(swatches[k].get("texture"))
            if col:
                mats[m].update(color=_lit(col, 70.0))
        elif said:
            # no bare stretch of it in the drawing: the surface its words name, in the colour they name or that
            # material's own (the colour of a fixed part of the picture was the curtains' or the chimney's)
            mats[m] = {"like": said, "grime": 0.1}
            col_ = said_colour(read.get("said") or "", k)
            if col_:
                mats[m]["color"] = col_
        else:
            mats[m] = {"like": ROOM_LIKE[k], "panel_m": [0, 0, 0], "grime": 0.15,
                       **({"color": _lit(cols[k], 90.0), "color2": _lit(cols[k], 75.0)} if k in cols else {}),
                       **({"preset": "picture", **swatches[k]} if k in swatches else {})}
        room[key] = m
    if checked and (read.get("bare") or {}).get("two") and "low" not in swatches and "wall" not in swatches:
        # two finishes seen, neither cut: paper above, panelling below, as the period's rooms are
        mats["room_wall"] = {"like": "plaster", "grime": 0.1}
        mats["room_wall_low"] = {"like": "timber", "grime": 0.1}
        room["dado"] = {"material": "room_wall_low", "height_m": DADO_M}
    if "low" in swatches:
        # the walls' lower band in its own finish (panelling under paper), cut from where the sheet shows it
        mats["room_wall_low"] = {"like": ROOM_LIKE["wall"], "panel_m": [0, 0, 0], "grime": 0.1,
                                 "preset": "picture", **swatches["low"]}
        room["dado"] = {"material": "room_wall_low", "height_m": DADO_M}
    # (the ground the room stands on shows through at its floor's own level: it is the floor's too)
    ground = [dict(g, material="room_floor") if not i else dict(g) for i, g in enumerate(plan.get("ground") or [])]
    return dict(plan, materials=mats, ground=ground, parts=[room if p is rooms[0] else p for p in plan["parts"]])


def patch_colour(path) -> str | None:
    """The middle colour of a cut patch (its median), or None."""
    try:
        from PIL import Image
        im = Image.open(path).convert("RGB").resize((32, 32))
    except Exception:                     # noqa: BLE001  (no patch: no colour)
        return None
    px = sorted(im.getdata(), key=sum)
    return "#%02x%02x%02x" % px[len(px) // 2]


def _lit(hexc: str, least: float = 70.0) -> str:
    """A colour raised so its brightest channel is at least `least` of 255 (the hue kept): the set is lit by its
    own lamps, and a ground painted in the picture's night shadow would stand black."""
    v = [int(hexc[i:i + 2], 16) for i in (1, 3, 5)]
    k = least / max(max(v), 1)
    return hexc if k <= 1 else "#%02x%02x%02x" % tuple(min(255, int(x * k)) for x in v)


BUILT_SAT_KEEP = 0.35      # how much of its colour's strength the drawing's pixel gives what is built of stone


def _plain(hexc: str, keep: float = BUILT_SAT_KEEP) -> str:
    """A colour with its strength (saturation) cut to `keep`, its lightness and hue kept: the drawing's pixel is the
    stone as its light shows it, and a firelit night drawing made every stone wall, hut and fire ring of Savior's
    fields red-brown (#974932) where its words say grey stone (12-13)."""
    import colorsys
    r, g, b = (int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, l_, s_ = colorsys.rgb_to_hls(r, g, b)
    return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in colorsys.hls_to_rgb(h, l_, s_ * keep))


def _sector(col: str, back: bool):
    """A column of the picture as a span of bearings (degrees, counter-clockwise from east) round the stage."""
    a0, a1 = {"left": (120.0, 180.0), "centre": (60.0, 120.0), "right": (0.0, 60.0)}[col]
    return (-a1, -a0) if back else (a0, a1)


# what the place's own words say covers its ground, as one of the sheet's covers (concept.LAND_COVERS): first match
# (grain is laid as dry grass: the "crop" tile is raised beds of boxes with pegs for stalks, and a barley field built
# of it read as blocks and pegs in every engine still, 12-02; the keys paint the tufts as the words name them)
SAID_COVERS = (("dry grass", r"\b(barley|wheat|grain|corn|crops?|harvest)\b"), ("tall grass", r"\btall grass"),
               ("dry grass", r"\b(dry|dried|parched) grass"), ("straw", r"\b(straw|stubble)\b"),
               ("short grass", r"\b(grass|meadow|pasture|lawn)\b"))


def said_cover(words: str):
    """The ground cover the place's own words name (its room line, its fixtures), or None."""
    low = str(words or "").lower()
    return next((k for k, rx in SAID_COVERS if re.search(rx, low)), None)


BUILT_FLOORS = ("planks", "timber", "tarred_timber", "painted_timber", "deck")


def built_floor(g: dict, mats: dict) -> bool:
    """A ground that is a built floor (a ship's deck, a boarded stage): its material, or the material it is like."""
    m = str(g.get("material") or "")
    like = str((mats.get(m) or {}).get("like") or "")
    return any(m == b or m.endswith("_" + b) or like == b for b in BUILT_FLOORS) or "deck" in str(g.get("name") or "")


def water_side(ground: list, wet: set, half: float, mats: dict | None = None) -> list:
    """The plan's grounds with its land cut back from the water the drawing shows. Every ground reaches the horizon
    unless it says otherwise, so a quay's cobbles at the stage's level lay over the harbour's water below them out to
    the horizon, and the harbour was built as a dry stony plain with no sea (12-13). With water read in the near or
    middle ground, each land ground standing above the water (one without a centre or extent of its own) ends at the
    stage's edge on the water's side: the side of the water cells' bearings, as the nearest of the four ways."""
    mats = mats or {}
    water = [x for x in ground if "water" in str(x.get("material") or "")]
    if not water or x_none(ground) or not any(r in ("near", "middle") for r, _ in wet):
        return ground
    wz = min(float(x.get("z_m", -0.1)) for x in water)
    way = water_way(wet)
    if not way:
        return ground                       # (water all round, or as much each way: no one side to cut back)
    off = LAND_EXTENT_M / 2 - half
    out = []
    for x in ground:
        if built_floor(x, mats):
            # (a deck written as a ground is the stage's floor, not land: as wide as the stage. Cut back from the
            # water as land is, a ship's deck ran 6 km off to the horizon behind it, 12-14)
            out.append(dict(x, extent_m=round(2 * half, 2), center=[0.0, 0.0]))
            continue
        if x in water or float(x.get("z_m", -0.1)) <= wz or x.get("center") or x.get("extent_m"):
            out.append(x)
            continue
        out.append(dict(x, extent_m=LAND_EXTENT_M, center=[round(-way[0] * off, 2), round(-way[1] * off, 2)]))
    return out


SHIP_KINDS = ("ship", "boat")
SHIP_CLEAR_M = 0.6          # a vessel moved afloat lies this far off the stage's edge (the quay's face)
SHIP_DRAUGHT = 2 / 3        # the water stands this share up a hull, keel to deck (sets/world_parts.py ship)


def afloat(parts: list, ground: list, wet: set, half: float) -> list:
    """The plan's vessels on the water. Written onto the stage, a harbour's moored ship stood on the quay's cobbles,
    a dark box on dry land, once the land was cut back to show the water (12-14). A ship or boat whose middle is not
    out over the water is laid alongside the stage's edge on the water's side, its length along that edge, its deck
    at its waterline's height above the water; one already out on the water keeps its place, at its waterline."""
    water = [x for x in ground if "water" in str(x.get("material") or "")]
    way = water_way(wet)
    if not water or not way:
        return parts
    wz = min(float(x.get("z_m", -0.1)) for x in water)
    out = []
    for p in parts:
        at = p.get("at")
        if p.get("kind") not in SHIP_KINDS or not (isinstance(at, list) and len(at) >= 2):
            out.append(p)
            continue
        L = float(p.get("length_m") or 8.0)
        B = float(p.get("beam_m") or max(2.0, L / 4.2))
        depth = float(p.get("depth_m") or max(1.2, L * 0.13))
        if under_the_stage(p, L, B):
            # (the ship the people stand on: its deck is the stage. Taken for one moored on the quay, a deck's own
            # 30 m trawler was moved 11 m off to the side and down to the water, and stood as a great hull beside
            # an empty stage, 12-14)
            out.append(p)
            continue
        z = round(wz + depth * (1 - SHIP_DRAUGHT), 2)
        if at[0] * way[0] + at[1] * way[1] > half:
            # (out beyond the stage on the water's side already: where it is, at its waterline; written at the
            # stage's height, a ship out on the harbour hung 4 m over the water, 12-14)
            out.append(dict(p, at=[at[0], at[1], z]))
            continue
        off = half + B / 2 + SHIP_CLEAR_M
        along = max(-half, min(half, float(at[1] if way[0] else at[0])))
        x, y = (way[0] * off, along) if way[0] else (along, way[1] * off)
        out.append(dict(p, at=[round(x, 2), round(y, 2), z], yaw_deg=90.0 if way[0] else 0.0))
    return out


SAIL_RX = r"\bsails?\b|\bcanvas\b"


def sails_as_drawn(parts: list, read: dict) -> list:
    """A vessel's sails as its drawing shows them: none where the drawing was read through and shows no sail (a deck
    drawn with bare masts and rigging was built with great white sails, 12-14). A drawing not read leaves them."""
    shows = (read or {}).get("shows")
    if not shows:
        return parts
    if any(re.search(SAIL_RX, str(ln).split(";")[0].lower()) for ln in shows):
        return parts
    out = []
    for p in parts:
        if p.get("kind") in SHIP_KINDS:
            p = dict(p, sails=None)
        elif p.get("kind") == "mast" and isinstance(p.get("yards"), list):
            p = dict(p, yards=[dict(y, sail=None) if isinstance(y, dict) else y for y in p["yards"]])
        out.append(p)
    return out


FAR_KINDS = ("town", "building")
FAR_PAST_M = 40.0          # what the drawing shows far off stands at least this far into the far ring


def _head(name: str) -> str:
    w = re.findall(r"[a-z]+", str(name or "").lower())
    return re.sub(r"s$", "", w[-1]) if w else ""


def far_as_drawn(parts: list, read: dict, half: float) -> list:
    """What the plan builds that the drawing shows only far off (a town, a building: its name's own noun in a line
    of the sheet that says "far", and in none nearer) stands in the far ring, out along its own bearing. A harbour's
    "distant town" and its church spire, drawn on a headland across the water, were built 70 m from the quay and
    filled the view behind every one of its people (12-15)."""
    lines = [[x.strip().lower() for x in str(ln).split(";")] for ln in (read or {}).get("shows") or []]
    lines = [ln for ln in lines if len(ln) >= 3]
    if not lines:
        return parts
    far = {re.sub(r"s$", "", w) for ln in lines if ln[2] == "far" for w in re.findall(r"[a-z]+", ln[0])}
    near = {re.sub(r"s$", "", w) for ln in lines if ln[2] != "far" for w in re.findall(r"[a-z]+", ln[0])}
    least = half + RINGS["far"][0] + FAR_PAST_M
    out = []
    for p in parts:
        h, at = _head(p.get("name")), p.get("at")
        # (a part set where the drawing was measured to have it stands there: world_drawn.fit, 12-27)
        if p.get("kind") in FAR_KINDS and h in far and h not in near and isinstance(at, list) and len(at) >= 2 \
                and not p.get("_measured"):
            r = math.hypot(float(at[0]), float(at[1]))
            if 0 < r < least:
                p = dict(p, at=[round(float(at[0]) * least / r, 2), round(float(at[1]) * least / r, 2)] + list(at[2:]))
        out.append(p)
    return out


def town_roofs(parts: list) -> list:
    """A town the plan gives no roofs of its own is roofed as the place's own buildings are (most of them): beside a
    harbour's slate-roofed warehouses its far cottages stood under bright orange tiles (12-15)."""
    mats = [p["roof_material"] for p in parts if p.get("kind") == "building" and p.get("roof_material")]
    if not mats:
        return parts
    most = max(sorted(set(mats)), key=mats.count)
    return [dict(p, roof_material=most) if p.get("kind") == "town" and not p.get("roof_material") else p for p in parts]


def under_the_stage(p: dict, length: float, beam: float) -> bool:
    """A vessel whose deck holds the stage's middle (the origin within its length and beam, turned by its yaw):
    the people stand on it."""
    at = p["at"]
    yaw = math.radians(float(p.get("yaw_deg") or 0.0))
    dx, dy = -float(at[0]), -float(at[1])
    along = dx * math.cos(yaw) + dy * math.sin(yaw)
    across = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return abs(along) <= length / 2 and abs(across) <= beam / 2


def water_way(wet: set):
    """The one of the four ways the near and middle water lies, from the stage (the mean of its cells' bearings,
    front and back): (x, y) unit, or None when there is none or as much each way."""
    ux = uy = 0.0
    for row, col in wet:
        if row == "far":
            continue
        for back in (False, True):
            a = math.radians(sum(_sector(col, back)) / 2)
            ux, uy = ux + math.cos(a), uy + math.sin(a)
    if abs(ux) < 1e-6 and abs(uy) < 1e-6:
        return None
    return (1.0 if ux > 0 else -1.0, 0.0) if abs(ux) >= abs(uy) else (0.0, 1.0 if uy > 0 else -1.0)


def x_none(ground: list) -> bool:
    """No land ground at all (open water round a ship): nothing to cut back."""
    return not any("water" not in str(x.get("material") or "") for x in ground)


MADE_COVERS = ("paving",)  # a floor people laid: the place's own ground, never the land far off


def far_seen(land: dict) -> dict:
    """The land's reading with each far part that reads as a made floor taken from the nearest far part that reads as
    land (marked "_from"). A far part of a drawing that stands behind a building shows that building's foot, and was
    read "paving, level": a temple court's far right was built as level ground to the horizon, where its drawing has
    hills all along, and every camera turned that way saw a bare flat skyline that its key painted as the sea, 12-28.
    Where no far part reads as land the reading is left as it is."""
    seen = [c for c in COLS if ("far", c) in land and land[("far", c)].get("cover") not in MADE_COVERS]
    out = dict(land)
    for c in COLS:
        cell = land.get(("far", c))
        if cell and seen and cell.get("cover") in MADE_COVERS:
            near = min(seen, key=lambda s_: abs(COLS.index(s_) - COLS.index(c)))
            out[("far", c)] = dict(land[("far", near)], col=c, _from=near)
    return out


def lay(plan: dict, read: dict, cols: dict = None, said: str = "") -> dict:
    """The plan with the land of its sheet laid round its stage. `said`: the place's own words for it; a near or
    middle part the sheet shows as bare earth is covered with what they name (the fields' "dry barley and wheat
    stalks covering the ground" were drawn as a bare yard, and built bare, 12-02)."""
    land = {(c.get("row"), c.get("col")): c for c in (read or {}).get("land") or [] if isinstance(c, dict)}
    told = said_cover(said)
    if told:
        land = {k: (dict(c, cover=told, thick="thick", _said=True)
                    if k[0] != "far" and c.get("cover") in (None, "bare earth") else c) for k, c in land.items()}
    if len(land) < 6:
        return plan
    if cols is None:
        try:
            cols = colours(read["sheet"], float(read.get("horizon") or 0.35), thing_boxes(read["sheet"]))
        except Exception:                 # noqa: BLE001  (no picture to take colours from: the materials' own)
            cols = {}
    land = far_seen(land)
    cols = dict(cols)
    for k, c in land.items():             # (... and its colour with it: the drawing's there is the building's)
        if c.get("_from") and (k[0], c["_from"]) in cols:
            cols[k] = cols[(k[0], c["_from"])]
    st = plan["stage_m"]
    half = max(st[0], st[1]) / 2
    wet = {k for k, c in land.items() if c.get("cover") == "water"}
    paved = bool(re.search(PAVED_RX, str((read or {}).get("ground") or "").lower()))
    mats, parts = dict(plan.get("materials") or {}), []
    name = plan.get("name") or "land"

    def mat(row, col, like):
        m = f"land_{row}_{col}_{like}"
        mats[m] = {"like": like, **({"color": _lit(cols[(row, col)])} if (row, col) in cols else {})}
        if "color" in mats[m]:
            mats[m]["color2"] = mats[m]["color"]
        return m
    for back in (False, True):
        for row in ROWS:
            r0, r1 = (half + RINGS[row][0], half + RINGS[row][1])
            for col in COLS:
                c = land.get((row, col))
                if not c:
                    continue
                a0, a1 = _sector(col, back)
                form, like = COVERS.get(c.get("cover"), (None, "earth"))
                if paved and row != "far" and form == "stones":
                    form = None
                tag = f"{row}_{col}{'_back' if back else ''}"
                # (water does not rise, and nothing stands scattered on it: the "trees" seen past a harbour's water
                # were built as bushes standing on it, 12-13)
                high = 0 if (row, col) in wet else LIES.get(c.get("lies"), LIES["level"])[ROWS.index(row)]
                if high > 0:
                    r = _rnd(name, "rise", tag)
                    for i in range(RISES_PER_PART):
                        a = math.radians(a0 + (a1 - a0) * (0.2 + 0.6 * r()))
                        lo = max(r0, half + STAGE_CLEAR_M)
                        d = lo + (r1 - lo) * (0.35 + 0.5 * r())
                        # (a rise never reaches onto the stage: neither way wider than its middle's way to it)
                        most = 2 * (d - math.hypot(st[0], st[1]) / 2 - STAGE_CLEAR_M) * 0.95
                        # (no wider than RISE_WIDE_MOST_M: the far ring's rises were 300-500 m wide and a fifth of
                        # that high at most, sunk to flat caps, and stood as grey slabs on the skyline, 12-13)
                        wide = min((r1 - r0) * (0.9 + 0.5 * r()), most, RISE_WIDE_MOST_M)
                        deep = min(wide * (0.7 + 0.5 * r()), most)
                        if wide < 3:
                            continue
                        parts.append({"kind": "rise", "name": f"rise_{tag}_{i}", "_land": True,
                                      "at": [round(d * math.cos(a), 2), round(d * math.sin(a), 2), 0],
                                      "size_m": [round(wide, 2), round(deep, 2),
                                                 round(min(high * (0.6 + 0.6 * r()), min(wide, deep) / 5), 2)],
                                      "material": mat(row, col, "dry_grass" if like in ("crop", "scrub") else like)})
                if form and row == "far" and c.get("thick") != "none":
                    # (far land: no ground cover to be seen, only what stands dark on it, as few large masses)
                    fm = "scrub"
                    if (row, col) in cols:           # (dark on the land as the drawing colours it there, also_colour)
                        fm = f"also_{row}_{col}_scrub"
                        own = also_colour("scrub", _lit(cols[(row, col)]))
                        mats[fm] = {"like": "scrub", "color": own, "color2": own}
                    parts.append({"kind": "cover", "name": f"cover_{tag}", "_land": True, "form": "bush",
                                  "ring_m": [RINGS[row][0], FAR_COVER_M], "bearing_deg": [a0, a1],
                                  "tile_m": FAR_TILE_M, "stage_m": [st[0], st[1]], "thick": "thin", "far": True,
                                  "material": fm})
                elif form and c.get("thick") != "none":
                    parts.append({"kind": "cover", "name": f"cover_{tag}", "_land": True, "form": form,
                                  "ring_m": list(RINGS[row]),
                                  "bearing_deg": [a0, a1], "tile_m": TILE_M[row], "stage_m": [st[0], st[1]],
                                  "thick": c.get("thick") or "thin", "far": row != "near",
                                  "material": mat(row, col, like)})
                also = None if (row, col) in wet else ALSO.get(c.get("also"))
                if also and (paved or c.get("cover") == "paving") and also[0] == "stones":
                    also = None
                if also and also[0] != form and row in TILE_M:
                    # (what stands scattered in what covers the ground: its own colour, not the ground's)
                    # (... taken toward the drawing's own colour there, a shade darker than the ground: in the kit's
                    # own green, a dry field's scattered scrub stood as bright green domes its drawing has nowhere,
                    # 12-13)
                    am = also[1]
                    if (row, col) in cols:
                        am = f"also_{row}_{col}_{also[1]}"
                        own = also_colour(also[1], _lit(cols[(row, col)]))
                        mats[am] = {"like": also[1], "color": own, "color2": own}
                    parts.append({"kind": "cover", "name": f"also_{tag}", "_land": True, "form": also[0],
                                  "ring_m": list(RINGS[row]), "bearing_deg": [a0, a1], "tile_m": TILE_M[row],
                                  "stage_m": [st[0], st[1]], "thick": "thin", "far": row != "near",
                                  "material": am})
    # (snow its words lay on the ground, where the ground itself is not snow: thin drifts over the stage and the land
    # near it. A harbour "dusted with snow", its cobbles read as stone, was built with no snow anywhere, 12-15)
    words = f"{said} {(read or {}).get('said') or ''} {(read or {}).get('ground') or ''}".lower()
    if re.search(SNOW_RX, words) and (land.get(("near", "centre")) or {}).get("cover") != "snow":
        parts.append({"kind": "cover", "name": "snow_lying", "_land": True, "form": "snow",
                      "ring_m": [0.0, RINGS["near"][1]], "bearing_deg": [-180.0, 180.0], "tile_m": TILE_M["near"],
                      "stage_m": [st[0], st[1]], "thick": "thick" if re.search(SNOW_DEEP_RX, words) else "thin",
                      "material": "snow"})
    if not parts:
        return plan
    keep = [p for p in plan.get("parts") or [] if not p.get("_land")
            and not (p.get("kind") == "hill" and any(q["kind"] == "rise" for q in parts))]
    keep = afloat(keep, plan.get("ground") or [], wet, half)
    keep = sails_as_drawn(keep, read)
    keep = town_roofs(far_as_drawn(keep, read, half))
    g = land.get(("near", "centre")) or {}
    ground = water_side([dict(x) for x in plan.get("ground") or []], wet, half, plan.get("materials") or {})
    if ground and ("near", "centre") in cols and COVERS.get(g.get("cover"), (0, "earth"))[1] != "water":
        like = ground[0].get("material", "earth")
        ground[0]["material"] = mat("near", "centre", mats.get(like, {}).get("like", like) if like.startswith("land_") else like)
    # what is built of stone, plaster or brick in a drawn place stands rough and unjointed, in the drawing's own
    # middle-distance colour (the list's jointed stone made huts of clean pale blocks, 11-30)
    built = cols.get(("middle", "centre")) or cols.get(("near", "centre"))
    for m in BUILT_ROUGH:
        if m not in mats:
            mats[m] = {"panel_m": [0, 0, 0], "grime": 0.35,
                       **({"color": _plain(_lit(built, 95.0)), "color2": _plain(_lit(built, 80.0))} if built else {})}
    # (rises first: what grows stands on them)
    return dict(plan, ground=ground, materials=mats,
                parts=keep + [p for p in parts if p["kind"] == "rise"] + [p for p in parts if p["kind"] == "cover"])
