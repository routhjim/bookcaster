"""A place in the open under the sky its drawing shows: the sky drawn alone from the drawing (the image model, the
drawing its reference: story_keys sheet_sky), laid as one picture (lay), and stood round the world as four far walls
that shine with it (walls), each wall's picture the mirror of its neighbour's so that the corners meet.

(12-16: a ship's deck drawn under a streaked evening sky was built under air of one flat colour, drawn_air; every
still of it had an even cream field over a dark rail, and the keys' painter finished that as a room's plastered wall
over a wood dado: a deck that read as indoors in most of its keys.)"""

from pathlib import Path

REV = 1                     # raised when the sky is drawn or laid another way (each sheet's is drawn again)
SIZE = [1536, 640]          # the picture asked for: wide, a quarter of the way round
ROW_LEAST = 0.7             # a row of it darker than this share of its upper half's light is not sky (land, sea) ...
KEPT_LEAST = 0.5            # ... and with less than this share of its height left over such rows it is not worn
FADE = 0.25                 # its top quarter fades into its own top colour: over the walls the air is that colour
FAR_M = 300.0               # the walls stand this far from the stage's middle at least ...
FAR_K = 1.2                 # ... and this many times as far as the world's farthest solid
HIGH_K = 0.7                # ... this high for their distance (35 degrees up from the middle)
AIR_START_K = 1.5           # the air of the sky's colour begins this many times as far (beyond the corners)
WHITE_NITS = 1.2            # what shows as white at EV100 0 (place_build.drawn_air's own measure)
NAME = "sky_tile.png"


def prompt() -> str:
    """The words a place's sky is drawn alone by, the place's drawing beside them as the reference."""
    return ("The sky of the reference picture, alone: that same sky, its same clouds, colours and light, seen wide "
            "and level from the horizon up, the horizon at the bottom edge, filling the whole frame edge to edge. "
            "Only sky and cloud, with nothing before it and nothing under it: no land, no hills, no sea, no water, "
            "no trees, no buildings, no ships, no masts, no ropes, no lamps, no birds, no people, no sun's disc, "
            "no frame, no text.")


def _lum(c) -> float:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def lay(src, out) -> dict | None:
    """A sky drawn alone (src) laid as the walls' picture (out): the rows at its foot that are not sky cut off (land
    or sea drawn under it all the same), its top faded into its own top colour. -> {"top": that colour, sRGB 0..1,
    "cut": the share cut off}, or None when it is no sky (too little of it left)."""
    from PIL import Image
    im = Image.open(src).convert("RGB")
    w, h = im.size
    small = im.resize((32, 64), Image.BOX)
    rows = [sorted(_lum(small.getpixel((x, y))) for x in range(32))[16] for y in range(64)]
    ref = sorted(rows[:32])[16]
    keep = 64
    while keep > 0 and rows[keep - 1] < ROW_LEAST * ref:
        keep -= 1
    # (a dark row with sky under it again is a cloud; only what is dark to the very foot is cut)
    if keep < 64 * KEPT_LEAST:
        return None
    im = im.crop((0, 0, w, max(1, round(h * keep / 64))))
    w, h = im.size
    band = im.crop((0, 0, w, max(1, h // 20))).resize((32, 4), Image.BOX)
    px = list(band.getdata())
    top = tuple(sorted(c[i] for c in px)[len(px) // 2] for i in range(3))
    n = max(1, round(h * FADE))
    mask = Image.new("L", (1, h), 0)
    for y in range(n):
        mask.putpixel((0, y), round(255 * (1 - y / n)))
    im = Image.composite(Image.new("RGB", (w, h), top), im, mask.resize((w, h)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return {"top": [round(v / 255, 3) for v in top], "cut": round(1 - keep / 64, 3)}


def of_sheet(png) -> Path | None:
    """The laid sky of a place's drawing, where it has one."""
    if not png:
        return None
    f = Path(png).with_name("world_sheet_swatches") / NAME
    return f if f.exists() else None


def top_colour(tile) -> list:
    """The colour the laid sky ends in at its top (sRGB 0..1): the air over the walls is that."""
    from PIL import Image
    im = Image.open(tile).convert("RGB")
    return [round(v / 255, 3) for v in im.getpixel((im.size[0] // 2, 0))]


def far_of(structure: list) -> float:
    """How far from the middle the walls stand: beyond every solid of the world that has an end (a ground or a sea
    out to the horizon has none: what is wider than FAR_M * 4 is passed over)."""
    far = 0.0
    for e in structure or []:
        # (a rise of the land is a ball about its "center": read only by "base", the far shore stood outside the
        # walls and the sky hid it, 12-16)
        b = e.get("base") or e.get("position") or e.get("center")
        s = e.get("size_m") or ([float(e["diameter_m"])] * 2 if e.get("diameter_m") else None)
        if not b or not s or max(s[:2]) > FAR_M * 4:
            continue
        r = max(s[:2]) / 2
        far = max(far, abs(float(b[0])) + r, abs(float(b[1])) + r)
    return round(max(FAR_M, FAR_K * far), 1)


def walls(tile, ev: float, far_m: float, foot_m: float = 0.0) -> tuple:
    """The four walls of the sky, far_m from the middle, from foot_m (the lowest ground or water) up: boxes that
    shine with the laid sky, unlit, casting nothing and stopping nobody. Round the world the picture runs one way
    on the north and south walls and the other on the east and west: each corner is one edge of it meeting itself.
    -> (structure, materials)"""
    r, hi = float(far_m), round(float(far_m) * HIGH_K, 1)
    nits = round(WHITE_NITS * 2.0 ** float(ev), 2)
    span, tall = 2 * r, hi - float(foot_m)
    # (side: where its middle is, its size, the set's direction its picture runs along)
    sides = {"north": ([0.0, r], [span + 2.0, 1.0], [1.0, 0.0, 0.0]),
             "east": ([r, 0.0], [1.0, span + 2.0], [0.0, 1.0, 0.0]),
             "south": ([0.0, -r], [span + 2.0, 1.0], [-1.0, 0.0, 0.0]),
             "west": ([-r, 0.0], [1.0, span + 2.0], [0.0, -1.0, 0.0])}
    st, mats = [], {}
    for side, (c, sz, ax) in sides.items():
        m = f"sky_{side}"
        mats[m] = {"preset": "pane", "texture": str(tile), "nits": nits, "u_axis": ax, "u0": -r, "width_m": span,
                   "top_m": hi, "height_m": round(tall, 1)}
        st.append({"kind": "box", "name": f"sky_wall_{side}", "base": [c[0], c[1], round(float(foot_m), 2)],
                   "size_m": [sz[0], sz[1], round(tall, 1)], "material": m, "shadow": False, "tile": False})
    return st, mats
