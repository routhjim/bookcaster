"""A place spec (place_spec/1, written by the chapter's directing model) to a buildable set spec (stdlib).

    python tools/assets/sets/place_build.py PLACE_SPEC.json SET_ID [--library DIR] [--write]

1. the spec's pieces to library assets (places/pieces.py: lookup; a piece with no match is reported and left out:
   generation is a later step);
2. the layout in plan (sets/place_layout.py: openings, kind rules, stated relations, clearances) and its checks;
3. the structure, materials, window and door detail, window dressing and lights from the period's kit
   (sets/period_kits.json: a period's interior defaults, no layout);
4. the set spec in SETS.md's shape, its named places (every plan phrase -> a set item), and a report.
With --write, <library>/set/<SET_ID>/spec.json and named_places.json are written (the level is built by
build_set.py through the line, as for any set).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "places"))
sys.path.insert(0, str(HERE.parent))
import place_layout as L  # noqa: E402
import pieces as P  # noqa: E402

NORMAL = {"north": (0.0, -1.0), "south": (0.0, 1.0), "east": (-1.0, 0.0), "west": (1.0, 0.0)}   # into the room


def records_for(spec: dict, library) -> tuple:
    recs = P.load_records(library)
    recs = P.period_records(spec, recs)
    res = P.resolve(spec.get("pieces") or [], recs, made_serves=True)
    by = {r["asset_id"]: r for r in recs}
    # a piece's room on the floor is its mesh's own measure, where the record has it (a made piece's "size_m" is the
    # box it was asked for: a bunk made 1.8 m long was laid out as 3 m and found no place in its room)
    size = lambda r: [round(float(v), 3) for v in (r.get("dims_m") or r.get("size_m"))]   # noqa: E731
    rec = {p["id"]: {"asset": p["asset_id"], "size_m": size(by[p["asset_id"]])}
           for p in res["pieces"] if p["status"] == "library"}
    # a piece still to be generated stands in the room as the library's nearest of its kind until then (reported:
    # a bedroom was built without its bed because the bed's look matched no record closely enough)
    # (not of a kind that holds any thing: another work piece is another thing. The hangar's lockers, hose and
    # ceiling lights, none yet made at their room's new scale, all stood as one 12 m row of lockers, the room 12 m
    # high about them and every still of it black, 12-08)
    for p in res["pieces"]:
        if p["status"] == "generate" and p.get("nearest") and p.get("kind") not in ANY_KINDS:
            rec[p["id"]] = {"asset": p["nearest"]["asset_id"], "size_m": size(by[p["nearest"]["asset_id"]])}
    return rec, res


def dress(ss: dict, layout: dict, spec: dict, kit: dict) -> dict:
    """The set spec's structure, materials, window dressing and lights from the period's kit."""
    W, D, H = layout["size_m"]
    out = {"size_m": [W, D, H], "materials": kit["materials"], "exposure_ev100": kit.get("exposure_ev100", 5.0),
           "post": kit.get("post") or {}}
    # a made floor in the open (open_floor): the floor ends at its edge, the walls are that edge, as high as the spec
    # says and bare, and nothing is overhead
    edge = float(spec.get("_edge_m") or OPEN_EDGE_M) if spec.get("_open_top") else None
    # (a made floor that keeps its picture's own structure, picture_stage: its edge is the picture's, standing round
    # the floor as the picture's land; no wall of the set's own is built there, and the floor reaches past its own
    # size only as far as a hung thing's post stands.
    # The set's size is still the floor's: people and cameras are kept on it as in any room)
    stage = bool(spec.get("_picture_stage"))
    st = [dict(kit["floor"])] if edge is None else \
        [dict(kit["floor"], extend_m=OPEN_POST_M + 0.02 if stage else float(kit["wall"].get("thickness_m", 0.3)))]
    for w in ss["structure"]:
        if w.get("kind") == "wall" and stage:
            continue
        if w.get("kind") == "wall":
            w2 = dict(kit["wall"], **{k: v for k, v in w.items() if k != "openings"})
            w2["material"] = kit["wall_material_ns"] if w["side"] in ("north", "south") else kit["wall_material_ew"]
            if edge is not None:
                w2 = dict({k: v for k, v in w2.items() if k not in SHELL_DRESSING}, height_m=edge)
            ops = []
            for o in w.get("openings") or []:
                extra = kit["window"] if o["kind"] == "window_band" else kit["door"] if o["kind"] == "door" else {}
                ops.append(dict(extra, **{k: v for k, v in o.items() if k != "name"}))
            w2["openings"] = ops
            st.append(w2)
        elif w.get("kind") == "box" and w.get("name") == "chimney_breast":
            st.append(dict(w, material=kit.get("chimney_breast_material", kit["wall_material_ns"])))
        else:
            st.append(w)
    if edge is not None:
        pass                                  # (open to the sky: no ceiling, no roof)
    elif spec.get("_roof") == "rafters" and "panel_raised" in kit["materials"]:
        # an open roof of timber (the concept shows beams overhead): rafters across the room's short side under a
        # ceiling of dark planks, instead of the period's plaster
        # a pitched timber roof on the walls' tops: a tie beam across the short side at each truss, two rafters up
        # to the ridge, a post under it; dark boards over them, above the ridge. No columns, no lattice (the first
        # try was a factory's trusses 0.4 m under a flat ceiling: a low red frame over everyone's head)
        span = min(W, D)
        rise = round(max(0.9, 0.32 * span), 2)
        st.append({"kind": "trusses", "span_axis": "x" if W <= D else "y", "spacing_m": 1.4, "bottom_m": round(H - 0.1, 2),
                   "top_m": round(H - 0.02, 2), "rise_m": rise, "chord_m": [0.18, 0.14], "web_m": 0.1,
                   "panel_m": round(span / 2, 2), "columns": False, "material": "panel_wood"})
        st.append(dict(kit["ceiling"], height_m=round(H + rise + 0.2, 2), material="panel_wood"))
    else:
        st.append(dict(kit["ceiling"], height_m=H))
    out["structure"] = st
    fixtures, props = list(ss["fixtures"]), list(ss["props"])
    dark = spec.get("_time") in DARK_TIMES
    sky = dict(kit["lights"]["sky"])
    if dark:                                       # (the night sky gives a room next to nothing)
        sky["intensity"] = round(float(sky.get("intensity", 1.0)) * NIGHT_SKY, 3)
    lights = [sky]
    wins = [o for o in layout["openings"] if o["kind"] == "window"]
    dress_by = {d["name"]: d["asset"] for d in kit.get("window_dressing") or []}
    for i, o in enumerate(wins):
        n = NORMAL[o["wall"]]
        p = o["point"]
        sfx = "" if i == 0 else f"_{i + 1}"
        # (a window the place's own picture shows is as the picture has it: the period kit's dressing is for the
        # windows a room is given unseen. A shed's one small window was hung with crimson damask drapes, 11-19)
        if "drapes" in dress_by and not str(o.get("id") or "").startswith(SEEN_OPENING):
            fixtures.append({"asset": dress_by["drapes"], "name": "drapes" + sfx,
                             "position": [round(p[0] + n[0] * 0.125, 3), round(p[1] + n[1] * 0.125, 3), 0.0],
                             "facing": list(n), "hang": True, "look": kit.get("drapes_look")})
        if "street_backdrop" in dress_by and not dark:     # (at night nothing is seen outside a window)
            fixtures.append({"asset": dress_by["street_backdrop"], "name": "street_backdrop" + sfx,
                             "position": [round(p[0] - n[0] * 9.5, 3), round(p[1] - n[1] * 9.5, 3), -6.0],
                             "facing": list(n), "outside": True})
        if not kit["lights"].get("window_rect"):
            continue                              # (a period whose windows give no daylight: a ship's viewport)
        wl = dict(kit["lights"]["window_rect"], position=[round(p[0] + n[0] * 0.1, 3), round(p[1] + n[1] * 0.1, 3), 1.75],
                  toward=[round(p[0] + n[0] * 3.5, 3), round(p[1] + n[1] * 3.5, 3), 1.45])
        if dark:
            # no daylight comes in: what the window gives at night is a little cold light, the room's own lamps
            # and fires the rest (lit(): every room is lit inside)
            wl = {**wl, **{k: round(wl[k] * NIGHT_WINDOW, 1) for k in ("lumens", "lux", "intensity") if isinstance(wl.get(k), (int, float))},
                  "kelvin": NIGHT_KELVIN}
            wl.pop("color", None)
        lights.append(wl)
    if kit["lights"].get("ceiling") and edge is None:
        # a room lit from its ceiling (the period's own fitting): a grid over the floor, wider apart and stronger
        # the higher the ceiling (one fitting's light at the floor falls with the square of the height)
        cl = kit["lights"]["ceiling"]
        h0 = float(kit["ceiling"].get("height_m") or 2.4)
        gap = max(3.0, 1.2 * H)
        nx, ny = max(1, round(W / gap)), max(1, round(D / gap))
        for i in range(nx):
            for j in range(ny):
                lights.append(dict(cl, lumens=round(cl["lumens"] * (H / h0) ** 2),
                                   radius_m=round(max(cl.get("radius_m", 12), 2.5 * H), 1),
                                   position=[round((i + 0.5) * W / nx - W / 2, 2), round((j + 0.5) * D / ny - D / 2, 2),
                                             round(H - 0.12, 3)]))
    rise_ = next((w.get("rise_m") for w in st if w.get("kind") == "trusses"), None)
    if wins and kit["lights"].get("sun") and rise_ and not dark:
        # under a timber roof the wall the sun stands behind is carried up to the roof's boards: over that wall's
        # top the sun fell into the room in sheets (a hall and a shed, 11-19). The other walls' tops stay open to
        # the sky's light: closed all round, a room with one small window was black
        side, th, up = wins[0]["wall"], 0.25, round(rise_ + 0.2, 2)
        base, size = {"north": ([0, D / 2 + th / 2, H], [W + 2 * th, th, up]),
                      "south": ([0, -D / 2 - th / 2, H], [W + 2 * th, th, up]),
                      "east": ([W / 2 + th / 2, 0, H], [th, D + 2 * th, up]),
                      "west": ([-W / 2 - th / 2, 0, H], [th, D + 2 * th, up])}[side]
        st.append({"kind": "box", "name": f"wall_top_{side}", "base": [round(v, 3) for v in base],
                   "size_m": [round(v, 3) for v in size],
                   "material": kit["wall_material_ns" if side in ("north", "south") else "wall_material_ew"]})
    if wins and kit["lights"].get("sun") and not dark:       # daylight from the first window's side
        n = NORMAL[wins[0]["wall"]]
        lights.insert(0, dict(kit["lights"]["sun"], toward_sun=[round(-n[0] * 0.8 + n[1] * 0.3, 3),
                                                               round(-n[1] * 0.8 - n[0] * 0.3, 3), 0.35]))
    for f in fixtures:
        if (f.get("name") or "").startswith("fireplace"):
            fx, fy = f["facing"]
            dx, dy, dz = kit["lights"]["fire_offset_m"]
            lights.append(dict(kit["lights"]["fire"], position=[round(f["position"][0] - fx * dy, 3),
                                                              round(f["position"][1] - fy * dy, 3), dz]))
    # a piece that burns or glows (the director's "gives_light": a hearth standing in the room, a brazier) lights the
    # room round it from its top, as a fireplace does from its grate: a forge's hearth stood dark, 11-16
    lit = {p.get("id") for p in spec.get("pieces") or [] if p.get("gives_light") is True}
    # (a lamp, a lantern, a candle burns as a lamp, not as a hearth: the quarters' small wall lamp gave a fire's
    # 1700 lm at 1900 K, and the grey walls round it were orange, 12-04)
    flame = {p.get("id") for p in spec.get("pieces") or [] if p.get("kind") in LAMP_KINDS}
    for lp in layout.get("pieces") or []:
        if lp.get("id") in lit and lp.get("position"):
            fire = kit["lights"]["lamp"] if lp.get("id") in flame and kit["lights"].get("lamp") else kit["lights"]["fire"]
            top = float((lp.get("size_m") or [0, 0, 0.9])[2])
            if lp.get("hang"):
                # (one that hangs burns where it hangs, hang(): at its own middle, HUNG_LIGHT_OUT_M before its face.
                # Lit from "its top" as if it stood on the floor, a lantern hung at 2 m gave its light at knee height)
                fx, fy = lp.get("facing") or [0.0, 0.0]
                out_ = float((lp.get("size_m") or [0, 0.3, 0])[1]) / 2 + HUNG_LIGHT_OUT_M
                lights.append(dict(fire, position=[
                    round(lp["position"][0] + fx * out_, 3), round(lp["position"][1] + fy * out_, 3),
                    round(float(lp.get("z_m") or 0.0) + top / 2, 3)]))
                continue
            lights.append(dict(fire, position=[round(lp["position"][0], 3), round(lp["position"][1], 3),
                                               round(top + 0.15, 3)]))
    # a piece people sit inside (a cabin) is lit inside: the room's light does not reach under its roof (the pilot
    # in his cockpit was staged in the dark)
    for it in fixtures + props:
        if (it.get("name") or "").startswith("vehicle_cabin"):
            lights.append(dict(kit["lights"]["lamp"], lumens=kit["lights"]["lamp"]["lumens"] * 3, shadows=False,
                               position=[it["position"][0], it["position"][1], 1.6]))
    for pr in props:
        if "lamp" in (pr.get("asset") or "") or (pr.get("name") or "").startswith("lamp"):
            lights.append(dict(kit["lights"]["lamp"], position=[pr["position"][0], pr["position"][1],
                                                               round((pr.get("on_z_m") or 0.0) + 0.42, 3)]))
    props = [pr for pr in props if pr.get("asset")]   # a piece with no library asset waits for generation (report)
    fixtures = [f for f in fixtures if f.get("asset")]
    out.update(fixtures=fixtures, props=props, lights=lights)
    cams = []
    for i, (sx, sy) in enumerate(((1, -1), (-1, -1), (1, 1), (-1, 1))):
        cams.append({"name": f"wide_{i}", "position": [round(sx * (W / 2 - 0.5), 2), round(sy * (D / 2 - 0.5), 2), 1.6],
                     "target": [round(-sx * 0.6, 2), round(-sy * 0.6, 2), 1.1], "focal_mm": 20})
        if stage and sy > 0:
            # (a picture stage is seen from its picture's side only, PICTURE_DIR: the two wide pictures that would
            # look back out of it are taken from the eye's edge of the floor, straight along the picture's view)
            x = round(sx * (W / 2 - 0.5) / 3, 2)
            cams[-1].update(position=[x, round(-(D / 2 - 0.5), 2), 1.6], target=[x, round(D / 2, 2), 1.1])
    eye = spec.get("_sheet_eye")
    if isinstance(eye, list) and len(eye) >= 3:
        # where the place's drawing was seen from, as wide as it sees: the set beside its drawing, like for like
        # (12-04: compared only from the corners, the study's layout went unseen as unlike its drawing)
        hf = float(spec.get("_sheet_hfov") or 60.0)
        # (looking as the drawing's own camera looks, tilted as it is: taken level, the quarters' ceiling filled a
        # fifth of the picture where its drawing has a tenth, 12-05)
        ax = ((spec.get("_sheet_cam") or {}).get("camera") or {}).get("axes")
        fwd = [float(ax[0][2]), float(ax[1][2]), float(ax[2][2])] if ax and len(ax) == 3 else [0.0, 1.0, 0.0]
        # (an eye that stands back from the room, its drawing a cut-away view: the camera at the room's front wall,
        # looking as the eye looks, 12-13 concept_depth.seen_front)
        # (... and so in a solid world indoors, a picture stage or not: its own walls stand round it, and the eye
        # left 0.6 m behind the cabin's back wall saw nothing but its planks, 12-14)
        walled = bool((spec.get("_solid_world") or {}).get("inside"))
        ey_ = max(float(eye[1]), -D / 2 + 0.3) if not stage or walled else float(eye[1])
        cams.append({"name": "wide_eye", "position": [round(float(eye[0]), 3), round(ey_, 3),
                                                      round(float(eye[2]), 3)],
                     "target": [round(float(eye[0]) + 5.0 * fwd[0], 3), round(ey_ + 5.0 * fwd[1], 3),
                                round(float(eye[2]) + 5.0 * fwd[2], 3)],
                     "focal_mm": round(18.0 / math.tan(math.radians(max(20.0, min(100.0, hf)) / 2)), 1),
                     # (shot without the figure for scale: the drawing has none, and this view is set beside it and
                     # painted like a key; the figure stood in the right foreground of both, 12-04)
                     "bare": True})
    out["cameras"] = cams
    # (the 1.8 m figure for scale, off the drawing's own line of sight: in the middle, it stood before the study's
    # fireplace in its drawing-eye picture, 12-04)
    fig = [round(0.3 * W, 2), round(-0.15 * D, 2)] if isinstance(eye, list) and len(eye) >= 3 else [0.0, 0.0]
    out["validation"] = {"figures": [{"position": fig, "facing": [0, -1]}]}
    return out


def room_words(out: dict, lay: dict, kit: dict, recs: dict) -> tuple:
    """What the built room holds, and its surfaces, in words for a picture of it (the redraw's room sentence): each
    placed thing by its own library record's opening words, each opening and the surfaces by the period kit's."""
    kw = kit.get("words") or {}
    kind = (out.get("tags") or ["room"])[0] or "room"
    held = []
    for it in (out.get("fixtures") or []) + (out.get("props") or []):
        if it.get("outside") or it.get("hang") or any((it.get("name") or "").startswith(k) for k in kw):
            continue                              # (a window's dressing and an opening are in the kit's own words)
        rc = recs.get(it["asset"]) or {}
        d = re.split(r"[,:;.]", rc.get("description") or "", maxsplit=1)[0].strip()
        if rc.get("piece_kind") and rc.get("look"):          # a piece made on request: its kind and its own look
            d = f"{rc['piece_kind'].replace('_', ' ')} ({rc['look']})"
        if it.get("called"):                      # what the story calls it, not its kind's name ("a landmark (...)")
            rest = str(rc.get("look") or "").strip()
            rest = rest[len(it["called"]):].lstrip(" ,;") if rest.lower().startswith(it["called"].lower()) else rest
            d = it["called"] + (f" ({rest})" if rest else "")
        d = d or (it.get("name") or "").replace("_", " ")
        if out.get("style") and d.lower().startswith(out["style"].lower() + " "):
            d = d[len(out["style"]) + 1:]         # (the period is said once, for the room)
        d = d[0].lower() + d[1:] if d[:2] != "A " else "a" + d[1:]
        held.append(d if re.match(r"(a|an|the) ", d) else ("an " if d[:1] in "aeiou" else "a ") + d)
    for o in lay.get("openings") or []:
        w = kw.get(o.get("kind"))
        if str(o.get("id") or "").startswith(SEEN_OPENING):
            w = ("an " if str(o.get("kind"))[:1] in "aeiou" else "a ") + str(o.get("kind"))
        if w and w not in held:
            held.append(w)
    held = list(dict.fromkeys(held))
    return (f"A {(out.get('style') or '').replace('_', ' ')} {kind.replace('_', ' ')}: ".replace("  ", " ").replace("A v", "A V")
            + "; ".join(held) + ".", kw.get("surfaces") or "")




WALL_MIN_M = 2.7                 # a measured room's walls are at least this high
OPEN_EDGE_M = 1.1                # the wall round a made floor in the open (open_floor): its edge, about waist high
OPEN_FLOOR_OVER_M = 0.3          # ... and the floor stands this far over the ground of the world round it
OPEN_TOP_STAGE_M = 6.0           # ... and its stage is at least this high (the open stage's own: no ceiling stops a
#                                  camera or a tall thing; the walls are OPEN_EDGE_M whatever this is)
OPEN_HEAD_M = 0.3                # ... and this much higher than the tallest thing standing on it
# a thing the picture shows on a wall, built and hung there: OFF. The first one made (a wall of hanging tools, as wide
# as the picture) was set in the middle of the floor as a solid four metres across: nobody could be stood in the
# room and no camera placed, and six of its eight stills were black (11-19). On again when a hung thing is put
# flat on its own wall and takes no floor.
ROOM_HUNG = False
ROOM_SEEN_MOST = 14              # the things of a room's picture built besides the plan's own, at most
ANY_KINDS = ("work_piece", "landmark")   # the kinds that hold any thing (its look says what it is)
SURFACE_STANDS_M = 1.2           # a thing of a table-top kind the picture stands on the floor this tall is a floor thing
OPEN_POST_M = 0.14               # ... and what hangs higher than its edge hangs on a plain post this thick (hang())
STAGE_NO_EDGE_M = 0.01           # a picture stage's own edge wall: none (what hangs there hangs on a post, hang())
STAGE_FRONT_DEG = 180.0          # a picture stage's world (picture_stage): nothing of its panorama stands near, on any
#                                  side: all of it lies beyond the picture's own land (img3d/pano_shell.py surround)
HUNG_LIGHT_OUT_M = 0.1           # a hung piece that gives light gives it this far before its own face
DARK_TIMES = ("night",)          # the times of day with no sun: no daylight in a room, the moon over open land
NIGHT_WINDOW = 0.04              # a window's light at night, of its daylight
NIGHT_KELVIN = 9000              # ... and its colour; the moon's over open land
NIGHT_SKY = 0.08                 # the sky's own light at night, of the day's
NIGHT_SUN = 0.06                 # the moon's light over open land, of the sun's the place's picture shows
DUSK_SUN = 0.35                  # ... and the low sun's at dusk
# ... and never so little that the set cannot be seen. A mid grey is fully lit at pi x 0.125 x 2^EV100 / 0.18 lux
# (full_lux; 70 lux at the kit's EV100 5.0). The moon over a dark sky gave 0.06 x 120 x 0.08 = 0.6 lux: under a
# hundredth of that, 5 of 255 on the screen, and with no light found in the sky at all, nothing (11-27). At a quarter
# (two stops under: a mid grey about 60 of 255) the night still reads as night and the floor and the people on it
# are seen; at dusk a half (one stop under, about 85 of 255)
OPEN_KEY_LEAST = {"night": 0.25, "dusk": 0.5}
# where the light of a place in the open comes from when its sky shows none (img3d/pano_shell.py sun_of finds no sky
# in a dark panorama): from over the left shoulder of the place's picture's eye (the eye stands on the set's -y side
# and looks along +y), 38 degrees up: what faces the picture's eye is lit, with shape. Every place in the open has
# this light at any hour, so every shot of it has its key (scenes/scene.py key_light turns it to the camera's side)
OPEN_SUN_TOWARD = (-0.5, -0.6, 0.62)
OPEN_SUN_LEVEL = 0.3             # ... and how bright that sky is taken to be (world_stage: as a sky that gives none)
SEEN_OPENINGS = ("window", "door")   # the kinds of opening a room takes from its picture
SEEN_OPENING = "oc"              # the id of an opening taken from the place's concept picture begins with this
OPENING_KINDS = ("door", "window", "fireplace")      # (a place's openings are its walls', never a piece to stand in it)


def with_concept(spec: dict, concept: dict) -> dict:
    """The place spec checked against its concept picture's facts (scenes/concept.py). A piece the plan never names
    (no phrase of the plan lands on it) and the picture does not show is dropped: it was a guess. A piece in the
    picture takes its look there. A place the picture shows as a cockpit (a space people only sit in) is one built
    thing: a single cabin piece drawn from the concept, on a stage with room for the cameras round it, every phrase
    of the plan landing on it."""
    sp = json.loads(json.dumps(spec))
    chk = concept.get("spec") or {}
    # a piece another stands on is built as a plain base under it (place_layout.take_bases): what the picture shows
    # where the reader "found" it is no part of it (asked for a bench, the reader found the picture's benches for the
    # platform a seat stands on; folded into it, they were never built, 11-20)
    bases = {r.get("b") for r in sp.get("relations") or [] if L.is_base_relation(sp, r)}
    kept = []
    for p in sp.get("pieces") or []:
        c = chk.get(p["id"]) or {}
        if not p.get("phrases") and not c.get("in_picture") and p["id"] not in bases:
            continue                         # (a base is not looked for in the picture: scenes/concept.py)
        if p.get("look"):
            p["look"] = no_likeness(p["look"])
        if p.get("kind") in ("work_piece", "landmark") and str(p.get("look") or "").strip():
            # what the story calls it (its look begins with its own name): its name in every picture's words. Named
            # "the landmark" with the judge's words for its shape, a cave mouth was drawn as a built stone doorway
            p["called"] = str(p["look"]).split(",")[0].strip().rstrip(".").lower()
        if c.get("words") and p.get("kind") == "landmark":
            p["look"] = c["words"]           # (a thing of the open: what it is, whole, as the picture shows it)
        elif c.get("look") and p["id"] not in bases:
            # (what the director's words say it is, and the picture's material and colour: given the picture's
            # words alone, a seat said to be ornate and upholstered was "wooden, brown", 11-20. A hearth made from
            # "stone, grey" was a block with a pyramid on it, 11-18)
            own = str(p.get("look") or "").strip().rstrip(".")
            p["look"] = f"{own}; {c['look']}" if own and c["look"].lower() not in own.lower() else (own or c["look"])
        if c.get("crop"):                    # its own part of the concept picture: the drawing it is shaped from
            p["source"] = c["crop"]
        kept.append(p)
    for p in kept:                           # a bed added for a place people lie in is the picture's bed again
        if not p.get("source"):
            twin = next((q for q in kept if q["kind"] == p["kind"] and q.get("source")), None)
            if twin and p["id"] not in chk:
                p.update(source=twin["source"], look=twin.get("look") or p.get("look"))
    # what the picture shows that the spec does not have is built too (one of each kind the spec lacks)
    have = {p["kind"] for p in kept}
    # (11-26: a place in the open whose ground is a made floor is a room in all of this: its picture's things each
    # built, its floor measured, each thing where the picture has it. open_floor() then takes its roof off)
    open_top = made_floor(concept)
    in_room_ = open_top or (concept.get("space") == "room" and sp.get("kind") != "outdoors")
    # (a room's things by the reader's own name for them, where it names a kind: see seen_kind)
    seen_all = [dict(o, kind=seen_kind(o)) if in_room_ else o for o in concept.get("seen") or []]
    for i, sn in enumerate(seen_all):
        hung_ = ((concept.get("depth") or {}).get("off_floor") or {}).get(f"seen:{i}")
        if hung_ is not None and not (ROOM_HUNG and in_room_ and hung_.get("hangs_m") and sn.get("kind") == "work_piece"):
            continue                         # (it hangs on a wall or from the roof: no piece to stand on the floor)
        # (in the open every large thing standing on the ground is built, unless a piece of the spec is that thing:
        # mostly the same part of the picture)
        # (the same thing, not a small thing standing before a large one: of like size too)
        twin = sn.get("kind") == "landmark" and sn.get("box") and not any(
            _same_part(sn["box"], (chk.get(q["id"]) or {}).get("box"), like=OPEN_LIKE) for q in kept) and not any(
            _same_part(sn["box"], o.get("box"), like=OPEN_LIKE) for o in seen_all[:i]
            if o.get("kind") == "landmark") and sum(1 for q in kept if q["id"].startswith("c")) < OPEN_SEEN_MOST
        # (a seen thing that is the same part of the picture as a piece of the spec is that piece, whatever kind
        # the judge gave it: a block the spec's stone was found in was built a second time on the same spot, 11-19;
        # not a base, which is built as a plain box under what stands on it)
        if sn.get("box") and any(_same_part(sn["box"], (chk.get(q["id"]) or {}).get("box"), like=0.5) for q in kept
                                 if (chk.get(q["id"]) or {}).get("in_picture") and q["id"] not in bases):
            continue
        # (a room takes every thing of its picture, as a place in the open does: each once, the first ROOM_SEEN_MOST;
        # two things in the same part of the picture are one seen twice only when of like kind: benches drawn at
        # their tables overlap them, and a seat tucked at a table is no second sight of it, 11-20)
        more_ = in_room_ and sn.get("box") and sum(1 for q in kept if q["id"].startswith("c")) < ROOM_SEEN_MOST and \
            not any(_same_part(sn["box"], o.get("box"), like=0.5) for o in seen_all[:i]
                    if o.get("kind") and like_kinds(o["kind"], sn.get("kind")))
        if sn.get("kind") and sn.get("crop") and (sn["kind"] not in have or twin or sn.get("group") or more_) and sn["kind"] not in OPENING_KINDS:
            have.add(sn["kind"])
            if hung_ is not None:            # on its wall, as high as the picture has it
                kept.append({"id": f"c{i + 1}", "kind": sn["kind"], "phrases": [], "against": "wall",
                             "look": sn.get("words") or "; ".join(x for x in (sn["name"], sn.get("look")) if x),
                             "source": sn["crop"], "hangs_m": hung_["hangs_m"], "longest_m": round(max(hung_["size_m"]), 2),
                             **({"called": seen_called(sn)} if seen_called(sn) else {})})
                continue
            kept.append({"id": f"c{i + 1}", "kind": sn["kind"], "phrases": [],
                         "look": sn.get("words") or "; ".join(x for x in (sn["name"], sn.get("look")) if x),
                         "against": "not stated", "source": sn["crop"], **({"natural": True} if sn.get("natural") else {}),
                         # (a kind that holds any thing is called what the picture's judge named it)
                         **({"called": seen_called(sn)} if sn["kind"] in ("work_piece", "landmark") and seen_called(sn) else {}),
                         # (how many the reader counted, and whether on both sides of the room: place_layout.prepare)
                         **({"_count": int(sn["count"])} if isinstance(sn.get("count"), int) and sn["count"] >= 1 else {}),
                         **({"_sides": sn["sides"]} if sn.get("sides") in ("both", "one") else {})})
    sp["pieces"] = kept
    ids = {p["id"] for p in kept}
    sp["relations"] = [r for r in sp.get("relations") or [] if r.get("a") in ids and r.get("b") in ids]
    dp = concept.get("depth") or {}
    if dp.get("room_m") and (concept.get("space") == "room" or open_top):
        # the room as the concept picture shows it (img3d/concept_depth.py): its size, and each piece the picture
        # shows where it stands there, against the wall it stands against (11-17: the forge was laid out as a hall
        # 2.8 m wide, the hearth in the middle of the floor, from the kind's table and free spots)
        sp["_room_m"] = list(dp["room_m"])
        # (the picture's top edge cuts the room off: what it measures overhead is the least the walls can be)
        sp["_room_m"][2] = max(float(sp["_room_m"][2]), WALL_MIN_M)
        seen_key = {f"c{i + 1}": f"seen:{i}" for i in range(len(concept.get("seen") or []))}
        for p in kept:
            t = (dp.get("things") or {}).get(f"spec:{p['id']}") or (dp.get("things") or {}).get(seen_key.get(p["id"], ""))
            if t:
                p.update(at_xy=t["xy"], facing_xy=t["facing"], against="wall" if t.get("against") else "free")
                if isinstance(t.get("raised_m"), (int, float)):
                    p["_raised_m"] = t["raised_m"]   # (how far off the floor its foot is: place_layout.prepare)
                if p.get("kind") == "work_piece" and not p.get("longest_m"):
                    p["longest_m"] = round(max(t["size_m"]), 2)      # (a thing of the picture: as big as it shows it)
                if size_agrees(p.get("longest_m"), t["size_m"]):
                    p["_seen_size_m"] = t["size_m"]
                else:
                    # the picture's thing is far from the size the story gives it: the story's thing is made from
                    # its own words at its own size, where the picture has it (a stone "the size of a sleeping dog",
                    # 0.8 m, was shaped from the picture's squared block 1.4 m long and a metre high, 11-19)
                    p.pop("source", None)
        if sp.get("kind") != "outdoors" or open_top:
            sp["pieces"], sp["_picture_left"], sp["_picture_merged"] = picture_pieces_settled(sp["pieces"], bases)
    if concept.get("space") == "room" and sp.get("kind") != "outdoors":
        # an opening the picture shows and the spec states none of is the room's (a hall drawn with tall windows down
        # both walls was built a sealed box with its kind's one door, 11-19): one of each kind, on the wall the
        # layout finds for it
        stated = {o.get("kind") for o in sp.get("openings") or []}
        for i, sn in enumerate(concept.get("seen") or []):
            # (a window or a door only: a fire the picture shows is the room's own thing, built from the picture.
            # Taken as the kind's fireplace, a forge got the period kit's white mantelpiece on a panelled breast, 11-19)
            if sn.get("kind") in SEEN_OPENINGS and sn.get("box") and sn["kind"] not in stated:
                stated.add(sn["kind"])
                sp.setdefault("openings", []).append({"id": f"{SEEN_OPENING}{i + 1}", "kind": sn["kind"], "wall": "not stated",
                                                      "words": "; ".join(x for x in (sn.get("name"), sn.get("look")) if x)})
    # (the roof's timbers, in the judge's words for the overhead or among the things it saw)
    if re.search(r"\b(beam|beams|rafter|rafters|timber|timbers|roof|thatch)\b", str((concept.get("surfaces") or {}).get("ceiling") or ""), re.I) \
            or any(re.search(r"\b(beams?|rafters?)\b", str(x.get("name") or ""), re.I) for x in concept.get("seen") or []):
        sp["_roof"] = "rafters"              # the picture's overhead: an open roof on timber, not a plastered ceiling
    if concept.get("space") == "cockpit":
        seen = [x["name"] + (f" ({x['look']})" if x.get("look") else "") for x in concept.get("seen") or []
                if x.get("name") and "view" not in x["name"]]
        # (what the place is, in the director's own words and its period: the kind's name alone drew any cabin)
        inside = re.sub(r"^\s*(inside|outside)\s*:\s*", "", str(spec.get("_director_room") or spec.get("room") or ""),
                        flags=re.I).strip().rstrip(".")
        inside = f"{str(spec.get('period_words') or spec.get('period') or '').replace('_', ' ')}: {inside}".strip(": ")
        sf = concept.get("surfaces") or {}                   # (its surfaces as the picture shows them)
        walls = "; ".join(f"the {k}: {str(sf[k]).strip().rstrip('.')}" for k in ("walls", "floor") if sf.get(k))
        sp.update(kind="cockpit", openings=[], relations=[], pieces=[{
            "id": "p1", "kind": "vehicle_cabin", "look": "; ".join(x for x in (inside, ", ".join(dict.fromkeys(seen)), walls, str(spec.get("_style") or "")) if x),
            "phrases": [ph for p in spec.get("pieces") or [] for ph in p.get("phrases") or []], "against": "free",
            "source": concept.get("concept"), "seats_abreast": int(concept.get("seats_abreast") or 1)}])
        sp["named_places"] = {ph: "p1" for ph in spec.get("named_places") or {}}
        # what lies outside the cabin: the director's own line for the place when it is an outside place
        m = re.match(r"\s*outside\s*:\s*(.+)", str(spec.get("_director_room") or ""), re.I | re.S)
        if m:
            sp["outside"] = m.group(1).strip().rstrip(".")
        elif str(spec.get("outside") or "").strip():         # (else what the place spec says is seen outside it)
            sp["outside"] = str(spec["outside"]).strip().rstrip(".")
    if open_top:
        sp = open_floor(sp, spec, concept)
    elif concept.get("space") == "outdoors" or spec.get("kind") == "outdoors":
        sp = outdoors(sp, spec, concept)
    sp["_concept"] = {k: concept.get(k) for k in ("concept", "space", "surfaces_words", "bare", "surfaces")}
    if dp.get("faces") and open_top:
        # (a made floor in the open: its floor as the picture shows it; its low edge walls and the sky take none)
        # (laid in the floor as it is built: the stage over it is higher than the picture measured, open_floor)
        sp["_concept"]["faces"] = [dict(f, room_m=sp.get("_room_m") or dp.get("room_m")) for f in dp["faces"]
                                   if f.get("face") == "floor"]
    if dp.get("faces") and concept.get("space") == "room" and sp.get("kind") != "outdoors":
        # the room's own walls as its picture shows them (img3d/concept_depth.py room_faces), with the room's
        # size they were measured in
        sp["_concept"]["faces"] = [dict(f, room_m=dp.get("room_m")) for f in dp["faces"]]
    return sp


LIKENESS = re.compile(r"\s*[,;]?\s*\b(?:(?:about |roughly |nearly )?(?:the )?(?:size|shape|height|length|width) of|"
                      r"(?:as|about as) (?:big|large|small|long|tall|wide|heavy) as|"
                      r"no (?:bigger|larger|taller|longer) than|(?:shaped|sized) like)\s+[^,;.]+", re.I)


def no_likeness(look: str) -> str:
    """A thing's look without what it is likened to for its size or shape: the words go to a picture model, which
    draws every thing they name (a stone "the size of a sleeping dog" was made a stone statue of a sleeping dog,
    11-19). Its size is the spec's own number."""
    out = LIKENESS.sub("", str(look or "")).strip(" ,;")
    return out or str(look or "")


def seen_called(sn: dict) -> str:
    """What a thing the picture shows is called in a picture's words: the head of the judge's words for its own
    part of the picture (looked at alone: the surer of its two readings), else the name it was listed by; things
    read together as one are the buildings."""
    if sn.get("group"):
        return "buildings"
    w = re.split(r"[,.;:]|\b(?:with|topped|that|which|standing|made|forming)\b", str(sn.get("words") or ""), maxsplit=1)[0]
    w = re.sub(r"^(a|an|the)\s+", "", w.strip(), flags=re.I).strip().lower()
    # (a head of one word is as often its first adjective as its noun: "dark, gnarled ...")
    return w if 2 <= len(w.split()) <= 5 else str(sn.get("name") or "").strip().lower()


def seen_kind(sn: dict) -> str | None:
    """A thing of a room's picture by the reader's own name for it: when the name ends with a kind's word ("long
    dining tables", "wooden sideboard") and holds no word of the kind the judge filed it under, it is that kind (the
    judge filed tables as a bench and a sideboard as a table, 11-20). A thing the judge filed under no kind stays
    so (a wall, a window: no box was taken for it)."""
    judged = sn.get("kind")
    if not judged or judged in ANY_KINDS and sn.get("group"):
        return judged
    toks = L._words(sn.get("name"))
    if not toks:
        return judged
    stems = {L.noun_stem(t) for t in toks}
    if any(L.noun_stem(w) in stems for syn in L._kind_words(judged) for w in L._words(syn)):
        return judged
    best = None
    for k in L.PK:
        if k in OPENING_KINDS or k in ANY_KINDS or (L.PK[k] or {}).get("placement") not in ("floor", "surface", "wall"):
            continue
        for syn in L._kind_words(k):
            sw = L._words(syn)
            n = len(sw)
            if n and n <= len(toks) and toks[len(toks) - n:-1] == sw[:-1] and L.noun_stem(toks[-1]) == L.noun_stem(sw[-1]) \
                    and (best is None or n > best[0]):
                best = (n, k)
    return best[1] if best else judged


def like_kinds(a, b) -> bool:
    """Two kinds one thing could be read as twice: the same, or of one family, or one that holds any thing; never a
    seat and a thing that is no seat (a bench at its table)."""
    if a == b or a in ANY_KINDS or b in ANY_KINDS:
        return True
    seat = lambda k: (L.PK.get(k) or {}).get("needs") == "seat"     # noqa: E731
    return seat(a) == seat(b) and L._root(a) == L._root(b)


def picture_pieces_settled(pcs: list, bases=()) -> tuple:
    """A measured room's pieces from its picture settled before they are made (places/generate.py makes every piece
    of the emitted spec): -> (pieces, left, merged).
    - a thing of a table-top kind the picture stands on its floor SURFACE_STANDS_M tall or more is a thing of the
      floor, made as what the reader called it at the size it shows (a candlestick kind is 0.3 m: a 2.2 m standing
      candle-branch was made 0.54 m, 11-20);
    - a thing the picture's depth did not stand on the floor (on a wall, overhead; not a table-top thing) is left in
      the picture the room's walls carry: no piece to make (a wall hanging was made a work piece, then refused by the
      layout, 11-20);
    - a thing the picture shows once that is a piece of the spec seen again (place_layout.same_thing) is that piece:
      it takes the picture's drawing, place, size and how high it stands, and adds the picture's words to its own;
      its phrases stay (a seat the plan names and the picture's seat were made twice, 11-20)."""
    R = L.pc.load_rules()
    out, left, merged = [], [], []
    for p in pcs:
        d = L.PK.get(p.get("kind")) or {}
        if L.PICTURE_ID.match(str(p.get("id"))) and d.get("placement") == "surface" and p.get("at_xy") and \
                len(p.get("_seen_size_m") or []) == 3 and float(p["_seen_size_m"][2]) >= SURFACE_STANDS_M:
            name = re.split(r"[;,]", str(p.get("look") or ""), maxsplit=1)[0].strip().lower()
            many = L.plural_noun((L._words(name) or [""])[-1]) and not p.get("_count")
            p = dict(p, kind="work_piece", called=p.get("called") or name, longest_m=round(max(p["_seen_size_m"]), 2),
                     **({"_count": int(L.picture_rules(R)["repeat_default"])} if many else {}))
            d = L.PK.get("work_piece") or {}
        if L.PICTURE_ID.match(str(p.get("id"))) and not p.get("at_xy") and d.get("placement") != "surface" \
                and not isinstance(p.get("hangs_m"), (int, float)):
            left.append({"id": p["id"], "kind": p.get("kind"), "called": p.get("called") or str(p.get("look") or "")[:60],
                         "why": "not on the floor in the picture: left in the picture the room's walls carry"})
            continue
        out.append(p)
    size = lambda p: p.get("_seen_size_m") or (L.PK.get(p.get("kind")) or {}).get("size_m")   # noqa: E731
    own = [p for p in out if not L.PICTURE_ID.match(str(p.get("id"))) and p["id"] not in set(bases)]
    taken, keep = set(), []
    for c in out:
        if not L.PICTURE_ID.match(str(c.get("id"))) or L.plural_count(c, R) != 1:
            keep.append(c)
            continue
        twin = next((p for p in own if p["id"] not in taken and L.same_thing(c, p, size(c), size(p), R)), None)
        if twin is None:
            keep.append(c)
            continue
        taken.add(twin["id"])
        if c.get("source") and not twin.get("source"):
            twin["source"] = c["source"]
        for k in ("at_xy", "facing_xy", "_seen_size_m", "_raised_m"):
            if c.get(k) is not None and twin.get(k) is None:
                twin[k] = c[k]
        if c.get("against") and twin.get("against") in (None, "", "not stated"):
            twin["against"] = c["against"]
        seen_words = str(c.get("look") or "").split(";", 1)[-1].strip()
        if seen_words and seen_words.lower() not in str(twin.get("look") or "").lower():
            twin["look"] = "; ".join(x for x in (str(twin.get("look") or "").strip().rstrip("."), seen_words) if x)
        merged.append({"id": c["id"], "into": twin["id"]})
    return keep, left, merged


DRESS_HEAD = re.compile(r"\s+(?:of|with|made|covered|in|on|upon|atop|from|holding|hanging|hung|displayed|wrapped|"
                        r"strewn|depicting|across|along|set|standing|for|at|mimicking|bearing|draped|lining|lined|"
                        r"filled|showing|under|over|against|beside|by|near|around|that|which)\b", re.I)
DRESS_ON_FACE = re.compile(r"\b(?:on|across|along|over|from|against|covering|lining|up)\b(?:\s+[\w-]+){0,3}?\s+"
                           r"(?:walls?|floors?|ceilings?|roofs?|rafters|beams)\b|\b(?:strewn|scattered)\b", re.I)
DRESS_HANGS = re.compile(r"\b(?:hanging|hung|hangs|suspended)\b", re.I)
DRESS_ON = re.compile(r"\b(?:on|upon|atop)\s+(?:the\s+|a\s+|an\s+|its\s+)?([a-z][a-z\- ]*?)(?=$|[,;.]|\s+(?:with|of|and|"
                      r"in|along|against|by|beside|near)\b)", re.I)


def dress_nouns(item: str) -> tuple:
    """(the item's head words, the nouns it names: the last word of each part of its head, "goblets and plates")."""
    head = DRESS_HEAD.split(str(item or ""), maxsplit=1)[0]
    parts = [L._words(x) for x in re.split(r"\s+(?:and|&)\s+|,", head)]
    return head.strip(), [x[-1] for x in parts if x]


def kind_of_noun(noun: str, head: str = "") -> str | None:
    """The floor or table-top kind whose word ends the head ("tables" -> table, "sideboards" -> cabinet)."""
    toks = L._words(head) or [noun]
    best = None
    for k, d in L.PK.items():
        if k in OPENING_KINDS or k in ANY_KINDS or (d or {}).get("placement") not in ("floor", "surface", "wall"):
            continue
        for syn in L._kind_words(k):
            sw = L._words(syn)
            n = len(sw)
            if n and n <= len(toks) and toks[len(toks) - n:-1] == sw[:-1] and \
                    L.noun_stem(toks[-1]) == L.noun_stem(sw[-1]) and (best is None or n > best[0]):
                best = (n, k)
    return best[1] if best else None


def with_dressing(spec: dict, dress: dict, rules: dict | None = None) -> dict:
    """The place's dressing (scenes/place_dress.py: what its picture was drawn furnished with) checked against the
    pieces the set will hold, each item put somewhere and said where ("_dressing": [{"item", "where", "piece"}]):
    - a piece of the set already (a noun of the item's head among the piece's name words, layout_rules "dressing"):
      that piece, its drawing the picture's own;
    - said to hang, or to be on or across the walls, floor or roof, or a part of the room itself, or a thing that
      hangs: in the pictures the room's walls, floor and roof carry (no piece);
    - said to stand on a piece of the set: on it, in its drawing; on a thing the set lacks: that thing is made;
    - else made from its words: of the floor or table-top kind its head names, else a work piece called by it, as
      many as its plural asks, placed by the layout's own rules ("_dressing": kept off the plan's floor as the
      picture's own things are). The picture drew a rich room's tables, benches and plate; its set had one of each
      of four and nothing else, and nobody checked (11-20)."""
    sp = json.loads(json.dumps(spec))
    items = [str(x).strip() for x in (dress or {}).get("dressing") or [] if str(x).strip()]
    if not items:
        return sp
    R = rules or L.pc.load_rules()
    dr = R.get("dressing") or {}
    hangs = {L.noun_stem(w) for w in dr.get("hangs") or []}
    room_own = {L.noun_stem(w) for w in dr.get("room_own") or []}
    many = int(L.picture_rules(R)["repeat_default"])
    bases = {r.get("b"): r.get("a") for r in sp.get("relations") or [] if L.is_base_relation(sp, r)}
    pcs = sp.get("pieces") or []

    def words_of(p):
        ws = set(L._name_of(p)) | set(L._words(p.get("called")))
        ws |= set(L._words(re.split(r"[;,]", str(p.get("look") or ""), maxsplit=1)[0]))
        return {L.noun_stem(t) for t in ws}

    def found(nouns, head=""):
        for p in pcs:
            if {L.noun_stem(n) for n in nouns} & words_of(p):
                return p
        # (a head of two nouns names the thing by the first as well: the word before its last, when that is a
        # piece's own kind - seats named by what they are were made a second time as chairs, 11-20)
        ws = L._words(head)
        if len(ws) > 1:
            for p in pcs:
                if L.noun_stem(ws[-2]) in {L.noun_stem(t) for t in L._words(str(p.get("kind") or "").replace("_", " "))}:
                    return p
        return None

    left = {L.noun_stem(t) for x in sp.get("_picture_left") or [] for t in L._words(x.get("called"))}
    report, n_new = [], 0
    for it in items:
        head, nouns = dress_nouns(it)
        stems = {L.noun_stem(n) for n in nouns}
        p = found(nouns, head)
        if p is not None:
            where = f"the piece {p['id']} ({p.get('kind')})" + (f", built as the base under {bases[p['id']]}"
                                                                 if p["id"] in bases else "")
            report.append({"item": it, "where": where, "piece": p["id"]})
            continue
        if stems & left:
            report.append({"item": it, "where": "on a wall in the picture: in the picture the room's walls carry",
                           "piece": None})
            continue
        kd = kind_of_noun(nouns[-1] if nouns else "", head) if nouns else None
        if stems & hangs or (kd and (L.PK.get(kd) or {}).get("placement") == "wall") or DRESS_HANGS.search(it):
            report.append({"item": it, "where": "hangs: in the pictures the room's walls and roof carry", "piece": None})
            continue
        # (a part of the room named first and told about after, "walls painted pale": any word of a head that names
        # no floor or table-top kind)
        own = stems & room_own or (not kd and {L.noun_stem(t) for t in L._words(head)} & room_own)
        if DRESS_ON_FACE.search(it) or own:
            report.append({"item": it, "where": "the room's own walls, floor or roof: in the pictures they carry",
                           "piece": None})
            continue
        m = DRESS_ON.search(it[len(head):])
        on = L._words(m.group(1)) if m else []
        if on:
            host = found([on[-1]])
            if host is not None:
                report.append({"item": it, "where": f"on the piece {host['id']} ({host.get('kind')}), in its drawing",
                               "piece": host["id"]})
                continue
            # (on a thing the set lacks: that thing is made, with the item on it in its words)
            head, nouns, kd = m.group(1).strip(), [on[-1]], kind_of_noun(on[-1], m.group(1))
        if not nouns:
            continue
        n_new += 1
        pid = f"d{n_new}"
        while any(q["id"] == pid for q in pcs):
            n_new += 1
            pid = f"d{n_new}"
        kd = kd if kd and (L.PK.get(kd) or {}).get("placement") in ("floor", "surface") else None
        # (made from words alone, its age is said in them: no picture of the place tells its maker)
        age = str(sp.get("period_words") or sp.get("period") or "").replace("_", " ").strip()
        piece = {"id": pid, "kind": kd or "work_piece", "phrases": [],
                 "look": f"{it}; {age}" if age and age.lower() not in it.lower() else it, "against": "not stated",
                 "_dressing": True, "_picture": True,
                 "_count": many if L.plural_noun(L._words(head)[-1] if L._words(head) else "") else 1}
        if not kd:
            piece["called"] = re.sub(r"^(a|an|the)\s+", "", head.strip().lower())
        pcs.append(piece)
        report.append({"item": it, "where": f"not in the picture: made from its words as {pid} ({piece['kind']}), "
                                            f"{piece['_count']} placed by the layout", "piece": pid})
    sp["pieces"] = pcs
    sp["_dressing"] = report
    return sp


SIZE_OFF = 1.6                   # the picture's thing this many times longer or shorter than the story's is not it


def size_agrees(stated, seen) -> bool:
    """Whether a thing as the concept picture measures it (seen: its size in metres) can be the piece whose longest
    side the story states; a piece with no stated size agrees with any."""
    try:
        st, sn = float(stated), max(float(v) for v in seen)
    except (TypeError, ValueError):
        return True
    return st <= 0 or sn <= 0 or (st / SIZE_OFF <= sn <= st * SIZE_OFF)


def _same_part(a, b, k: float = 0.6, like: float = 0.0) -> bool:
    """Two boxes of a picture that are mostly the same part of it (their overlap over the smaller one's area), and,
    with `like`, of like size (the smaller at least that much of the larger)."""
    if not a or not b:
        return False
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    aa, ab = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return w > 0 and h > 0 and w * h >= k * min(aa, ab) and min(aa, ab) >= like * max(aa, ab)


OPEN_FAR_M = 32.0                # a thing farther than this from the picture's eye, or larger than OPEN_BIG_M, is
OPEN_BIG_M = 30.0                # part of what lies beyond the set (its panorama), not a piece on it
OPEN_FRONT_M = 4.0               # the set's middle: open ground this far in front of the nearest piece
OPEN_ROUND_M = 6.0               # ... and the stage reaches this far beyond its pieces on every side
OPEN_STAGE_M = (16.0, 70.0)      # the stage's side, least and most
OPEN_LIKE = 0.4                  # two boxes are one thing seen twice only when the smaller is this much of the larger
OPEN_SEEN_MOST = 8               # the things of the picture built besides the plan's own, at most
OPEN_SCALE = (0.6, 3.0)          # how far the picture's measured metres may be corrected by its things' real sizes
OPEN_SCALE_BY_M = 1.5            # ... those of them that are really this tall or taller
OPEN_BARE_M = 6.0                # a place with nothing standing on it: its middle this far before the picture's eye
LAND_ID = "land"                 # the piece that is the picture's own land (scenery beside the world)
VIEW_EYE_M = (1.2, 6.0)           # the picture's eye over the ground, within reason
VIEW_SIDE_DEG = 12.0             # the picture's own land stands for its width and this much more on either side
VIEW_FRONT_DEG = (30.0, 75.0)


def open_scale(pcs: list, concept: dict) -> float:
    """The measured picture's metres corrected by how tall its things really are (the judge's "real_m" for each,
    scenes/concept.py): the middle one of their ratios, within OPEN_SCALE. A whole smithy measured 4 m wide and 3 m
    tall, and was built so (11-18)."""
    dp_ = concept.get("depth") or {}
    things = dp_.get("things") or {}
    chk, seen = concept.get("spec") or {}, concept.get("seen") or []
    rs = []
    for p in pcs:
        i = int(p["id"][1:]) - 1 if p["id"].startswith("c") and p["id"][1:].isdigit() else -1
        src = chk.get(p["id"]) or (seen[i] if 0 <= i < len(seen) else {})
        key = f"spec:{p['id']}" if f"spec:{p['id']}" in things else f"seen:{i}"
        t = things.get(key)
        # (not by the land's own things: how big a rock or a cliff really is is anyone's guess, and the form made
        # from the picture's depth is measured with what the frame cut carried on; nor by a small thing, whose box
        # is loose: a bench judged 0.4 m tall made a cave mouth 3 m wide for a dragon to live in, 11-19)
        if src.get("natural") or p.get("natural") or (dp_.get("relief") or {}).get("of") == key:
            continue
        if t and src.get("real_m") and t["size_m"][2] > 0.2 and float(src["real_m"][1]) >= OPEN_SCALE_BY_M:
            rs.append(float(src["real_m"][1]) / float(t["size_m"][2]))
    if not rs:
        return 1.0
    rs.sort()
    return round(min(OPEN_SCALE[1], max(OPEN_SCALE[0], rs[len(rs) // 2])), 3)


HIGH_M = (0.45, 1.2)             # land that rises this much: nobody is stood on it; this much: no camera stands in it
HIGH_CELL_M, HIGH_HALF_M = 0.5, 40.0
HIGH_NEAR_M, HIGH_MOST = 10.0, 0.5


def land_high(tops: dict, eye: list, sc: float, ox: float, oy: float, sight: dict | None = None) -> dict | None:
    """Where the picture's land rises (img3d/concept_depth.py tops_of), as cells of the set's ground in the form
    of its water (places/ground_map.py: {"cell_m", "half_m", "runs"}): "runs" where nobody is stood, "tall_runs"
    where no camera stands. The staged people of a river bank stood inside the bank's own rise, and cameras looked
    at them from within it (11-19)."""
    import ground_map as GM
    z = (tops or {}).get("z")
    if not z:
        return None
    c, x0, y0 = float(tops["cell_m"]), float(tops["x0"]), float(tops["y0"])
    n = GM.cells(HIGH_HALF_M, HIGH_CELL_M)
    out = {"cell_m": HIGH_CELL_M, "half_m": HIGH_HALF_M}
    shut = False
    for name, least in (("runs", HIGH_M[0]), ("tall_runs", HIGH_M[1])):
        m = []
        for i in range(n):
            row = []
            for j in range(n):
                x, y = GM.cell_mid(i, j, HIGH_HALF_M, HIGH_CELL_M)
                # (the set's frame -> the measured picture's)
                a, b = int(((y + oy) / sc + eye[1] - y0) // c), int(((x + ox) / sc + eye[0] - x0) // c)
                row.append(0 <= a < len(z) and 0 <= b < len(z[a]) and z[a][b] * sc >= least)
            m.append(row)
        # (land that rises over most of the ground round the set's middle is the ground itself, tilted in the
        # picture's measure: it bars nobody)
        k = int(HIGH_NEAR_M / HIGH_CELL_M)
        mid = [row[n // 2 - k:n // 2 + k] for row in m[n // 2 - k:n // 2 + k]]
        if sum(map(sum, mid)) > HIGH_MOST * max(1, sum(map(len, mid))):
            m = [[False] * n for _ in range(n)]
            shut = True
        out[name] = GM.runs_of(m)
    cells_ = {} if shut else sight_cells(sight, eye, sc, ox, oy)
    if cells_:
        # how high it stands, in fine cells of the set's ground: what a camera's line of sight to someone passes
        # over or is stopped by (scenes/speakers.py land_between). (The search knew where no camera stands, not
        # what stands between a camera and a person: a rail's top lay across half of a close shot, 11-27)
        out["tops"] = {"cell_m": SIGHT_CELL_M, "half_m": HIGH_HALF_M,
                       "cells": [[i, j, zz[0], zz[1]] for (i, j), zz in sorted(cells_.items())]}
    return out if out["runs"] or out["tall_runs"] else None


SIGHT_CELL_M = 0.25          # the cells a line of sight is asked of (img3d/concept_depth.py SIGHT_CELL_M)


def sight_cells(sight: dict | None, eye: list, sc: float, ox: float, oy: float) -> dict:
    """The picture's fine height cells (concept_depth.tops_of at SIGHT_CELL_M) that rise HIGH_M[0] or more, in the
    set's frame: {(row, column): [from, to] metres} of a SIGHT_CELL_M grid over HIGH_HALF_M (from: how low
    what rises there begins: 0.0 for a thing standing on the ground, higher for one that hangs or spans)."""
    import ground_map as GM
    z = (sight or {}).get("z")
    if not z:
        return {}
    c, x0, y0 = float(sight["cell_m"]), float(sight["x0"]), float(sight["y0"])
    out = {}
    for a, row in enumerate(z):
        for b, v in enumerate(row):
            if v * sc < HIGH_M[0]:
                continue
            # (the measured picture's frame -> the set's: land_high's own mapping the other way)
            x, y = (x0 + (b + 0.5) * c - eye[0]) * sc - ox, (y0 + (a + 0.5) * c - eye[1]) * sc - oy
            if abs(x) >= HIGH_HALF_M or abs(y) >= HIGH_HALF_M:
                continue
            k = GM.cell_of(x, y, HIGH_HALF_M, SIGHT_CELL_M)
            lo = round(float(((sight.get("lo") or [])[a:a + 1] or [[]])[0][b:b + 1] and sight["lo"][a][b] or 0.0) * sc, 1)
            was = out.get(k)
            out[k] = [min(was[0], lo), max(was[1], round(v * sc, 1))] if was else [lo, round(v * sc, 1)]
    return out


def open_places(pcs: list, concept: dict) -> tuple:
    """Where the pieces of a place in the open stand, from its concept picture measured (img3d/concept_depth.py):
    each one's place and size as the picture has them, about a middle on the open ground in front of them, its front
    toward that ground. -> (the pieces that are built, the stage's size or None). A piece the picture does not
    place stands where the layout finds room, as before."""
    dp = concept.get("depth") or {}
    things, eye = dp.get("things") or {}, (dp.get("eye") or [0.0, 0.0])[:2]
    seen_key = {f"c{i + 1}": f"seen:{i}" for i in range(len(concept.get("seen") or []))}
    at, out = {}, []
    sc = open_scale(pcs, concept)
    rl = dp.get("relief") or {}
    ld = dp.get("land") if isinstance(dp.get("land"), dict) and (dp.get("land") or {}).get("glb") else {}
    for p in pcs:
        key = f"spec:{p['id']}" if f"spec:{p['id']}" in things else seen_key.get(p["id"], "")
        t = things.get(key)
        if not t:
            out.append(p)
            continue
        if key in (ld.get("has") or []) and not p.get("phrases"):
            continue                         # (the picture's land has it, img3d/concept_depth.py land: not built twice)
        t = dict(t, size_m=[float(v) * sc for v in t["size_m"]])
        x, y = (t["xy"][0] - eye[0]) * sc, (t["xy"][1] - eye[1]) * sc
        if rl.get("of") == key and rl.get("glb"):
            # the land's own form, shaped from the picture's depth (img3d/concept_depth.py relief): where and as
            # big as that shape is, whole
            p["relief"] = {"glb": rl["glb"], "size_m": rl["size_m"]}
            at[p["id"]] = (x, y, list(t["size_m"]))
            out.append(p)
            continue
        far = math.hypot(x, y) > OPEN_FAR_M or max(t["size_m"]) > OPEN_BIG_M
        if far and not p.get("phrases"):
            continue                         # (it lies beyond the set: the panorama's)
        k = min(1.0, OPEN_FAR_M / max(math.hypot(x, y), 1e-6))
        size = [min(float(v), OPEN_BIG_M) for v in t["size_m"]]
        at[p["id"]] = (x * k, y * k, size)
        out.append(p)
    if not at and not ld:
        return out, None
    if at:
        ox = sum(v[0] for v in at.values()) / len(at)
        oy = min(v[1] - v[2][1] / 2 for v in at.values()) - OPEN_FRONT_M
    else:                                    # (nothing stands there: the set's middle on the ground before the eye)
        ox, oy = 0.0, OPEN_BARE_M * sc
    if ld:
        # all the land the picture shows (img3d/concept_depth.py land), where the picture has it: the place's
        # scenery, beside its world; nothing is laid out against it and nobody is kept off it
        g = [float(v) * sc for v in ld["size_m"]]
        out.append({"id": LAND_ID, "kind": "terrain", "against": "free", "phrases": [], "scenery": True,
                    "look": "the land of the place's picture", "relief": {"glb": ld["glb"], "size_m": ld["size_m"]},
                    "at_xy": [round((ld["xy"][0] - eye[0]) * sc - ox, 3), round((ld["xy"][1] - eye[1]) * sc - oy, 3)],
                    "under_m": round(float(ld.get("under_m") or 0.0) * sc, 4), "_seen_size_m": [round(v, 3) for v in g],
                    "high": land_high(ld.get("tops"), eye, sc, ox, oy, ld.get("sight")),
                    # (the picture's eye in the set's frame, how high and how wide it sees: the place's panorama is
                    # made from the picture, from there, places/pieces.py "view")
                    "view": {"eye_at": [round(-ox, 2), round(-oy, 2)],
                             "eye_h": round(min(VIEW_EYE_M[1], max(VIEW_EYE_M[0], float((dp.get("eye") or [0, 0, 1.6])[2]) * sc)), 2),
                             "front_deg": round(min(VIEW_FRONT_DEG[1], max(VIEW_FRONT_DEG[0], float(dp.get("hfov_deg") or 60.0) / 2
                                                                         + VIEW_SIDE_DEG)), 0)}})
    if not at:
        return out, None
    half = 0.0
    for p in out:
        if p["id"] in at:
            x, y, size = at[p["id"]]
            p.update(at_xy=[round(x - ox, 3), round(y - oy, 3)], facing_xy=[0.0, -1.0], _seen_size_m=[round(v, 3) for v in size])
            half = max(half, abs(x - ox) + size[0] / 2, abs(y - oy) + size[1] / 2)
    side = round(min(OPEN_STAGE_M[1], max(OPEN_STAGE_M[0], 2 * (half + OPEN_ROUND_M))), 1)
    tall = max([v[2][2] for v in at.values()] + [6.0])
    return out, [side, side, round(tall, 1)]


def technique(style: str) -> str:
    """A book's art style with only its way of painting left (as world.set_picture_prompt): the clause before its
    colon, without the names of building styles. Its other words are things to draw: given whole to a panorama of
    bare far land, "cathedral-like stone and iron, candlelit" stood a cathedral with candles on the open ground,
    11-18."""
    st = (style.split(":", 1)[0] if ":" in (style or "") else (style or "")).strip().rstrip(".")
    return re.sub(r"(?i)\b(gothic|baroque|romanesque|victorian|byzantine|art deco|art nouveau|rococo|"
                  r"neo-?classical|renaissance|medieval)\b\s*", "", st).strip(" ,")


ABSENT = re.compile(r"^\s*(there\s+(is|are)\s+(no|not|nothing)\b|no\s|nothing\s|it\s+(has|holds)\s+no\b)", re.I)


def present_only(text: str) -> str:
    """A place's words with the sentences that say what is absent left out: a picture model draws what it is told
    of, absent or not ("There are no buildings, tools, or standing objects on the ground" stood in every key's
    words of a bare summit, and its keys had a carved stone doorway, 11-19)."""
    parts = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
    return " ".join(x for x in parts if x and not ABSENT.match(x)).strip()


# what lies round a place in the open (the concept reader's "around", scenes/concept.py AROUND_ASK), as its world's
# look begins. A place with water or a town round it has its world drawn as that (places/pieces.py
# WORLD_ROUND_WORDS), from these words and what the picture shows far off: never from the place's own words or its
# picture (drawn from those, a panorama had the place's own building in it again, close by). "land", and a concept
# read before the question was asked: the words and the world it had before, untouched
ROUND_LOOK = {"water": "open water on every side, out to a far level horizon",
              "buildings": "the walls and roofs of a town far off on every side, along the horizon"}
PICTURE_DIR = [0.0, 1.0]         # the way the place's picture looks, in the set's frame: its eye stands on the -y side
#                                  and looks along +y (open_places; a made floor's room frame, img3d/concept_depth.py)


def round_of(concept: dict) -> str:
    """What lies round a place in the open: "water", "buildings", else "land" (as before the question was asked)."""
    a = concept.get("around") if concept.get("space") == "outdoors" else None
    return a if a in ROUND_LOOK else "land"


def round_look(rnd: str, per: str, far: str, overhead: str, tech: str) -> str:
    """The look of the world of a place with water or buildings round it: what lies round it, what the picture shows
    far off, its sky, the way it is painted. Nothing of the place itself and no ground."""
    lead = ROUND_LOOK[rnd] + (f"; far off: {far[0].lower() + far[1:]}" if far else "")
    return "; ".join(x for x in (f"{per}: {lead}".strip(": ") if per != "not stated" else lead,
                                 f"overhead: {overhead}" if overhead else "", f"painted as a {tech}" if tech else "") if x)


def outdoors(sp: dict, spec: dict, concept: dict) -> dict:
    """A place in the open (its concept picture shows it outdoors, or its spec says so) is built as a world: the
    land round where its people stand, the sky, and a flat patch of ground under them, all one piece made from a
    panorama of the place drawn from the concept picture (pieces "terrain", made_as "world"); the pieces the plan
    names stand free on that ground. No walls, openings or views outside; a phrase that lands on no piece is the open
    ground."""
    sp = dict(sp, kind="outdoors", openings=[], outside="")
    sp.pop("_views", None)
    land = re.sub(r"^\s*(inside|outside)\s*:\s*", "", str(spec.get("_director_room") or spec.get("room") or ""),
                  flags=re.I).strip().rstrip(".")
    concept = dict(concept, land=present_only(concept.get("land")))
    if str(concept.get("land") or "").strip():     # (its picture was drawn anew as the whole place: those words)
        land = f"{str(concept['land']).strip().rstrip('.')}. With {land[0].lower() + land[1:]}" if land else str(concept["land"]).strip().rstrip(".")
    land = f"{str(spec.get('period_words') or spec.get('period') or '').replace('_', ' ')}: {land}".strip(": ") if spec.get("period") != "not stated" \
        else land
    sf = concept.get("surfaces") or {}
    said = "; ".join(f"{k}: {str(v).strip().rstrip('.')}" for k, v in (("the ground", sf.get("floor")),
                                                                         ("overhead", sf.get("ceiling")),
                                                                         ("the light", concept.get("light"))) if v)
    # what the plan sends people to and what the place's picture shows standing on its ground is built to stand on
    # the set's own ground, each where the picture has it (open_places); what lies far off is the panorama's (a far
    # mountain made a piece stood 80 m tall on the stage)
    pcs = [dict(p, against="free") for p in sp.get("pieces") or [] if p.get("kind") not in ("terrain",)
           and (p.get("phrases") or p.get("source"))]
    # (a landmark the plan names that the place's picture does not show is not made from its words alone: the
    # picture is the place, and people sent there stand on the open ground. Two such were a boulder with a hole
    # and a cube of rock, 11-18)
    # everything built there as one thing (the concept reader's "group"): it stands for every landmark of the
    # plan and of the picture, and what the plan sends people to at any of them is at it
    gi = next((i for i, sn in enumerate(concept.get("seen") or []) if sn.get("group")), None)
    grp = next((p for p in pcs if gi is not None and p["id"] == f"c{gi + 1}"), None)
    gone = {}
    # (the land's own things, a boulder or a bush, are not built: they stand apart, each where the picture has it)
    chk = concept.get("spec") or {}
    nat = {p["id"] for p in pcs if p.get("natural") or (chk.get(p["id"]) or {}).get("natural")}
    if grp:
        gone = {p["id"]: grp["id"] for p in pcs if p is not grp and p["id"] not in nat}
        grp["phrases"] = list(dict.fromkeys(ph for p in pcs if p["id"] not in nat for ph in p.get("phrases") or []))
        pcs = [grp] + [p for p in pcs if p["id"] in nat]
    pcs = [p for p in pcs if not (p.get("kind") == "landmark" and not p.get("source")
                                  and p["id"] in chk and not chk[p["id"]].get("in_picture"))]
    pcs, stage = open_places(pcs, concept)
    if stage:
        sp["_room_m"] = stage
    scenery = [p for p in pcs if p.get("scenery")]
    if stage or scenery:
        # what stands there and the land round it are placed from the one picture, seen from its eye: the cameras
        # keep to that side (world_stage "picture_dir", scenes/speakers.py picture_side)
        sp["_picture_dir"] = list(PICTURE_DIR)
    pcs = [p for p in pcs if not p.get("scenery")]
    ids = {p["id"] for p in pcs}
    # the part of the land the plan sends people to (the director's land_places, the first the shots name): the
    # panorama is drawn with it close in front of the eye, and the stage is set there (world_stage)
    # (the world is what lies round the set and beyond it: its real ground with the panorama far off. No part of
    # the land is drawn close in the panorama and no thing is looked for in it: a landmark is a piece on the set,
    # shaped from its own part of the concept picture)
    # the part of the land the plan sends people to (the director's land_places, the first the shots name: a
    # water's edge, a path): the panorama is drawn with it close by, on the ground, and the stage is set there
    lp = spec.get("land_places") if isinstance(spec.get("land_places"), dict) else {}
    order = [ph for ph in (spec.get("_phrases") or []) if ph in lp] + [ph for ph in lp if ph not in (spec.get("_phrases") or [])]
    spot = str(lp[order[0]]).strip().rstrip(".") if order else ""
    # the panorama is drawn from what the picture shows far off, its ground and its sky, in words alone: with the
    # picture as its reference, or the place's own words, it had the place's buildings in it again, close by
    far = str(concept.get("far") or "").strip().rstrip(".")
    per = str(spec.get("period_words") or spec.get("period") or "").replace("_", " ")
    far_look = "; ".join(x for x in (
        f"{per}: {far}".strip(": ") if per != "not stated" else far,
        "; ".join(f"{k}: {str(v).strip().rstrip('.')}" for k, v in (("the ground", sf.get("floor")), ("overhead", sf.get("ceiling"))) if v),
        (f"painted as a {technique(str(spec.get('_style') or ''))}" if technique(str(spec.get("_style") or "")) else "")) if x) \
        if far else ""
    rnd = round_of(concept)
    if rnd != "land":                        # (water or a town round it: drawn as that, with no ground of the land's)
        far_look = round_look(rnd, per, far, str(sf.get("ceiling") or "").strip().rstrip("."),
                              technique(str(spec.get("_style") or "")))
    # the place's own ground seen from straight above (places/ground_map.py), drawn from the whole land's words and
    # its ground's, the parts of the land the plan sends people to on it, the concept picture as the land's look
    ground = "; ".join(x for x in (land, f"the ground: {str(sf['floor']).strip().rstrip('.')}" if sf.get("floor") else "") if x)
    # (with the picture's own land built: the panorama is that picture carried on all the way round, in the whole
    # land's words, from the picture's eye)
    view = next((p["view"] for p in scenery if p.get("view")), None) if concept.get("concept") else None
    pcs.append({"id": "t1", "kind": "terrain", "against": "free", "phrases": [],
                "look": ((not view and far_look) or "; ".join(x for x in (land, said, technique(str(spec.get("_style") or "")) if view
                                                                      else str(spec.get("_style") or "")) if x))
                # (the picture carried on all the way round: behind its eye, what lies round the place)
                + (f"; round it, behind and to both sides: {ROUND_LOOK[rnd]}" if view and rnd != "land" else ""),
                **({"around": rnd} if rnd != "land" and not view else {}),
                **({"spot": spot} if spot and not view else {}), "land_words": land, "surface_words": said,
                **({"view": view} if view else {}),
                **({"source": concept["concept"]} if concept.get("concept") and (view or not far_look) else {}),
                **({"map_words": ground, "land_places": {ph: str(lp[ph]).strip().rstrip(".") for ph in order},
                    "map_style": technique(str(spec.get("_style") or ""))} if ground else {}),
                **({"map_source": concept["concept"]} if ground and concept.get("concept") else {})})
    sp["pieces"] = pcs + scenery             # (after the world: the first terrain piece is the world)
    sp["relations"] = [r for r in sp.get("relations") or [] if r.get("a") in ids and r.get("b") in ids]
    sp["named_places"] = {ph: (gone.get(v, v) if gone.get(v, v) in ids else "floor")
                          for ph, v in (spec.get("named_places") or {}).items()}
    return sp


def made_floor(concept: dict) -> bool:
    """A place in the open whose ground is itself built: a made floor with an edge round it, under the sky (the
    concept reader's "ground": "built", scenes/concept.py GROUND_ASK)."""
    return concept.get("space") == "outdoors" and concept.get("ground") == "built"


def picture_stage(concept: dict) -> dict:
    """The picture's own land of a made floor in the open (img3d/concept_depth.py stage_land: the depth's "land",
    "stage": true), when its picture was measured with it; {} for every other place, and for a made floor measured
    before there was one: that one is built as it was (open_floor's low walls and a world from words) until its
    picture is measured again."""
    dp = concept.get("depth") or {}
    ld = dp.get("land") if isinstance(dp.get("land"), dict) else {}
    return ld if made_floor(concept) and dp.get("room_m") and ld.get("stage") and ld.get("glb") else {}


def stage_pieces(pcs: list, concept: dict, land: str, said: str, tech: str) -> tuple:
    """A picture stage's own pieces: -> (the floor's pieces without those the picture's land has, the place's world,
    the picture's land).

    The land (LAND_ID, scenery) is the picture itself at its own depth, in the room's frame: everything the picture
    shows standing on and round the floor that is no loose piece of the set. It stands where it was measured, its
    own floor just under the real one ("under_m": the real floor, with the floor's own picture on it, is the one
    people stand on and the one seen); where it rises nobody is stood and no camera stands ("high", land_high).
    The world is the picture carried on all the way round from the picture's own eye ("view": places/pieces.py),
    every part of it beyond the land (STAGE_FRONT_DEG: the place's structure is in that panorama again, and stood
    near it stood twice); its flat ground is water for a floor that stands in water, else there is none ("ground":
    "none"): under the floor's edge is what the land and the panorama show there."""
    dp, ld = concept.get("depth") or {}, picture_stage(concept)
    eye = [float(v) for v in (dp.get("eye") or [0.0, 0.0, 1.6])]
    seen_key = {f"c{i + 1}": f"seen:{i}" for i in range(len(concept.get("seen") or []))}
    has = set(ld.get("has") or [])
    # (what the picture's land has is not built again: open_places)
    pcs = [p for p in pcs if p.get("phrases") or seen_key.get(p["id"], f"spec:{p['id']}") not in has]
    rnd = round_of(concept)
    view = {"eye_at": [round(eye[0], 2), round(eye[1], 2)],
            "eye_h": round(min(VIEW_EYE_M[1], max(VIEW_EYE_M[0], eye[2])), 2), "front_deg": STAGE_FRONT_DEG}
    scenery = {"id": LAND_ID, "kind": "terrain", "against": "free", "phrases": [], "scenery": True,
               # (the picture is drawn with its own light, its lamps and lit windows: its land gives that light as
               # the world round it does, places/pieces.py "own_light". Lit only by the set's lights at night, a
               # stage's wide pictures showed under a quarter of the frame over near black, 11-27)
               "look": "the land of the place's picture", "relief": {"glb": ld["glb"], "size_m": ld["size_m"],
                                                                     "own_light": True},
               "at_xy": [round(float(ld["xy"][0]), 3), round(float(ld["xy"][1]), 3)],
               "under_m": round(float(ld.get("under_m") or 0.0), 4),
               "_seen_size_m": [round(float(v), 3) for v in ld["size_m"]],
               # (the land's frame is the set's own: no eye to move it by, no scale)
               "high": land_high(ld.get("tops"), [0.0, 0.0], 1.0, 0.0, 0.0, ld.get("sight")), "view": view}
    world = {"id": "t1", "kind": "terrain", "against": "free", "phrases": [],
             "look": "; ".join(x for x in (land, said, tech) if x)
             + (f"; round it, behind and to both sides: {ROUND_LOOK[rnd]}" if rnd != "land" else ""),
             "ground": "water" if rnd == "water" else "none", "land_words": land, "surface_words": said,
             "view": view, "source": concept["concept"]}
    return pcs, world, scenery


def open_floor(sp: dict, spec: dict, concept: dict) -> dict:
    """A place in the open whose ground is itself built (made_floor) is built as a room with no roof, not as open
    land: people stand on a flat floor of the picture's floor, a low wall of the picture's sides stands round its
    edge (OPEN_EDGE_M: seen over, never a room's wall), nothing is overhead, and the picture's things stand on it
    where the picture has them, each made as a room's things are (with_concept). Round it and over it lies the
    place's world, as round a place on open land (pieces "terrain", made_as "world"): the far land and the sky,
    drawn from words alone; the set is lit by it (open_floor_stage).

    (11-26: built as open land, such a place was sandy ground with every built thing of its picture, its floor and
    its edge too, shaped as one piece ten metres wide: a smear of spikes, and no floor to stand on.)

    The spec keeps the kind "outdoors" (no door or window of a room kind's own, none of its dressing) with the
    marks "_open_top" and "_edge_m"; "_room_m" is the floor as the picture measures it, its height the stage's (how
    high a camera may stand), not the walls'.

    (11-27: a made floor whose picture was measured with its own land, picture_stage, keeps that picture's
    structure: the floor, its things and its stage as here; in place of the low walls the picture's land standing
    round the floor, and in place of the world from words the picture carried on all the way round, stage_pieces.
    Marked "_picture_stage". Built with the plain low walls, a floor's posts, house and railings were all lost.)"""
    sp = dict(sp, kind="outdoors", openings=[], outside="", _open_top=True, _edge_m=OPEN_EDGE_M)
    for k in ("_views", "_roof"):            # (no view through a window, no roof on timbers)
        sp.pop(k, None)
    if sp.get("_room_m"):                    # (measured as a room: WALL_MIN_M; open to the sky, the stage's height)
        sp["_room_m"] = [sp["_room_m"][0], sp["_room_m"][1], max(float(sp["_room_m"][2]), OPEN_TOP_STAGE_M)]
    pcs = [p for p in sp.get("pieces") or [] if p.get("kind") != "terrain"]
    ids = {p["id"] for p in pcs}
    land = re.sub(r"^\s*(inside|outside)\s*:\s*", "", str(spec.get("_director_room") or spec.get("room") or ""),
                  flags=re.I).strip().rstrip(".")
    per = str(spec.get("period_words") or spec.get("period") or "").replace("_", " ")
    land = f"{per}: {land}".strip(": ") if per != "not stated" else land
    sf = concept.get("surfaces") or {}
    stage = picture_stage(concept) if concept.get("concept") else {}
    said = "; ".join(f"{k}: {str(v).strip().rstrip('.')}" for k, v in (("the floor", sf.get("floor")),
                                                                         ("its edge" if stage else "the low wall round its edge", sf.get("walls")),
                                                                         ("overhead", sf.get("ceiling")),
                                                                         ("the light", concept.get("light"))) if v)
    # the world round the floor is what the picture shows far off and overhead, in words alone (drawn from the
    # picture, a panorama had the place's own built things in it again, close by: outdoors()); the floor is no part
    # of it, and no ground map is drawn: nobody is sent out onto that ground
    far = str(concept.get("far") or "").strip().rstrip(".")
    tech = technique(str(spec.get("_style") or ""))
    far_look = "; ".join(x for x in (
        f"{per}: {far}".strip(": ") if per != "not stated" else far,
        f"overhead: {str(sf['ceiling']).strip().rstrip('.')}" if sf.get("ceiling") else "",
        f"painted as a {tech}" if tech else "") if x) if far else ""
    rnd = round_of(concept)
    if rnd != "land":
        # (water or a town round the floor: its world drawn as that, and never from the place's own words and
        # picture, which the look falls back to when the picture shows nothing far off. In water, the world's own
        # flat ground is water too: the floor stands in it, places/pieces.py "ground")
        far_look = round_look(rnd, per, far, str(sf.get("ceiling") or "").strip().rstrip("."), tech)
    if (concept.get("depth") or {}).get("room_m"):
        sp["_picture_dir"] = list(PICTURE_DIR)   # (measured from the one picture: the cameras keep to its side)
    scenery = []
    if stage:
        sp["_picture_stage"] = True
        pcs, world, land_piece = stage_pieces(pcs, concept, land, said, tech)
        ids = {p["id"] for p in pcs}
        pcs.append(world)
        scenery = [land_piece]
    else:
        pcs.append({"id": "t1", "kind": "terrain", "against": "free", "phrases": [],
                    "look": far_look or "; ".join(x for x in (land, said, str(spec.get("_style") or "")) if x),
                    **({"around": rnd} if rnd != "land" else {}), **({"ground": "water"} if rnd == "water" else {}),
                    "land_words": land, "surface_words": said,
                    **({"source": concept["concept"]} if concept.get("concept") and not far_look else {})})
    sp["pieces"] = pcs + scenery             # (after the world: the first terrain piece is the world)
    sp["relations"] = [r for r in sp.get("relations") or [] if r.get("a") in ids and r.get("b") in ids]
    # (a phrase that lands on no piece of the floor, a door of the spec's among them, is the open floor)
    sp["named_places"] = {ph: (v if v in ids else "floor") for ph, v in (sp.get("named_places") or {}).items()}
    return sp


VIEW_SIZE_M = (48.0, 24.0)       # a view's picture: wide enough to fill a canopy from the seats
VIEW_AHEAD_M = 12.0              # how far beyond the cabin it stands
VIEW_EMIT = 30.0                 # the picture's own light


def view_id(words: str) -> str:
    import hashlib
    return "backdrop_view_" + hashlib.sha1(" ".join(re.findall(r"[a-z0-9]+", words.lower())).encode()).hexdigest()[:6]


def view_spec(words: str) -> dict:
    """The source spec of a view's backdrop (models/backdrop_view): one picture of what lies outside, its own light."""
    w, h = VIEW_SIZE_M
    return {"id": view_id(words), "class": "prop", "tier": "background", "texture_px": 2048, "placement": "floor",
            "description": f"Backdrop for the view outside a place: {words}. One flat picture, {w:g} x {h:g} m, giving "
                           "its own light. Front -Y; origin at the middle of the bottom edge.",
            "tags": ["backdrop", "view", "generated-on-request"], "size_m": [w, 0.02, h], "size_tolerance": 0.05,
            "source": "scripted", "backdrop": {"w": w, "h": h, "emit": VIEW_EMIT}, "view_words": words,
            "licence": "CC0 (original script; picture drawn by the local image model)",
            "cameras": [{"name": "front", "position": [0.0, -w * 1.2, h / 2], "target": [0.0, 0.0, h / 2], "focal": 28}]}


# a floor as a concept picture's words name it -> the surface it is built with (its colour is the picture's own)
FLOOR_OF = {
    "stone|flag|slab|cobble|paving|paved|rock": {"preset": "worn_concrete", "panel_m": [0.7, 0.55, 0], "joint_m": 0.025,
                                                  "joint_darken": 0.45, "variation": 0.12, "grime": 0.4,
                                                  "roughness": [0.7, 0.95]},
    "earth|dirt|soil|mud|clay|sand": {"preset": "worn_concrete", "panel_m": [0, 0, 0], "variation": 0.15, "grime": 0.5},
}
FACE_M = 3.0                     # a wall face's panel: this wide and this high


def face_spec(words: str) -> dict:
    """The source spec of a wall's face (models/backdrop_view, no light of its own): the place's own wall surface,
    drawn flat from the words its concept picture's walls were read into."""
    import hashlib
    fid = "wall_face_" + hashlib.sha1(" ".join(re.findall(r"[a-z0-9]+", words.lower())).encode()).hexdigest()[:6]
    return {"id": fid, "class": "prop", "tier": "background", "texture_px": 2048, "placement": "floor",
            "description": f"The face of a wall, one flat picture {FACE_M:g} x {FACE_M:g} m: {words} Front -Y; origin "
                           "at the middle of the bottom edge.",
            "tags": ["wall", "face", "generated-on-request"], "size_m": [FACE_M, 0.02, FACE_M], "size_tolerance": 0.05,
            "source": "scripted", "backdrop": {"w": FACE_M, "h": FACE_M, "emit": 0.0}, "wall_words": words,
            "licence": "CC0 (original script; picture drawn by the local image model)",
            "cameras": [{"name": "front", "position": [0.0, -FACE_M * 1.6, FACE_M / 2], "target": [0.0, 0.0, FACE_M / 2],
                         "focal": 28}]}


FACE_PIC_LEAST_M2 = 1.0         # a face's own picture (img3d/concept_depth.py room_faces) smaller than this is not used
FACE_PIC_OFF_M = 0.04           # a wall's picture hangs this far inside its wall: before the tiles (0.015 m)
FACE_PIC_ROOM_TOL = 0.02        # ... and only in a room of the size it was measured in (this share either way)
FACE_PIC_END_M = 0.06           # a wall's picture stops this short of each corner (the next wall's picture stands there)
FACE_PIC_FLOOR_Z = -0.015       # the floor's picture lies with its underside this low: its face 5 mm over the slab
FACE_PIC_CEIL_IN_M = 0.045      # the ceiling's picture: this short of every wall (clear of the walls' pictures) and
FACE_PIC_CEIL_UNDER_M = 0.005   # ... its face this far under the ceiling
FACE_PIC_RULE = "whole-2"       # (how the pictures are made: concept_depth.whole_faces; a new rule is a new panel.
#                                  2: the panel's picture over its whole texture, "keep_uvs")
FLATS = ("floor", "ceiling")
SHELL_DRESSING = ("dado", "trim", "plates", "columns")   # what sets/layout.py build_wall puts on a wall's inner face


def face_pictures(spec: dict) -> list:
    """The room's walls, floor and ceiling as its concept picture shows them (img3d/concept_depth.py room_faces,
    carried in the spec's "_concept" "faces"), each made whole (concept_depth.whole_faces: a seen wall carried along
    its unseen run by its own rhythm, else mirrored; the wall the picture never sees continued from its neighbours
    round the corners; the floor and the ceiling carried across and along) -> [(panel spec, {"face", "room_m"})].

    Once the picture sees any wall at least FACE_PIC_LEAST_M2, all four walls get one; the floor and the ceiling
    one each when the picture sees them that much, and the ceiling never under an open roof (the spec's "_roof":
    its trusses and boards are built, and the picture's roof plane cut across them would hide them). A panel is
    the whole face less FACE_PIC_END_M at each corner; the floor's and the ceiling's lie flat
    (places/generate.py make_face_picture). Its id is its pictures', its tile's and the rule's: anything new is a
    new panel."""
    import hashlib
    con = spec.get("_concept") or {}
    words = ((con.get("bare") or {}).get("walls") or {}).get("words")
    tile = face_spec(words)["id"] if words else ""
    floor_col = ((con.get("bare") or {}).get("floor") or {}).get("colour")

    def area(f):
        return abs(f["u"][2] - f["u"][1]) * abs(f["v"][2] - f["v"][1])
    recs = [f for f in con.get("faces") or [] if (f.get("face") in NORMAL or f.get("face") in FLATS)
            and f.get("file") and Path(f["file"]).exists() and f.get("room_m") and area(f) >= FACE_PIC_LEAST_M2]
    if not recs:
        return []
    rm = [float(v) for v in recs[0]["room_m"]]
    W, D, H = rm
    seen = {f["face"] for f in recs}
    names = [n for n in ("north", "east", "south", "west")] if seen & set(NORMAL) else []
    names += [n for n in FLATS if n in seen and not (n == "ceiling" and spec.get("_roof") == "rafters")]
    h_ = hashlib.sha1((FACE_PIC_RULE + tile + json.dumps(rm)).encode())
    for f in sorted(recs, key=lambda f: f["face"]):
        h_.update(f["face"].encode() + Path(f["file"]).read_bytes())
    dg = h_.hexdigest()
    srcs = [{k: f[k] for k in ("face", "u", "v", "px_per_m", "file") if k in f} for f in recs]
    got = []
    for name in names:
        flat = name in FLATS
        if flat:
            ins = 0.005 if name == "floor" else FACE_PIC_CEIL_IN_M
            w, h, iu, iv = W - 2 * ins, D - 2 * ins, ins, ins
        else:
            w, h, iu, iv = (W if name in ("north", "south") else D) - 2 * FACE_PIC_END_M, H, FACE_PIC_END_M, 0.0
        pid = f"{name if flat else 'wall'}_face_" + hashlib.sha1((dg + name).encode()).hexdigest()[:6]
        what = f"the {name} wall" if not flat else f"the {name}"
        sp = {"id": pid, "class": "prop", "tier": "background", "texture_px": 2048, "placement": "floor",
              "description": f"The face of {'a floor' if name == 'floor' else 'a ceiling' if flat else 'a wall'}, one "
                             f"flat picture {w:.2f} x {h:.2f} m: {what} of a room as its own picture shows it. " +
                             ("Lying flat, the picture's top toward +Y; origin at the middle of its underside." if flat
                              else "Front -Y; origin at the middle of the bottom edge."),
              "tags": [name if flat else "wall", "face", "generated-on-request"],
              "size_m": [round(w, 3), round(h, 3), 0.02] if flat else [round(w, 3), 0.02, round(h, 3)],
              "size_tolerance": 0.05, "source": "scripted", "backdrop": {"w": round(w, 3), "h": round(h, 3), "emit": 0.0},
              "face_whole": {"face": name, "room_m": rm, "faces": srcs, "inset_m": [round(iu, 3), round(iv, 3)]},
              "face_fill": "" if flat else tile, "face_colour": floor_col if name == "floor" else None,
              "face_flat": flat,
              # (the picture laid over the whole texture by the panel's own UVs, period_kit.picture_uvs: the
              # harness's unwrap gave a 21.6 x 8 m wall 38 texels of height and it showed as a smear, 11-20)
              "keep_uvs": True,
              "licence": "CC0 (original script; picture from the place's own concept picture)",
              "cameras": [{"name": "front", "position": [0.0, -max(w, h) * 0.4, max(w, h) * 1.3], "target": [0.0, 0.0, 0.0],
                           "focal": 28}] if flat else
                         [{"name": "front", "position": [0.0, -max(w, h) * 1.6, h / 2], "target": [0.0, 0.0, h / 2],
                           "focal": 28}]}
        got.append((sp, {"face": name, "room_m": rm}))
    return got


def wanted_openings(lay: dict, spec: dict) -> list:
    """The layout's openings the story itself asks for: on a wall it states, or named by the plan's places (by its id,
    or a phrase naming its kind). The rest (the room kind's own door, a window the picture shows elsewhere, given a
    wall by the layout) are the set's guesses."""
    np_ = spec.get("named_places") or {}
    said = " ".join(str(k).lower() for k in np_)
    vals = {str(v) for v in np_.values()}
    return [o for o in lay.get("openings") or []
            if o.get("stated") or str(o.get("id")) in vals or str(o.get("name")) in vals
            or re.search(rf"\b{re.escape(str(o.get('kind') or '-'))}s?\b", said)]


def wall_pictures(out: dict, spec: dict, library, lay: dict | None = None) -> dict:
    """The room's own pictures (face_pictures) hung: each wall's over the whole wall, FACE_PIC_OFF_M inside it; the
    floor's on the floor, the ceiling's under a flat ceiling -> {wall: [(from, to along the wall, z from, z to)]}
    that they cover, for the tiles to leave. out["room_faces"]: what each face got, and why.

    A wall with an opening the story asks for (wanted_openings) takes no picture: a panel cannot be cut round it, and
    the door must be seen; its tiles leave the opening as before. Over every other opening the picture hangs (the
    picture's own walls show its windows and doors: a bright square of the period's window cut into its pattern, on
    a wall the picture never sees, was the set's guess against its picture), its daylight kept, its drapes taken
    down. A room built to another size than the picture was measured at takes none (its pictures would not meet its
    corners). A wall that carries its picture is built bare behind it (SHELL_DRESSING off, no openings of its own):
    nothing the shell builds stands proud of the panel."""
    import config as C
    W, D, H = out["size_m"]
    hung, why = {}, {}
    lay = lay or {}
    wanted = {o.get("wall") for o in wanted_openings(lay, spec)}
    roof = any(s.get("kind") == "trusses" for s in out.get("structure") or [])
    ceil = next((s for s in out.get("structure") or [] if s.get("kind") == "ceiling"), None)
    for fs, f in face_pictures(spec):
        side = f["face"]
        rm = f.get("room_m")
        if rm and (abs(rm[0] - W) > FACE_PIC_ROOM_TOL * W or abs(rm[1] - D) > FACE_PIC_ROOM_TOL * D
                   or abs(rm[2] - H) > FACE_PIC_ROOM_TOL * H):
            why[side] = "the room is built to another size than its picture was measured at"
            continue
        if side == "ceiling" and (roof or not ceil or abs(float(ceil.get("height_m") or 0) - H) > 0.05):
            why[side] = "an open roof: its own timbers and boards stand for it"
            continue
        if side in wanted:
            why[side] = "an opening the story asks for is on it: the tiles, left off round it"
            continue
        out.setdefault("face_pictures", []).append(fs)
        if not (Path(library or C.LIBRARY) / "prop" / fs["id"] / "asset.json").exists():
            why[side] = "its panel is not made yet"
            continue
        why[side] = "its picture, over the whole wall" if side in NORMAL else "its picture, laid over it whole"
        if side == "floor":
            out["fixtures"].append({"asset": fs["id"], "name": "floor_face_picture", "surface": True,
                                    "position": [0.0, 0.0, FACE_PIC_FLOOR_Z], "facing": [0.0, -1.0]})
            continue
        if side == "ceiling":
            out["fixtures"].append({"asset": fs["id"], "name": "ceiling_face_picture", "hang": True, "surface": True,
                                    "position": [0.0, 0.0, round(H - FACE_PIC_CEIL_UNDER_M - 0.02, 3)],
                                    "facing": [0.0, -1.0]})
            continue
        n = NORMAL[side]
        pos = [0.0, -n[1] * (D / 2 - FACE_PIC_OFF_M)] if side in ("north", "south") else [-n[0] * (W / 2 - FACE_PIC_OFF_M), 0.0]
        out["fixtures"].append({"asset": fs["id"], "name": f"wall_face_{side}_picture", "hang": True, "surface": True,
                                "position": [round(pos[0], 3), round(pos[1], 3), 0.0], "facing": [n[0], n[1]]})
        L_ = W if side in ("north", "south") else D
        hung.setdefault(side, []).append((-L_ / 2, L_ / 2, 0.0, H))
        # (the shell's dressing and what it builds in its openings stood up to 0.14 m out of the wall, the panel
        # 0.04: a white rail ran through the picture round a whole room and an oak door showed through it, 11-20)
        for w in out.get("structure") or []:
            if w.get("kind") == "wall" and w.get("side") == side:
                for k in SHELL_DRESSING:
                    w.pop(k, None)
                if w.get("openings"):
                    w["openings"] = []
        for o in lay.get("openings") or []:            # (a window under the picture: no drapes before a bare wall)
            if o.get("wall") == side and o.get("kind") == "window" and o.get("point"):
                out["fixtures"] = [x for x in out["fixtures"] if not (str(x.get("name") or "").startswith("drapes")
                                   and math.dist(x["position"][:2], o["point"][:2]) < 0.4)]
    if spec.get("_roof") == "rafters" and "ceiling" not in why and any(
            f.get("face") == "ceiling" for f in (spec.get("_concept") or {}).get("faces") or []):
        why["ceiling"] = "an open roof: its own timbers and boards stand for it"
    if why:
        out["room_faces"] = why
    return hung


def wall_faces(out: dict, lay: dict, spec: dict, library) -> None:
    """The room's walls wear the concept's own wall: its face panels side by side along every wall, a hand's
    breadth inside it, left off where a door, window or fireplace stands (there the period's wall shows). Where
    the room has its concept picture's walls (wall_pictures: every wall, made whole from what the picture sees), that
    picture covers the wall and it takes no tiles; the floor and a flat ceiling take theirs too."""
    import config as C
    if not any(w.get("kind") == "wall" for w in out.get("structure") or []):
        return
    pics = wall_pictures(out, spec, library, lay)
    words = (((spec.get("_concept") or {}).get("bare") or {}).get("walls") or {}).get("words")
    if not words:
        return
    fs = face_spec(words)
    out["face"] = fs
    if not (Path(library or C.LIBRARY) / "prop" / fs["id"] / "asset.json").exists():
        return
    W, D, H = out["size_m"]
    gaps = {}
    for o in lay.get("openings") or []:
        if o.get("wall") and o.get("point"):
            gaps.setdefault(o["wall"], []).append((o["point"], float(o.get("width_m") or 1.2)))
    for side, n in NORMAL.items():
        L_ = W if side in ("north", "south") else D
        cols = max(1, math.ceil(L_ / FACE_M))
        for i in range(cols):
            t = (i + 0.5) * L_ / cols - L_ / 2                       # along the wall
            if side in ("north", "south"):
                pos = [t, -n[1] * (D / 2 - 0.015)]
            else:
                pos = [-n[0] * (W / 2 - 0.015), t]
            if any(math.dist(pos, g[0][:2]) < FACE_M / 2 + g[1] / 2 for g in gaps.get(side, [])):
                continue
            for r in range(max(1, math.ceil(H / FACE_M))):
                if any(p[0] - 0.05 <= t - L_ / cols / 2 and t + L_ / cols / 2 <= p[1] + 0.05 and p[2] - 0.05 <= r * FACE_M
                       and min(H, (r + 1) * FACE_M) <= p[3] + 0.05 for p in pics.get(side, [])):
                    continue                                         # (the wall's own picture covers it whole)
                out["fixtures"].append({"asset": fs["id"], "name": f"wall_face_{side}_{i}_{r}", "hang": True,
                                        "surface": True, "position": [round(pos[0], 3), round(pos[1], 3), r * FACE_M],
                                        "facing": [n[0], n[1]]})


def cabin_stage(out: dict, spec: dict, library) -> None:
    """A cabin with something outside it is filmed in the open, not in a room: no stage walls, ceiling or floor (they
    were all the canopy showed), the view's backdrop standing beyond its nose, and its light coming from there:
    a soft key through the canopy in the view's own colour, and the glow of its instruments on the people in it."""
    import config as C
    lib = Path(library or C.LIBRARY)
    cab = next((f for f in out["fixtures"] + out["props"] if (f.get("name") or "").startswith("vehicle_cabin")), None)
    words = spec.get("outside")
    if not cab or not words:
        return
    rec = json.loads((lib / "prop" / cab["asset"] / "asset.json").read_text())
    f = [float(v) for v in cab.get("facing", [0, -1])]     # the builder turns the piece's own front onto its facing
    x, y = cab["position"][:2]
    ln, ht = float(rec["size_m"][1]), float(rec["size_m"][2])
    vid = view_id(words)
    out["structure"] = []
    # a backdrop for each thing the story sees outside (place_spec's views: the director's account, shot by shot),
    # one behind the other beyond the nose; a still shows its own shot's (scenes/ue/scene_job.py hides the rest).
    # With no account, the one general view.
    per_shot = {k: v for k, v in (spec.get("_views") or {}).items() if str(v).strip()}
    each = list(dict.fromkeys(per_shot.values())) or [words]
    names = {}
    for n, vw in enumerate(each):
        if not (lib / "prop" / view_id(vw) / "asset.json").exists():
            continue
        d = ln / 2 + VIEW_AHEAD_M + 0.5 * n
        names[vw] = "outside_view" if not names else f"outside_view_{n}"
        out["fixtures"].append({"asset": view_id(vw), "name": names[vw], "outside": True, "view_words": vw,
                                "position": [round(x + f[0] * d, 3), round(y + f[1] * d, 3),
                                             round(ht / 2 - VIEW_SIZE_M[1] / 2, 3)],
                                "facing": [round(-f[0], 4), round(-f[1], 4)]})
    out["views"] = {"by_shot": {k: names[v] for k, v in per_shot.items() if v in names},
                    "words": {nm: vw for vw, nm in names.items()}, "ahead": [round(f[0], 4), round(f[1], 4)],
                    "beyond_m": VIEW_AHEAD_M + 2.0,   # (a still hangs its view at least this far beyond what it frames)
                    "width_m": VIEW_SIZE_M[0]}
    # (a made cabin is a closed shell: a light outside its nose lit nobody, so the view's light is set inside it,
    # ahead of and above the seats, without shadows)
    # (the lights were set for a cabin 4.75 m high: nearer the people in a lower one, they are that much weaker)
    dim = min(1.0, ht / 4.75)
    key = {"type": "rect", "size_m": [1.2, 0.6], "lumens": round(4200 * dim), "kelvin": 5200, "radius_m": 8, "shadows": False,
           "position": [round(x, 3), round(y, 3), round(ht * 0.72, 3)],
           "toward": [round(x - f[0] * ln * 0.25, 3), round(y - f[1] * ln * 0.25, 3), 1.1]}
    pic = lib / "_refs" / vid / "picture.png"
    if pic.exists():                              # the key takes the view's own colour (its brightest tenth)
        from PIL import Image
        px = sorted(Image.open(pic).convert("RGB").resize((64, 32)).getdata(), key=sum)[-205:]
        m = [sum(c[i] for c in px) / len(px) for i in range(3)]
        k = 255.0 / max(max(m), 1.0)
        key.pop("kelvin")
        key["color"] = "#%02x%02x%02x" % tuple(int(min(255, c * k)) for c in m)
    glow = {"type": "point", "lumens": round(420 * dim), "kelvin": 6500, "radius_m": 3, "source_radius_m": 0.15, "shadows": False,
            "position": [round(x - f[0] * ln * 0.08, 3), round(y - f[1] * ln * 0.08, 3), 0.95]}
    out["lights"] = [{"type": "sky", "intensity": 0.05, "atmosphere": False}, key, glow]
    # (what is outside is said shot by shot, by which way the camera looks: redraw.setting_words)
    out["surfaces_words"] = "The light comes in from outside through the canopy, and the instruments glow."
    out["view"] = view_spec(words)


def with_beds(spec: dict) -> dict:
    """Every place of the plan where someone lies has a bed. A lying phrase that lands on a piece nobody can lie on
    (an alcove written as its curtain) gets a bed of its own beside that piece, the phrase moved onto it, and the
    room the next size up for it (grandfather was laid in the family's one bunk, three and four to a bed)."""
    if spec.get("kind") == "outdoors":   # (in the open, whoever lies down lies on the ground)
        return spec
    K = json.loads((HERE.parent / "places" / "piece_kinds.json").read_text())["kinds"]
    kind = {p["id"]: p["kind"] for p in spec.get("pieces") or []}
    named = spec.get("named_places") or {}
    lie = lambda pid: (K.get(kind.get(pid)) or {}).get("needs") == "lie"       # noqa: E731
    need, move = {}, {}
    for ph in spec.get("_lying_phrases") or []:
        at = named.get(ph)
        if at in kind and not lie(at):
            # the spec's own bed for that place, when it wrote one (the phrase among a bed's own), else a new bed
            own = next((p["id"] for p in spec["pieces"] if lie(p["id"]) and ph in (p.get("phrases") or [])), None)
            if not own:
                own = next((named[q] for q in named if named[q] != at and lie(named[q])
                            and any(q in (p.get("phrases") or []) and ph in (p.get("phrases") or [])
                                    for p in spec["pieces"] if p["id"] == at)), None)
            if own:
                move[ph] = own
            else:
                need.setdefault(at, []).append(ph)
    if not need and not move:
        return spec
    sp = json.loads(json.dumps(spec))
    sp["named_places"].update(move)
    if not need:
        return sp
    look = next((p.get("look") for p in sp["pieces"] if (K.get(p["kind"]) or {}).get("needs") == "lie"), "")
    for n, (at, phs) in enumerate(need.items()):
        bid = f"b{n + 1}"
        sp["pieces"].append({"id": bid, "kind": "bed", "look": look, "against": "wall", "phrases": phs})
        sp.setdefault("relations", []).append({"a": bid, "rel": "beside", "b": at})
        for ph in phs:
            sp["named_places"][ph] = bid
    sizes = json.loads((HERE.parent / "scenes" / "place_kinds.json").read_text())["SIZES"]
    if sp.get("size") in sizes[:-1]:
        sp["size"] = sizes[sizes.index(sp["size"]) + 1]
    return sp


CROWD_M2 = 20.0                  # floor per bystander: a crowd is a few figures far off, never a full room
CROWD_MAX = 6
CROWD_MANY_M2 = 4.0              # ... but a place the story has full of people gets a figure to this much floor
CROWD_MANY_MAX = 24              # (the keys' pictures keep to the engine's frame behind the people: a crowd that is
#                                  not standing in the set is not in the picture, whatever the words say, 11-26)


CROWD_LOOKS = ("one of them", "another of them, unlike the first", "a woman among them", "an older one among them")


def crowd_line(spec: dict) -> str:
    """The place's unnamed people in words: those the story's passage has there (the spec's "crowd") and those the
    director's set sheet adds, each group once. (A ball's sheet named its musicians and servants and left out the
    guests: the room was drawn all but empty, 11-26.)"""
    if spec.get("_crowd_size") == "none":
        # (the story has nobody there but the people it names, place_spec.crowd_size: the set sheet's own crowd line
        # is then those people said again. A hillside with "two men in coarse brown wool, two white-robed men
        # beside them", the scene's own cast, was built with six strangers standing on it and its keys were told
        # to draw them behind the cast, 12-27)
        return ""
    out = []
    for src in (spec.get("_crowd_who"), spec.get("crowd"), spec.get("_director_crowd")):
        for t in re.split(r";", str(src or "")):
            t = t.strip().rstrip(".")
            if t and t.lower() not in [o.lower() for o in out]:
                out.append(t)
    return "; ".join(out)


def with_crowd(spec: dict) -> dict:
    """The director's crowd of the place as a few standing figures: made like any piece (drawn from the crowd's own
    words, shaped, stood on the free floor), with no rig and no likeness to keep. Nobody of the cast is among them;
    the keys' pictures fill the rest of the crowd in behind (redraw.py)."""
    # (the director's own line for the place's crowd says who they are and what they wear; each of its groups one term)
    terms = [t.strip().rstrip(".") for t in re.split(r",| and |;", crowd_line(spec)) if len(t.strip()) > 3]
    rk = L.load_data()["room_kinds"]
    size = (rk.get(spec.get("kind")) or {}).get("sizes_m", {}).get(spec.get("size"))
    # (the room as its picture was measured, where it was: a hall "large" by its kind's table was 20 m2, by its
    # picture 92)
    seen = spec.get("_room_m")
    if isinstance(seen, (list, tuple)) and len(seen) >= 2 and seen[0] * seen[1] > 0:
        size = seen
    full = spec.get("_crowd_size") == "many"            # a place the story has full of people (place_spec.crowd_size)
    n = min(CROWD_MANY_MAX if full else CROWD_MAX, int((size[0] * size[1]) // (CROWD_MANY_M2 if full else CROWD_M2))) \
        if terms and size else 0
    if full and n:
        # (a place full of people is full with its story's own people counted: a ship's cabin of 20 m2, "full" of
        # its crew, was given five figures beside the five of the crew the story names there, ten people in a
        # room for five; one figure, drawn a naval officer in a peaked cap, stood in the front of its keys, 12-15)
        n = max(0, n - int(spec.get("_cast_n") or 0))
    if not n:
        return spec
    sp = json.loads(json.dumps(spec))
    period = str(sp.get("period_words") or sp.get("period") or "").replace("_", " ")
    lead = bool(str(spec.get("_crowd_who") or "").strip()) and len(terms) > 1
    seen_of = {}
    for i in range(n):
        # (the story's own people of the place, its first term, are two in three of a crowd; those the set sheet
        # adds share the rest: of a ball's figures a third were guests and two thirds its musicians and servants)
        t = terms[0] if lead and i % 3 != 2 else terms[1 + (i // 3) % (len(terms) - 1)] if lead else terms[i % len(terms)]
        k = seen_of[t] = seen_of.get(t, -1) + 1
        # (a few looks of each group; a fuller crowd stands the same figures again elsewhere on the floor)
        who = CROWD_LOOKS[k % (len(CROWD_LOOKS) if lead and t == terms[0] else 2)]
        sp.setdefault("pieces", []).append({
            # (half of a full place's figures stand round its walls, half about the floor)
            "id": f"x{i + 1}", "kind": "bystander", "against": "wall" if full and i % 2 == 0 else "free", "phrases": [],
            "look": f"{t[0].lower() + t[1:]} ({period}), {who}: a single person standing at ease, the whole figure "
                    "from head to feet"})
    return sp


WORLD_SUN_LUX = 120.0            # the key light of a place in the open at a bright sky (scaled by the sky's own
#                                  brightness): measured against the land's own light (img3d/shell_one.py WORLD_EMIT)
WORLD_SKY = 1.0                  # the sky light: it captures the land and the sky dome, so the people take their light


def kelvin_of(hex_colour: str) -> int:
    """A light's colour temperature from its colour (bluer is higher), 2500 to 12000 K."""
    r, g, b = (int(hex_colour.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return int(min(12000, max(2500, round(6500 * (max(b, 1) / max(r, 1)) ** 1.2, -2))))


def full_lux(ev100: float) -> float:
    """The light (lux) that shows a mid grey (0.18) as a mid grey at an exposure: pi x 0.125 x 2^EV100 / 0.18 (the
    camera's own light is sized by the same measure, scenes/ue/scene_job.py camera_fill)."""
    return math.pi * 0.125 * 2.0 ** float(ev100) / 0.18


def world_stage(out: dict, spec: dict, library) -> dict:
    """A place in the open (with_concept: outdoors): no structure; the place's world (its terrain piece, made from
    its panorama) set so the point under the panorama's eye is the set's origin, the ground people stand on at
    z 0; lit by the world's own land and sky (a sky light that captures them) and a key from where the picture's
    light comes (the brightest of its sky), in that light's colour. -> what was done, for the report."""
    import config as C
    lib = Path(library or C.LIBRARY)
    t = next((p for p in spec.get("pieces") or [] if p.get("kind") == "terrain"), None)
    out["structure"] = []
    out["interior"] = False
    out["tags"] = ["outdoors"]
    if spec.get("_picture_dir"):
        # the place is built from one picture of it (with_concept): which way that picture looks, and whether the
        # world round the set is a true panorama, good from every side ("all_round": no route makes one yet). The
        # cameras look into the picture's side unless it is (scenes/speakers.py picture_side)
        out["picture_dir"] = list(spec["_picture_dir"])
        out["all_round"] = False
    if not t:
        return {"world": None, "why": "no terrain piece"}
    aid = P.generation_request(t)["asset_id"]
    rp = lib / "prop" / aid / "asset.json"
    if not rp.exists():
        return {"world": None, "why": f"the place's world {aid} is not made"}
    w = json.loads(rp.read_text()).get("world") or {}
    # (the set's middle is the point under the panorama's eye, where its real ground shows the picture's own ground
    # best; a part of the land the plan names is drawn a few steps from there)
    st = w.get("stand_m") or [0.0, 0.0, 0.0]
    out["fixtures"].insert(0, {"asset": aid, "name": "world", "position": [round(-st[0], 3), round(-st[1], 3),
                                                                           round(-st[2], 3)], "facing": [0.0, -1.0],
                               "outside": True, "surface": True, "world": True})
    land_said = []
    for ln in [p for p in spec.get("pieces") or [] if p.get("scenery") and p.get("at_xy")]:
        # the picture's own land, where the picture has it, its ground just under the real ground
        la = P.generation_request(ln)["asset_id"]
        land_said.append(la if (lib / "prop" / la / "asset.json").exists() else f"{la} is not made")
        if (lib / "prop" / la / "asset.json").exists():
            out["fixtures"].insert(1, {"asset": la, "name": ln["id"], "facing": [0.0, -1.0], "outside": True,
                                       "position": [ln["at_xy"][0], ln["at_xy"][1], -float(ln.get("under_m") or 0.0)],
                                       "world": True})
            if ln.get("high"):
                out["high_land"] = ln["high"]
    # (a world whose sky shows no light still has one, from OPEN_SUN_TOWARD: said in the set's "world" "sun_from")
    sun = w.get("sun") or {"dir": list(OPEN_SUN_TOWARD), "level": OPEN_SUN_LEVEL}
    lights = [{"type": "sky", "intensity": round(WORLD_SKY * (NIGHT_SKY * 2 if spec.get("_time") in DARK_TIMES else 1.0), 4),
               "atmosphere": False}]
    tod = spec.get("_time")
    # the place's own time of day (the picture it was made from is drawn by day whatever the story says): at
    # night its one light from the sky is the moon's, low and cold; at dusk a low sun; neither under its share
    # (OPEN_KEY_LEAST) of the light the set's own exposure needs
    k_ = NIGHT_SUN if tod in DARK_TIMES else DUSK_SUN if tod == "dusk" else 1.0
    least = OPEN_KEY_LEAST.get(tod, 0.0) * full_lux(out.get("exposure_ev100") or 5.0)
    lights.insert(0, {"type": "sun", "toward_sun": [sun["dir"][0], sun["dir"][1], max(0.15, sun["dir"][2])],
                      "lux": round(max(least, k_ * WORLD_SUN_LUX * max(0.08, min(1.0, 2.0 * float(sun.get("level") or OPEN_SUN_LEVEL)))), 1),
                      "kelvin": NIGHT_KELVIN if tod in DARK_TIMES else kelvin_of(sun.get("color") or "#ffffff"),
                      "volumetric": 0.0})
    out["lights"] = lights
    # what the redraw is told of the place: the open land and what stands on it, its ground, sky and light (a
    # room's "walls" and "ceiling" are not said of it)
    held = str(out.get("words") or "").partition(": ")[2].strip().rstrip(".")
    if t.get("land_words"):
        when = {"night": " at night under a dark sky", "dusk": " at dusk, the light low"}.get(tod, "")
        out["words"] = f"In the open air{when}, {t['land_words']}" + (f"; standing there: {held}" if held else "") + "."
    if t.get("surface_words"):
        sw = str(t["surface_words"])
        out["surfaces_words"] = sw[0].upper() + sw[1:] + "."
    out["world"] = {"asset": aid, "flat_r_m": w.get("flat_r_m"), "sun": sun, "spot": t.get("spot"),
                    "sun_from": "its sky" if w.get("sun") else "no light in its sky: the set's own",
                    "at_spot": bool(w.get("spot_m")), "ground_map": bool(w.get("ground_map")),
                    "water_region": w.get("water_region"),
                    **({"ground": w["ground"]} if w.get("ground") else {})}     # ("water": all its flat ground is)
    if (w.get("water") or {}).get("runs"):
        # the map's water (set frame: the world is set with the point under its eye at the origin): nobody is stood
        # in it unless the plan's place is in the water (scenes/from_plan.py)
        out["water"] = w["water"]
    out["validation"] = {"figures": [{"position": [0.0, 0.0], "facing": [0, -1]}]}
    return {"world": aid, "why": "placed", "land": land_said}


# The things of a solid world are real props again (user, 11-30: the first all-solid stable was a room of boxes).
# A world's plan lays the place out; each thing in it that stands by the people is then MADE, drawn and shaped as
# the place's own pieces are (places/pieces.py), and stands where the plan has it. Until its model is in the
# library its plain solid stands for it, and a build makes only a few new ones: a set gains detail build by build
# and is usable at every one.
PROP_KINDS = ("block", "barrel", "bench", "table", "jars", "cart", "stack", "sheaf", "beast", "building", "tree")
# (a single tree by the stage is a thing like any other there: left the plan's stand-in, a few smooth green balls on
# a trunk, it stood so among the things made from the drawing, and was painted so in the keys, 12-27. A wood, an
# orchard, "trees", far off and many, stays the plan's)
# ... a building only where the place's drawing shows it: made from its own picture cut from the drawing, or kept the
# plan's plain walls and roof (12-13: two drawn stone huts stood pink boxes)
DRAWN_ONLY_KINDS = ("building",)
# what a place in the open's drawing was measured to show is made to order from its own cut of the drawing, of these
# kinds (a solid with a footprint and a height), however far off it stands: which of a place's things are built in
# full is its director's choice (scenes/world_drawn.py CHOICE_ASK; "_box" is given to those alone), and they are made
# before anything else, the most important first, over and above the PROPS_NEW other new things of a build
MADE_KINDS = ("building", "block", "steps", "arcade", "tent")


PART_SAME = 0.5             # a piece's box and a part's box this alike (overlap over union) are one thing


def parts_of_made(pieces: list, boxes: dict | None, named: dict | None = None) -> tuple:
    """(the pieces, the named places) without the pieces that are parts of a structure made to order from the
    drawing: a piece whose own box in the drawing is the box of a part the drawing's measure found flat on that
    structure ("_part_boxes": a doorway, a window; scenes/world_drawn.py fit) is in the structure's model already,
    and is not made a second time; a place named for it is the structure's. A temple's doors, a piece of the story,
    were drawn in its front wall: the temple was made whole from its cut, doors and all, and the doors were made
    again, 6 m high, and stood in the street (12-27). What only stands before the structure in the picture is no
    part of it: taken by its box lying inside the structure's, two donkeys before a building were left out."""
    made = [(q["id"], q["_part_boxes"]) for q in pieces if q.get("_drawn_at") and q.get("_part_boxes") and q.get("source")]
    if not made or not boxes:
        return pieces, named

    def same(a, b):
        i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
        return i / u if u > 0 else 0.0
    of = {}
    for p in pieces:
        b = (boxes or {}).get(p.get("id"))
        if p.get("_drawn_at") or p.get("kind") in ("bystander", "terrain") or not (isinstance(b, list) and len(b) == 4):
            continue
        host = next((mid for mid, pbs in made if any(len(q) == 4 and same(b, q) >= PART_SAME for q in pbs)), None)
        if host:
            of[p["id"]] = host
    if not of:
        return pieces, named
    print("part of a made structure, in its model already, not made again: "
          + ", ".join(f"{k} (of {v})" for k, v in sorted(of.items())), file=sys.stderr)
    return ([p for p in pieces if p.get("id") not in of],
            {ph: of.get(v, v) for ph, v in named.items()} if isinstance(named, dict) else named)


def made_to_order(p: dict) -> bool:
    """Is this part of a world one its drawing was measured to show, to be made from its own cut of the drawing?"""
    b = p.get("_box")
    return p.get("kind") in MADE_KINDS and isinstance(b, list) and len(b) == 4
PROP_NEAR_M = 6.0                # ... those within this of the stage's edge (what is far stays a solid)
PROP_STAGE_SHARE = 0.5           # in the open, a part longer than this share of the stage's shorter side stays a solid
PROP_LEAST_M = (0.4, 0.25)       # ... at least this long, and this high (a mat on the floor is no prop)
PROPS_NEW = 6                    # how many props not yet in the library one build asks for, the nearest first
PROP_WORDS = {"stack": "a heap of {name}", "beast": "{name}, a living animal{lying}", "jars": "{name}, standing together"}


def _prop_size(p: dict) -> list:
    k = p.get("kind")
    if isinstance(p.get("size_m"), list) and len(p["size_m"]) == 3:
        return [float(v) for v in p["size_m"]]
    h = float(p.get("height_m") or {"barrel": 0.9, "stack": 1.6, "sheaf": 1.4, "beast": 1.3, "jars": 0.8}.get(k, 1.0))
    d = float(p.get("diameter_m") or {"barrel": 0.6, "stack": 2.0, "sheaf": h * 0.7, "beast": h * 1.5, "jars": h * 1.2}.get(k, h))
    return [d, d if k != "beast" else h * 0.5, h]


WALL_THIN_M = 0.7                 # a block this thin across ...
WALL_LONG_M = 2.0                 # ... and this long is a wall (or a fence run, a ledge): never a prop
WALL_WORDS = re.compile(r"\b(wall|walls|fence|fencing|railing|parapet|ledge|enclosure side)\b")


def wall_shaped(p: dict, sz: list) -> bool:
    """A world part that is a wall: named one, or a block long and thin across."""
    if WALL_WORDS.search(str(p.get("name") or "").replace("_", " ").lower()):
        return True
    a, b = sorted(sz[:2])
    return p.get("kind") == "block" and a <= WALL_THIN_M and b >= WALL_LONG_M


def own_parts(sp: dict, plan: dict) -> dict:
    """The plan less the parts that are a place piece's own (the pen's "animal_pen_west_wall" when the place's
    landmark is the animal pen): the piece's model has them; drawn again beside it, the pen stood inside four more
    walls, 12-01. A part is the piece's when its name begins with the piece's own name (its look before the first
    comma)."""
    heads = set()
    for pc in sp.get("pieces") or []:
        h = re.sub(r"[^a-z0-9 ]", " ", str(pc.get("look") or "").split(",")[0].lower()).split()
        if 1 <= len(h) <= 4 and pc.get("kind") not in ("work_piece", "terrain"):
            heads.add(" ".join(h))
    keep = []
    for p in plan.get("parts") or []:
        n = " ".join(re.sub(r"[^a-z0-9 ]", " ", str(p.get("name") or "").replace("_", " ").lower()).split())
        if any(n == h or n.startswith(h + " ") for h in heads):
            continue
        keep.append(p)
    return dict(plan, parts=keep)


# words naming one kind of thing (a spec's "bookcase" is the plan's "bookshelf_west")
SAME_THING = {"bookshelf": "bookcase", "bookshelves": "bookcase", "shelves": "bookcase", "shelf": "bookcase",
              "carpet": "rug", "mat": "rug", "settee": "sofa", "couch": "sofa", "cupboard": "cabinet",
              "wardrobe": "cabinet", "armoire": "cabinet", "cot": "bed", "bedstead": "bed", "hearth": "fireplace"}


def kind_word(name: str) -> str:
    """The kind a plan part's name names: its last word that is a kind of piece, the last word else
    ("picture_frame" -> "picture", "bookshelf_east" -> "bookcase")."""
    ws = _thing_words(name)
    return next((w for w in reversed(ws) if w in L.PK), ws[-1] if ws else "")


def _thing_words(name: str) -> list:
    ws = re.sub(r"[^a-z ]", " ", str(name).replace("_", " ").lower()).split()
    ws = [w for w in ws if w not in ("west", "east", "north", "south", "left", "right", "back", "front", "centre",
                                     "center", "small", "large", "big", "old", "main")]
    def one(w):
        s = w[:-1] if w.endswith("s") and len(w) > 3 and not w.endswith("ss") else w
        return SAME_THING.get(w) or SAME_THING.get(s) or s
    return [one(w) for w in ws]


PLACE_WORDS = {"lower", "upper", "top", "bottom", "left", "right", "north", "south", "east", "west", "front", "back",
               "rear", "near", "far", "middle", "centre", "center", "main", "small", "large", "big", "first", "second"}


def same_head(nw: list, pw: list, kind: str) -> bool:
    """Whether a plan part's words name a piece's thing: its head word (what stands before "on", less words of
    place: "back bunk lower" -> "bunk") is the piece's last word or one of its kind's names ("bunk", a bed's).
    (12-04: matched by the last word alone, the quarters' "back bunk lower" and "upper" were built as red blocks
    beside their beds.)"""
    if "on" in nw:
        nw = nw[:nw.index("on")]
    head = [w for w in nw if w not in PLACE_WORDS]
    if not head:
        return False
    syn = {str(w).lower() for w in ((L.PK.get(kind) or {}).get("synonyms") or []) if " " not in str(w)}
    return head[-1] == pw[-1] or head[-1] in syn or head[-1].rstrip("s") in syn


def same_things(sp: dict, plan: dict) -> dict:
    """The plan less the floor parts that are a spec piece over again, each such piece standing where that part
    stands (the plan's parts are laid out together from the place's drawing; its spots for the pieces are not).
    A piece and a part are one thing when the part's last word is the piece's (a "writing_desk" part and a
    "writing_desk" or "desk" piece; a "bookshelf_west" part and a "bookcase" piece). (12-03: the Baker Street
    study was built twice over: two desks, three chairs, the plan's rug a floor of its own, the desk on the
    armchair; and nothing stood where the drawing had it.)"""
    parts = list(plan.get("parts") or [])
    # what the plan stands inside another of its things (lower than that thing's top) is that thing's own: the
    # books of the plan's "bookshelf_west" are the bookcase's, its model has them (12-04: they took the place of
    # the books on the desk)
    inside = {i for i, p in enumerate(parts) if _raised(p) is not None and any(
        h is not p and h.get("kind") != "room" and _raised(h) is None and isinstance(h.get("size_m"), list)
        and len(h["size_m"]) > 2 and isinstance(h.get("at"), list) and _within(p["at"], h)
        and _raised(p) < float(h["size_m"][2]) - INSIDE_M for h in parts)}
    spots = dict(plan.get("spots") or {})
    taken, of = set(inside), {}
    for pc in sp.get("pieces") or []:
        if pc.get("kind") in ("terrain",) or not pc.get("id"):
            continue
        pw = _thing_words(pc.get("kind") or "")
        if not pw:
            continue
        here = (spots.get(pc["id"]) or {}).get("at")
        best = None
        for i, p in enumerate(parts):
            at = p.get("at")
            if i in taken or p.get("kind") == "room" or not isinstance(at, list) or len(at) < 2:
                continue
            # (what stands on something else is the piece too, at its height: the study's mantel clock was the
            # spec's clock on a post and the plan's iron box on the mantel, both, 12-04)
            nw = _thing_words(p.get("name") or "")
            if not nw or not same_head(nw, pw, pc.get("kind") or ""):
                continue
            d = math.hypot(at[0] - here[0], at[1] - here[1]) if here else 0.0
            if best is None or d < best[0]:
                best = (d, i)
        if best is None:
            continue
        p = parts[best[1]]
        taken.add(best[1])
        of[pc["id"]] = p
        spot = {"at": [float(p["at"][0]), float(p["at"][1])]}
        # (a thing that stands on the floor stands there whatever the part's height: the quarters' second bed, matched
        # to the plan's "back bunk upper", hung 1.2 m up its back wall, 12-04)
        if _raised(p) is not None and (L.PK.get(pc.get("kind")) or {}).get("placement") != "floor":
            spot["z"] = round(_raised(p), 3)
        if isinstance(p.get("size_m"), list) and len(p["size_m"]) >= 2:
            spot["size_m"] = [float(v) for v in p["size_m"][:3]]       # (how much floor it takes: front_clear)
        if p.get("yaw_deg") is not None:
            yaw = math.radians(float(p["yaw_deg"]))
            spot["facing"] = [round(-math.sin(yaw), 3), round(-math.cos(yaw), 3)]
        elif (spots.get(pc["id"]) or {}).get("facing"):
            spot["facing"] = spots[pc["id"]]["facing"]
        spots[pc["id"]] = spot
    spots = seats_out(sp, spots, of)
    return dict(plan, parts=[p for i, p in enumerate(parts) if i not in taken], spots=spots)


INSIDE_M = 0.1                   # a raised part this far below the top of the thing under it is inside that thing
SEAT_WORDS = ("chair", "stool", "seat", "bench")
TABLE_WORDS = ("desk", "table", "bureau", "counter")
SEAT_TUCK_M = 0.3                # a seat drawn up to a desk: its middle this far out from the desk's edge


def seats_out(sp: dict, spots: dict, of: dict) -> dict:
    """A seat whose spot lies inside a desk or table's footprint drawn out to that edge of it which is nearer,
    facing it (12-04: the plan stood the study's desk chair inside the desk)."""
    tables = {pid: p for pid, p in of.items() if _raised(p) is None and isinstance(p.get("size_m"), list)
              and (_thing_words(p.get("name") or "") or [""])[-1] in TABLE_WORDS}
    out = dict(spots)
    for pc in sp.get("pieces") or []:
        pid = pc.get("id")
        if pid not in out or pid in tables or (_thing_words(pc.get("kind") or "") or [""])[-1] not in SEAT_WORDS:
            continue
        at = out[pid]["at"]
        for t in tables.values():
            if not _within(at, t):
                continue
            cx, cy = float(t["at"][0]), float(t["at"][1])
            hx, hy = float(t["size_m"][0]) / 2, float(t["size_m"][1]) / 2
            if hx >= hy:                                    # (out from a long side)
                s = 1.0 if at[1] >= cy else -1.0
                new, face = [at[0], round(cy + s * (hy + SEAT_TUCK_M), 3)], [0.0, -s]
            else:
                s = 1.0 if at[0] >= cx else -1.0
                new, face = [round(cx + s * (hx + SEAT_TUCK_M), 3), at[1]], [-s, 0.0]
            out[pid] = dict(out[pid], at=new, facing=face)
            break
    return out


RAISED_M = 0.05                  # a part whose foot is higher than this stands on something else


def _raised(p: dict):
    """How high a plan part stands off the floor (on a desk, a mantel), or None when it stands on the floor."""
    at = p.get("at")
    if isinstance(at, list) and len(at) > 2 and float(at[2] or 0) > RAISED_M:
        return float(at[2])
    return None


def _within(at: list, host: dict) -> bool:
    """Whether a point is over a part's footprint (its "at" is its foot's middle; unturned, as the plan writes)."""
    sz = host.get("size_m") or [0, 0]
    return abs(float(at[0]) - float(host["at"][0])) <= float(sz[0]) / 2 + 1e-6 and \
        abs(float(at[1]) - float(host["at"][1])) <= float(sz[1]) / 2 + 1e-6


def curtains_aside(plan: dict) -> dict:
    """A curtain the plan hangs in front of one of its room's windows hangs beside it, drawn back (12-03: the
    Baker Street study's two curtains stood right over its two windows, and the room had none to be seen)."""
    rooms = [p for p in plan.get("parts") or [] if p.get("kind") == "room" and isinstance(p.get("size_m"), list)]
    if not rooms:
        return plan
    rm = rooms[0]
    ox, oy = (float(v) for v in (rm.get("at") or [0, 0])[:2])
    w, d = float(rm["size_m"][0]), float(rm["size_m"][1])
    wins = []
    for wn in rm.get("windows") or []:
        s, a, wd = wn.get("side"), float(wn.get("at_m") or 0), float(wn.get("width_m") or 1.0)
        if s in ("west", "east"):
            wins.append(("y", ox + (-w / 2 if s == "west" else w / 2), oy + a, wd))
        elif s == "north":
            wins.append(("x", oy + d / 2, ox + a, wd))
    out, used = [], {}
    for p in plan.get("parts") or []:
        at, sz = p.get("at"), p.get("size_m")
        if not re.search(r"curtain|drape", str(p.get("name") or ""), re.I) or not isinstance(at, list) \
                or not isinstance(sz, list) or len(at) < 2 or len(sz) < 2:
            out.append(p)
            continue
        # (the nearest window in the curtain's wall: it hangs beside that one, wherever along the wall the plan
        # had it; a window measured where the drawing has it moved off the plan's curtains, 12-04)
        near_ = sorted((abs((at[1] if ax == "y" else at[0]) - mid), k) for k, (ax, wall, mid, wd) in enumerate(wins)
                       if abs((at[0] if ax == "y" else at[1]) - wall) <= 0.6)
        for _, k in near_[:1]:
            ax, wall, mid, wd = wins[k]
            across, along = (at[0], at[1]) if ax == "y" else (at[1], at[0])
            span = float(sz[1] if ax == "y" else sz[0])
            side = 1 if used.get(k, 0) % 2 == 0 else -1        # (a second curtain of one window: its other side)
            used[k] = used.get(k, 0) + 1
            new = mid + side * (wd / 2 + span / 2)
            at = list(at)
            at[1 if ax == "y" else 0] = round(new, 3)
            p = dict(p, at=at)
            break
        out.append(p)
    return dict(plan, parts=out)


FRONT_CLEAR_M = 1.6      # a room seen through its open side keeps this much floor clear before its free-standing things
WALL_NEAR_M = 0.7        # a thing whose footprint comes this near a wall stands against it (it is not moved)
BACK_KEEP_M = 1.2        # ... and the moved things keep this much floor before the back wall (its hearth, a passage)
SPOT_HALF_M = 0.4        # a spot's half size, where the plan gives it none
ON_PAD_M = 0.15          # a raised thing this far past a moved thing's edge is still on it


def front_clear(plan: dict) -> dict:
    """The free-standing things of a room (those against no wall, and what stands on them) moved back together,
    so the floor before the open side, where the cameras stand, is clear for FRONT_CLEAR_M (12-04: the study's
    desk stood a metre from the open side, filling every wide; its drawing had it in the middle of the room)."""
    rooms = [p for p in plan.get("parts") or [] if p.get("kind") == "room" and isinstance(p.get("size_m"), list)]
    if not rooms:
        return plan
    rm = rooms[0]
    side = rm.get("open", "south")
    if side not in ("south", "north", "east", "west"):
        return plan
    ax = 1 if side in ("south", "north") else 0          # the axis from the open side to the back
    sg = 1.0 if side in ("south", "west") else -1.0      # the way back along it
    o = [float(v) for v in (rm.get("at") or [0, 0])[:2]]
    W, D = float(rm["size_m"][0]), float(rm["size_m"][1])
    half = (W / 2, D / 2)

    def span(at, sz):                                    # (low, high) on each axis
        return [(float(at[k]) - sz[k] / 2, float(at[k]) + sz[k] / 2) for k in (0, 1)]

    def free(at, sz):
        s = span(at, sz)
        return all(s[k][0] - (o[k] - half[k]) >= WALL_NEAR_M and (o[k] + half[k]) - s[k][1] >= WALL_NEAR_M
                   for k in (0, 1))
    parts = plan.get("parts") or []
    moved = []
    for i, p in enumerate(parts):
        at, sz = p.get("at"), p.get("size_m")
        if p is rm or not isinstance(at, list) or len(at) < 2 or _raised(p) is not None:
            continue
        sz = [float(v) for v in sz[:2]] if isinstance(sz, list) and len(sz) >= 2 else [2 * SPOT_HALF_M] * 2
        if free(at, sz):
            moved.append(("p", i, span(at, sz)))
    spots = plan.get("spots") or {}
    for k_, s in spots.items():
        at = s.get("at") if isinstance(s, dict) else None
        sz = s.get("size_m") if isinstance(s, dict) and isinstance(s.get("size_m"), list) else [2 * SPOT_HALF_M] * 2
        if isinstance(at, list) and len(at) >= 2 and s.get("z") is None and free(at, sz):
            moved.append(("s", k_, span(at, sz)))
    if not moved:
        return plan
    open_at = o[ax] - sg * half[ax]
    near = min(sg * (sp_[ax][0 if sg > 0 else 1] - open_at) for _, _, sp_ in moved)
    want = FRONT_CLEAR_M - near
    room_ = min(sg * ((o[ax] + sg * half[ax]) - open_at) - BACK_KEEP_M
                - max(sg * (sp_[ax][1 if sg > 0 else 0] - open_at) for _, _, sp_ in moved), want)
    d = round(max(0.0, room_), 3)
    if d < 0.05:
        return plan
    hosts = [sp_ for _, _, sp_ in moved]        # (what stands on a moved thing moves with it)

    def shift(at):
        at = list(at)
        at[ax] = round(float(at[ax]) + sg * d, 3)
        return at
    out = []
    for i, p in enumerate(parts):
        on = _raised(p) is not None and isinstance(p.get("at"), list) and any(
            h[0][0] - ON_PAD_M <= float(p["at"][0]) <= h[0][1] + ON_PAD_M
            and h[1][0] - ON_PAD_M <= float(p["at"][1]) <= h[1][1] + ON_PAD_M for h in hosts)
        out.append(dict(p, at=shift(p["at"])) if any(t == "p" and j == i for t, j, _ in moved) or on else p)
    ss = {}
    for k_, s in spots.items():
        at = s.get("at") if isinstance(s, dict) else None
        go = any(t == "s" and j == k_ for t, j, _ in moved) or (
            isinstance(at, list) and s.get("z") is not None and any(
                h[0][0] - ON_PAD_M <= float(at[0]) <= h[0][1] + ON_PAD_M
                and h[1][0] - ON_PAD_M <= float(at[1]) <= h[1][1] + ON_PAD_M for h in hosts))
        ss[k_] = dict(s, at=shift(at)) if go else s
    return dict(plan, parts=out, spots=ss)


def sheet_words(shows: list | None, name: str) -> str:
    """What the place's drawing was read to show of a thing ("curtains; 2; left and right; 1.2; fabric, red" ->
    "fabric, red"), by the last word of its name; "" when the sheet does not name it. (12-04: the study's crimson
    velvet curtains were made of the plan's "canvas", beige.)"""
    want = kind_word(name) or (_thing_words(name) or [""])[-1]
    for ln in shows or []:
        f_ = [x.strip() for x in str(ln).split(";")]
        got = (_thing_words(f_[0]) or [""])[-1]
        if len(f_) >= 5 and want and got and (got == want or want.endswith(got) or got.endswith(want)):
            return ", ".join(x for x in f_[4:] if x)
    return ""


SPACE_WORDS = {"passage", "passageway", "doorway", "corridor", "opening", "darkness", "gap",
               "archway", "alcove"}   # a plan part named by one is a space, not a thing


def world_props(sp: dict, plan: dict, records=None, sources=None) -> tuple:
    """(the pieces to make for the plan's things, the plan less the solids whose model is in the library).
    `sources`: {piece id: picture}, each thing's own picture cut from the place's sheet (scenes/concept.py
    sheet_props): a thing with one is shaped from it."""
    try:
        recs = P.load_records() if records is None else records
    except Exception:                    # noqa: BLE001  (no library to read: nothing is ready, every solid stands)
        recs = []
    have = {r["asset_id"] for r in recs}
    K = P.kinds()
    st = plan.get("stage_m") or [0, 0, 0]
    per = str(sp.get("period_words") or "").strip()
    found = []
    for i, p in enumerate(plan.get("parts") or []):
        at = p.get("at")
        # a thing of the place in the open that its drawing was measured to show (world_drawn.fit: "_box", its
        # own cut of the drawing) is made to order from that cut, whatever it is: the plan's kinds are a short list,
        # and what was on none of them (a stair, a colonnade, a well, a gate) stood a plain block (user, 12-27)
        drawn = made_to_order(p)
        if not (p.get("kind") in PROP_KINDS or drawn) or not p.get("name") or not isinstance(at, list) or len(at) < 2:
            continue
        # (a space is no thing to shape: the forge's "dark passage beyond north doorway" was drawn, boxed as its
        # doorway's dark, and stood a grey lump at its wall, 12-05)
        if SPACE_WORDS & set(re.findall(r"[a-z]+", str(p["name"]).lower())):
            continue
        # (nor is the place's own ground: a 20 x 10 m block named "cobblestone quay" was made a 20 m model, a grey
        # shape filling the harbour's view, where the plan's solid slab is the quay, 12-14)
        if (re.findall(r"[a-z]+", str(p["name"]).lower()) or [""])[-1] in GROUND_WORDS + GROUND_EXTRA:
            continue
        sz = _prop_size(p)
        if _raised(p) is not None:
            # a small thing standing on something else is a piece of its own kind, at its height (the study's lamp
            # was an iron box on the desk, 12-04); a raised part that is no such thing (a mantel shelf, a loft)
            # stays its solid
            kd = kind_word(p.get("name") or "")
            if (L.PK.get(kd) or {}).get("placement") == "wall":
                # a thing of a wall kind up on a wall (a picture, a mirror) hangs there, at the plan's height, on the
                # wall nearest where the plan has it (12-04: the study's "picture_frame" stood a bare brown board)
                said_ = sheet_words(sp.get("_sheet_shows"), p.get("name") or "")
                look = kd + (f", {said_}" if said_ else "") + (f"; {per}" if per else "")
                piece = {"id": f"w{i}", "kind": kd, "look": look, "phrases": [], "against": "wall",
                         "hangs_m": round(_raised(p), 3), "at_xy": [float(at[0]), float(at[1])],
                         "_real": True, "_world_part": i, **({"_sheet_said": True} if said_ else {})}
                found.append((math.hypot(at[0], at[1]), True, i, piece))
                continue
            if (L.PK.get(kd) or {}).get("placement") != "surface":
                continue
            yaw = math.radians(float(p.get("yaw_deg") or 0.0))
            look = kd + (f", of {str(p.get('material')).replace('_', ' ')}" if p.get("material") else "") + \
                (f"; {per}" if per else "")
            piece = {"id": f"w{i}", "kind": kd, "look": look, "phrases": [], "against": "free",
                     "longest_m": round(max(sz), 2), "at_xy": [float(at[0]), float(at[1])],
                     "at_z": round(_raised(p), 3),
                     "facing_xy": [round(-math.sin(yaw), 3), round(-math.cos(yaw), 3)] if p.get("yaw_deg") else [0.0, -1.0],
                     "_real": True, "_world_part": i}
            found.append((math.hypot(at[0], at[1]), P.generation_request(piece, K)["asset_id"] in have, i, piece))
            continue
        kd = (_thing_words(p.get("name") or "") or [""])[-1]
        if kd != "work_piece" and (L.PK.get(kd) or {}).get("placement") == "floor" or \
                wall_shaped(p, sz) and kd != "work_piece" and (L.PK.get(kd) or {}).get("placement") == "wall":
            # a thing of a known kind is that thing, not a plain solid nor a work piece of its own drawing: a piece of
            # its kind, facing the room (12-04: the study's second bookcase stood as a bare board, then as an open
            # shelf beside the first one's glazed doors). One the place has already of its kind is made as that one
            # is, the same thing again (its look and its picture)
            fx = (-1.0 if at[0] > 0 else 1.0) if sz[0] < sz[1] else 0.0
            fy = 0.0 if fx else (-1.0 if at[1] > 0 else 1.0)
            mat = sheet_words(sp.get("_sheet_shows"), p.get("name") or "") or \
                str(p.get("material") or "").replace("_", " ").strip()
            twin = next((q for q in sp.get("pieces") or [] if q.get("kind") == kd and q.get("look")), None)
            piece = {"id": f"w{i}", "kind": kd, "look": kd + (f", of {mat}" if mat else "") + (f"; {per}" if per else ""),
                     "phrases": [], "against": "free", "longest_m": round(max(sz), 2),
                     "at_xy": [float(at[0]), float(at[1])], "facing_xy": [fx, fy], "_real": True, "_world_part": i,
                     **({"_seen_size_m": own_frame(p["size_m"][:3], [fx, fy])}
                        if isinstance(p.get("size_m"), list) and len(p["size_m"]) >= 3 else {}),
                     **({"look": twin["look"], "_twin_of": twin["id"]} if twin else {})}
            found.append((math.hypot(at[0], at[1]), True, i, piece))
            continue
        if wall_shaped(p, sz):
            # (a wall, a fence run, a ledge: part of what stands there, not a thing to draw and shape. Asked for by its
            # longest side alone, a pen's 6 m wall was drawn as a stone texture and stood as a 6 m white slab, 12-01)
            continue
        off = max(abs(at[0]) - float(st[0]) / 2, abs(at[1]) - float(st[1]) / 2)
        if max(sz) < PROP_LEAST_M[0] or sz[2] < PROP_LEAST_M[1] or (off > PROP_NEAR_M and not drawn):
            continue
        # a part of a place in the open longer than PROP_STAGE_SHARE of its stage is a structure of the place, not
        # a thing to shape from its words: it stays the plan's solid (what the drawing shows of such is made from its
        # own cut, above). Two roofed walkways 16 m long, written beside a street, were shaped from the words "roofed
        # walkway, of tile", came out two flat discs, found no room at their own places and lay in the people's
        # middle (12-27)
        if not drawn and not plan.get("inside") and float(min(st[0], st[1]) or 0) > 0 \
                and max(sz[:2]) > PROP_STAGE_SHARE * float(min(st[0], st[1])):
            continue
        if (p["kind"] in DRAWN_ONLY_KINDS or drawn) and not (sp.get("_sheet_png") and (
                sources is None or (sources or {}).get(f"w{i}") and Path(str(sources[f"w{i}"])).exists())):
            # (listed to be looked for in the drawing; built only where it was found there)
            continue
        name = str(p["name"]).strip()
        words = PROP_WORDS.get(p["kind"], "{name}").format(name=name, lying=", lying down" if p.get("lying") else "")
        said_ = sheet_words(sp.get("_sheet_shows"), name)
        mat = str(p.get("material") or "").replace("_", " ").strip()
        look = words + (f", {said_}" if said_ else f", of {mat}" if mat and mat not in name else "") + \
            (f"; {per}" if per else "")
        yaw = math.radians(float(p.get("yaw_deg") or 0.0))
        piece = {"id": f"w{i}", "kind": "work_piece", "look": look, "phrases": [], "against": "free",
                 **({"_sheet_said": True} if said_ else {}),
                 **({"_plan_size_m": [round(v, 3) for v in sz]} if isinstance(p.get("size_m"), list) else {}),
                 "longest_m": round(max(sz), 2), "at_xy": [float(at[0]), float(at[1])],
                 "facing_xy": [round(-math.sin(yaw), 3), round(-math.cos(yaw), 3)] if p.get("yaw_deg") else [0.0, -1.0],
                 "_real": True, "_world_part": i}
        if drawn:
            # (where and as big as the drawing was measured to have it: its place is not measured a second time)
            if p.get("_parts"):
                piece["_part_boxes"] = [list(b) for b in p["_parts"]]
            piece.update(_box=list(p["_box"]), _drawn_at=True, _measured=True, _fitted=True,
                         _seen_size_m=[round(float(v), 3) for v in sz])
        if (sources or {}).get(piece["id"]) and Path(str(sources[piece["id"]])).exists():
            piece["source"] = str(sources[piece["id"]])
        ready = P.generation_request(piece, K)["asset_id"] in have
        # (the director's own first, in the director's order: sorted before every distance)
        found.append((float(p["_build"]) - 1e6 if drawn and isinstance(p.get("_build"), (int, float))
                      else math.hypot(at[0], at[1]), ready, i, piece))
    new, pieces, gone, meanwhile = 0, [], set(), {}
    for _, ready, i, piece in sorted(found, key=lambda t: (t[0], t[2])):
        if ready or piece["kind"] != "work_piece":     # (a thing of a known kind: the library's, or made as one)
            pieces.append(piece)
            gone.add(i)
        elif piece.get("_drawn_at") or new < PROPS_NEW:
            new += 0 if piece.get("_drawn_at") else 1
            pieces.append(piece)                                   # (asked for now; its solid stands meanwhile)
            meanwhile[i] = piece["id"]
    # a plain solid the plan stands on a part now made a piece is that piece's own (its model has it): the plan's
    # mantel shelf stood a box inside the study's fireplace model, its clock in the opening (12-04)
    parts_ = plan.get("parts") or []
    made = [parts_[i] for i in gone if _raised(parts_[i]) is None and isinstance(parts_[i].get("size_m"), list)]
    gone |= {j for j, p in enumerate(parts_) if j not in gone and p.get("kind") != "room" and _raised(p) is not None
             and isinstance(p.get("at"), list) and any(_within_pad(p["at"], h, ON_PAD_M) for h in made)
             and (L.PK.get((_thing_words(p.get("name") or "") or [""])[-1]) or {}).get("placement") != "surface"}
    # (a solid standing meanwhile says whose: it goes when its piece is laid after all, solid_world_stage)
    return pieces, dict(plan, parts=[dict(p, _piece=meanwhile[i]) if i in meanwhile else p
                                     for i, p in enumerate(parts_) if i not in gone])


def _within_pad(at: list, host: dict, pad: float) -> bool:
    sz = host.get("size_m") or [0, 0]
    return abs(float(at[0]) - float(host["at"][0])) <= float(sz[0]) / 2 + pad and \
        abs(float(at[1]) - float(host["at"][1])) <= float(sz[1]) / 2 + pad


def own_frame(size_m: list, facing) -> list:
    """A plan part's size (along the room's x and y) as the piece's own (its width across its front, its depth
    toward it): a thing facing along x has them the other way round (12-04: the study's bookcase against a side
    wall was made 0.55 m wide and 0.63 deep, its 2 m along the wall taken for its depth)."""
    s = [float(v) for v in size_m]
    if facing and len(facing) >= 2 and abs(float(facing[0])) > abs(float(facing[1])):
        s[0], s[1] = s[1], s[0]
    return s


MEASURED_LEAST = 3                   # a sheet measured for fewer of its pieces than this is not trusted
CEIL_UNDER_M = 0.15     # a plan's part above the measured ceiling hangs this far under it
MEASURE_SMALL_K = 1.5   # a measured room raised this many times across to hold its kind: its measure is too small
MEASURED_LEAST_M = (2.5, 2.5, 2.6)   # a measured room is at least this wide, deep and high (the depth's metres are
#                                     near, and a picture's top cuts the room off overhead)


def kind_least(kind: str):
    """The least a room of a kind is, wide and deep (sets/room_kinds.json "medium", wide across its open side), or
    None: a wall its drawing does not show is no nearer than that (a side cut off by the frame measured the room as
    narrow as what the picture saw of it)."""
    try:
        rk = json.loads((Path(__file__).resolve().parent / "room_kinds.json").read_text())
        v = ((rk.get("room_kinds") or rk).get(str(kind or "")) or {}).get("sizes_m", {}).get("medium")
        return (max(v[0], v[1]), min(v[0], v[1])) if v and len(v) >= 2 else None
    except (OSError, ValueError):
        return None


def depth_at_scale(depth: dict | None, least) -> dict | None:
    """The drawing's measure in metres its room's kind allows: a room measured far smaller across than its kind's
    least (MEASURE_SMALL_K) was measured at the wrong scale, and every length of the measure (the room, its things,
    the hung ones, the eye and the camera) is multiplied by the same factor (12-05: the hangar, measured 4.4 by
    8.3 m with a spaceship 1.5 m long in it, stood 36 m wide with its things in a huddle in its middle)."""
    rm = (depth or {}).get("room_m")
    if not rm or not least or len(rm) < 2:
        return depth
    k = max(float(least[0]) / max(1e-6, float(rm[0])), float(least[1]) / max(1e-6, float(rm[1])))
    if k <= MEASURE_SMALL_K:
        return depth
    # (by how much bigger its things' kinds are than they were measured, the middle of them, up to what the room's
    # kind asks: raised to the kind's 36 m the hangar was 68 m deep and its fighter 24 m long)
    ks = []
    for t in (depth.get("things") or {}).values():
        kz = (L.PK.get(t.get("kind")) or {}).get("size_m")
        if kz and len(t.get("size_m") or []) == 3 and t.get("kind") not in ("work_piece", "rug"):
            m = max(float(v) for v in t["size_m"][:3])
            if m > 0.05:
                ks.append(max(float(v) for v in kz[:3]) / m)
    if len(ks) >= 2:
        k = min(k, sorted(ks)[(len(ks) - 1) // 2])      # (the lower middle: four things, a small crate among them, raised the hangar twice over)
        if k <= MEASURE_SMALL_K:
            # (its things measured as big as their kinds are: the measure's scale is right, and the room is as small
            # as it measures, its kind's least notwithstanding. The hangar's door, crate and window said so, and it
            # stood 36 by 24 m, by a medium hangar's size, its things in a huddle in its middle, 12-05)
            return dict(depth, _scale_ok=True)
    if k <= MEASURE_SMALL_K:
        return depth
    return scaled(depth, k)

def measured_room(plan: dict, depth: dict | None, least=None) -> dict:
    """The plan's room as its drawing measures it (img3d/concept_depth.py on the world sheet: "room_m"): the room
    and the stage that size, and the plan's other solids, its openings and its spots moved with it in proportion,
    so what stood by a wall stands by it still. (12-04: the plan guessed every room from words, the study 8 m by
    6.5 under 3.2 m where its drawing shows one half that; nothing in the chain measured the drawing.)"""
    rm = (depth or {}).get("room_m")
    rooms = [p for p in plan.get("parts") or [] if p.get("kind") == "room" and isinstance(p.get("size_m"), list)]
    if not rm or len(rm) < 3 or len(rooms) != 1:
        return plan
    old = [float(v) for v in rooms[0]["size_m"][:3]]
    if depth.get("_scale_ok") and least:
        # (its kind's least still widens it, a side the frame cut off measures narrow, but by MEASURE_SMALL_K at most,
        # and makes it no deeper than it measures)
        least = (min(float(least[0]), MEASURE_SMALL_K * float(rm[0])), min(float(least[1]), float(rm[1])))
    new = [max(float(v), MEASURED_LEAST_M[i], float((least or (0, 0))[i]) if i < 2 else 0.0)
           for i, v in enumerate(rm[:3])]
    said = depth.get("_said_scale") is not None
    if said:
        # (scaled by the drawing's own words for its things: the room is as it measures, its walls where its things
        # were stood against them; widened to its kind's least, the things at its walls stood out in the room)
        new = [float(v) for v in rm[:3]]
    if depth.get("_rescaled") and not said:
        new[2] = min(new[2], max(old[2], MEASURED_LEAST_M[2]))      # (rescaled: no taller than the plan's room)
    up = max(new[0] / max(1e-6, float(rm[0])), new[1] / max(1e-6, float(rm[1])))
    if up > MEASURE_SMALL_K and not said:
        # (raised that far across to hold its kind, the measure's scale is off by as much: its height goes up with it,
        # to the plan's at most; the hangar, measured 4.4 m wide and 2.6 m high, stood 36 m wide under a 2.6 m roof,
        # its fill lights and light panels 11.5 m up above it, and every picture of it was black, 12-05)
        new[2] = max(new[2], min(float(rm[2]) * up, old[2]))
    kx, ky = new[0] / old[0], new[1] / old[1]

    def at(a):
        a = list(a)
        a[0], a[1] = round(float(a[0]) * kx, 3), round(float(a[1]) * ky, 3)
        if len(a) > 2 and float(a[2] or 0) > new[2] - CEIL_UNDER_M:
            # (what the plan hung above the measured room's ceiling hangs just under it; a mantel keeps its height)
            a[2] = round(new[2] - CEIL_UNDER_M, 3)
        return a
    parts = []
    wins = measured_windows(depth, new)
    for p in plan["parts"]:
        if p is rooms[0]:
            q = dict(p, size_m=[round(v, 3) for v in new])
            for k in ("doors", "windows"):
                if isinstance(q.get(k), list):
                    q[k] = [dict(o, at_m=round(float(o.get("at_m") or 0) * (ky if o.get("side") in ("east", "west")
                                                                              else kx), 3)) for o in q[k]]
            if wins:
                q["windows"] = wins          # (where the drawing has them: the plan guessed them in the middle)
            parts.append(q)
        elif isinstance(p.get("at"), list) and len(p["at"]) >= 2:
            # (every point of it, a pole's far end too: scaled at its foot only, the king's hall's wall posts leaned
            # from inside its narrower measured room out through its walls, 12-04)
            parts.append(dict(p, **{k: at(p[k]) for k in ("at", "to", "from", "end") if isinstance(p.get(k), list)
                                    and len(p[k]) >= 2}))
        else:
            parts.append(p)
    spots = {k: (dict(v, at=at(v["at"])) if isinstance(v, dict) and isinstance(v.get("at"), list) else v)
             for k, v in (plan.get("spots") or {}).items()}
    st = list(plan.get("stage_m") or new)
    return dict(plan, parts=parts, spots=spots, stage_m=[round(new[0], 3), round(new[1], 3), round(max(new[2], float(st[2]) if len(st) > 2 else 0), 3)],
                _measured=True)


FOLLOW_M = 2.5        # an unmeasured thing moves with a measured one the plan stood within this of it
WORK_DEEP_K = 0.6     # a thing of the picture is no deeper than this share of its width (its depth is not seen)
WALL_SIDE = {"north": (1, 1.0), "south": (1, -1.0), "east": (0, 1.0), "west": (0, -1.0)}   # (axis, way)


WINDOW_LEAST_M = (0.5, 0.6)        # a measured window at least this wide and tall
WINDOW_SIDE_K = 0.55               # a window in a side wall at least this share of its height wide


def measured_windows(depth: dict | None, room_m: list) -> list:
    """The room's windows as its drawing measures them (concept_depth "off_floor", kind "window": the wall it is
    in, where along it, its sill's height, its width and height), each within its wall; [] when none is."""
    W, D, H = (float(v) for v in room_m[:3])
    out = []
    # (hung, or measured as a thing on a raised part of the floor, its sill: the study's two windows came out as
    # things standing half a metre up, and no window was put in its walls, 12-04)
    found = list(((depth or {}).get("off_floor") or {}).values()) + [
        dict(t, hangs_m=t.get("raised_m"), wall=t.get("against")) for t in ((depth or {}).get("things") or {}).values()
        if t.get("kind") == "window" and t.get("raised_m")]
    for h in found:
        if h.get("kind") != "window" or not h.get("hangs_m") or h.get("wall") not in ("north", "east", "west") \
                or not h.get("xy") or not h.get("size_m"):
            continue
        along = float(h["xy"][0] if h["wall"] == "north" else h["xy"][1])
        L_ = W if h["wall"] == "north" else D
        wd = float(h["size_m"][0])
        if h["wall"] != "north":
            wd = max(wd, WINDOW_SIDE_K * float(h["size_m"][2]))    # (a side wall's window is seen edge on: narrow)
        w = max(WINDOW_LEAST_M[0], min(wd, L_ - 0.4))
        z = max(0.3, min(float(h["hangs_m"]), H - 0.8))
        ht = max(WINDOW_LEAST_M[1], min(float(h["size_m"][2]), H - z - 0.15))
        along = max(-L_ / 2 + w / 2 + 0.1, min(L_ / 2 - w / 2 - 0.1, along))
        out.append({"side": h["wall"], "at_m": round(along, 3), "width_m": round(w, 3), "z_m": round(z, 3),
                    "height_m": round(ht, 3)})
    return out


SURFACE_Z_M = 0.76      # the height a small thing stands at on whatever is under it, where the plan gives none
BLOCK_BETTER = 0.1      # a fitted block is taken when it matches the drawing's box by this much more than the measure


def host_top(p: dict, box: list, pieces: list, boxes: dict, default="table"):
    """The height a small thing stands at, by the drawing: the top of the piece whose box holds the foot of its own
    (the clock's on the fireplace: its mantel), else a table's top (12-04: taken at a table's height, the study's
    mantel clock was seen 30 m off beyond its back wall)."""
    u, v = (box[0] + box[2]) / 2, box[3]
    best = None
    for q in pieces:
        b = boxes.get(q.get("id"))
        if q is p or not b or (L.PK.get(q.get("kind")) or {}).get("placement") == "surface":
            continue
        if b[0] <= u <= b[2] and b[1] <= v <= b[3]:
            h = float((q.get("_seen_size_m") or (L.PK.get(q.get("kind")) or {}).get("size_m") or [0, 0, 0])[2])
            # (the host whose top is nearest the foot: of a desk on a rug, the desk)
            near = abs(v - b[1])
            if h > 0.3 and (best is None or near < best[0]):
                best = (near, h)
    return best[1] if best else (SURFACE_Z_M if default == "table" else default)


def blocked(pieces: list, depth: dict | None) -> list:
    """Each piece whose box the drawing shows, a block of its size, seen from the drawing's camera (sets/blocks.py):
    of where the measure stood it and where a block of its size is seen as its box, the one seen nearer its box.
    The measure takes one point, the floor under its box's bottom: a desk before a fireplace hid its foot and the
    fireplace stood in the middle of the room (12-04)."""
    bx = (depth or {}).get("boxes") or {}
    if not bx:
        return pieces
    import blocks as BK
    cam = BK.camera(depth)
    out = []
    for p in pieces:
        b = bx.get(p.get("id"))
        size = p.get("_seen_size_m") or ((L.PK.get(p.get("kind")) or {}).get("size_m"))
        surf = (L.PK.get(p.get("kind")) or {}).get("placement") == "surface"
        if b and p.get("hangs_m") and surf and host_top(p, b, pieces, bx, default=None) is not None:
            # a thing the spec hangs whose foot the drawing shows resting on a piece stands on that piece: the drawing
            # wins (the study's mantel clock, hung 1.2 m up the wall beside its fireplace, was behind its model)
            p = {k: v for k, v in p.items() if k != "hangs_m"}
        if b and (p.get("at_z") is not None or surf) and not p.get("hangs_m"):
            # a small thing standing on another (a clock on a mantel, papers on a desk): where the drawing shows its
            # foot, the middle of its box's bottom, at the height it stands at (the plan's, else a table's top). Set by
            # the plan, the study's clock stood at the mantel's end and its papers at the desk's back edge (12-04)
            z = float(p["at_z"]) if p.get("at_z") is not None else host_top(p, b, pieces, bx)
            xy = BK.unproject(cam, (b[0] + b[2]) / 2, b[3], z)
            # (and only inside the room: a ray past its back wall is no place for it)
            W_, D_ = [float(v) for v in ((depth or {}).get("room_m") or [99, 99])[:2]]
            if xy and abs(xy[0]) <= W_ / 2 and abs(xy[1]) <= D_ / 2:
                out.append(dict(p, at_xy=xy, at_z=round(z, 3)) if p.get("at_z") is not None or z != SURFACE_Z_M
                           else dict(p, at_xy=xy))
            else:
                out.append(p)
            continue
        if not b or not size or not p.get("at_xy") or p.get("at_z") is not None or p.get("hangs_m"):
            out.append(p)
            continue
        if float(b[1]) <= EDGE_SHARE or float(b[0]) <= EDGE_SHARE or float(b[2]) >= 1.0 - EDGE_SHARE:
            # (a box the picture's edge cuts shows not how big the thing is: a block fitted to it stands as near as
            # the cut makes it look; the forge's hearth, its hood cut by the picture's top, was pulled 1.3 m nearer
            # than its measured place and stood before the camera, 12-04)
            out.append(p)
            continue
        f_ = p.get("facing_xy") or [0.0, -1.0]
        now = BK.iou(BK.seen_box(cam, p["at_xy"][:2], size, f_), b)
        xy = BK.fit(cam, b, size, f_)
        new = BK.iou(BK.seen_box(cam, xy, size, f_), b) if xy else 0.0
        if xy and new >= now + BLOCK_BETTER:
            out.append(dict(p, at_xy=xy, _block_iou=round(new, 3)))
        else:
            out.append(dict(p, _block_iou=round(now, 3)))
    return out


RAISED_TALL_K = 1.3      # a floor thing's hidden foot counted in its height only up to this much of its kind's
EDGE_SHARE = 0.01         # a box this near the picture's side edge is cut by it
SIDE_MIDDLE = (0.3, 0.7)  # a box centred this far across the picture is no side wall's thing
SIDE_K = (0.7, 1.3)      # a side wall's thing: its kind's footprint scaled by its height, within these
HUNG_DEEP_M = 0.5        # a thing the drawing shows hung on a wall stands no deeper off it than this


def _foot(p: dict) -> list | None:
    """A floor piece's footprint [x0, y0, x1, y1] by its measured size or its kind's, turned as it faces."""
    sz = p.get("_seen_size_m") or (L.PK.get(p.get("kind")) or {}).get("size_m")
    if not p.get("at_xy") or not sz or len(p["at_xy"]) < 2 or p.get("hangs_m") is not None or p.get("at_z") is not None:
        return None
    w, d = float(sz[0]), float(sz[1])
    f = p.get("facing_xy") or [0.0, -1.0]
    if abs(float(f[0])) > abs(float(f[1])):          # (facing along x: its width runs along y)
        w, d = d, w
    x, y = float(p["at_xy"][0]), float(p["at_xy"][1])
    return [x - w / 2, y - d / 2, x + w / 2, y + d / 2]


def clear_of(p: dict, others: list, W: float, D: float) -> dict:
    """An unmeasured floor piece moved off the measured ones it would stand in: slid away from the eye (+y), then
    toward the room's middle in x, in CLEAR_STEP_M steps, while in the room (12-04: the quarters' second bed, its
    box shared with the first, followed it onto its very spot). Never outside the room: a follower carried past its
    wall is brought back inside it (the forge's bench followed its measured neighbour 0.7 m through the east wall)."""
    if W and D and p.get("at_xy"):
        f0 = _foot(p)
        hx, hy = ((f0[2] - f0[0]) / 2, (f0[3] - f0[1]) / 2) if f0 else (0.3, 0.3)
        x0, y0 = float(p["at_xy"][0]), float(p["at_xy"][1])
        x1 = min(max(x0, -W / 2 + hx + 0.02), W / 2 - hx - 0.02)
        y1 = min(max(y0, -D / 2 + hy + 0.02), D / 2 - hy - 0.02)
        if (x1, y1) != (x0, y0):
            p = dict(p, at_xy=[round(x1, 3), round(y1, 3)])
    me = _foot(p)
    # (a seat may stand drawn up under its desk)
    if not me or not W or not D or any(w in str(p.get("kind") or "") for w in SEAT_WORDS + ("armchair", "sofa")):
        return p
    hit = lambda f: any(o is not p and (g := _foot(o)) and min(f[2], g[2]) - max(f[0], g[0]) > 0.05 and   # noqa: E731
                        min(f[3], g[3]) - max(f[1], g[1]) > 0.05 for o in others)
    if not hit(me):
        return p
    for ax, sg in ((1, 1.0), (0, -1.0 if me[0] + me[2] > 0 else 1.0)):
        for n in range(1, CLEAR_STEPS + 1):
            dv = [0.0, 0.0]
            dv[ax] = sg * n * CLEAR_STEP_M
            f = [me[0] + dv[0], me[1] + dv[1], me[2] + dv[0], me[3] + dv[1]]
            lead = (f[2] > W / 2 if sg > 0 else f[0] < -W / 2) if ax == 0 else (f[3] > D / 2 if sg > 0 else f[1] < -D / 2)
            if lead:                           # (its leading edge at the wall: no further this way)
                break
            if not hit(f):
                return dict(p, at_xy=[round(float(p["at_xy"][0]) + dv[0], 3), round(float(p["at_xy"][1]) + dv[1], 3)])
    return p


CLEAR_STEP_M = 0.1
CLEAR_STEPS = 60


LONG_K = 1.3             # a kind this much deeper than wide (a bed: its head or its side to a wall) can stand either way round
TURN_GAIN = 0.08         # ... and is turned when the other way matches its drawing's box by this much more
NO_TURN = ("rug", "work_piece", "curtain", "picture", "window")
TURN_SLIDE_M, TURN_SLIDE_N = 0.05, 16   # each way round tried slid along its wall this far, this many steps each side


def _axis_fit(xy, ks, h, f, box, cam, wall, W, D, hid=(None, None)):
    """A long thing of its kind's footprint (scaled to its seen height, within SIDE_K) facing f, its back to its wall:
    (its match with its box, size, where). hid: where a nearer thing's box covers this one's left or right side; the
    block is matched only on what shows past it (a bunk's near end hidden behind the other bunk, its box ends there)."""
    import blocks as BK
    # (its kind's own size: a bunk's frame seen 0.8 m tall is no shorter a bed than one with a headboard)
    size = [float(ks[0]), float(ks[1]), h]
    ext = (size[0], size[1]) if f[0] == 0 else (size[1], size[0])              # (its extent along x, along y)
    best = (0.0, size, [float(xy[0]), float(xy[1])])
    # (slid along its wall to where it matches best: with one end hidden, its seen middle is not its middle)
    for step in range(-TURN_SLIDE_N, TURN_SLIDE_N + 1):
        pos = [float(xy[0]), float(xy[1])]
        if wall in WALL_SIDE and W and D:
            ax, sg = WALL_SIDE[wall]
            pos[ax] = sg * ((W, D)[ax] / 2 - ext[ax] / 2 - 0.02)
            pos[1 - ax] += step * TURN_SLIDE_M
        else:
            pos[0] += step * TURN_SLIDE_M
        sb = BK.seen_box(cam, pos, size, f)
        if not sb:
            continue
        sb = [max(sb[0], hid[0]) if hid[0] is not None else sb[0], sb[1],
              min(sb[2], hid[1]) if hid[1] is not None else sb[2], sb[3]]
        m = BK.iou(sb, box)
        if m > best[0]:
            best = (m, size, pos)
    return best


def _hidden_sides(pid, box, boxes):
    """Where nearer things' boxes (their bottoms lower in the picture) cover this box's left or right edge: the
    picture x past which it is hidden on each side, or None."""
    left = right = None
    for k, b in (boxes or {}).items():
        if k == pid or not b or float(b[3]) <= float(box[3]) or float(b[1]) >= float(box[3]):
            continue
        if float(b[0]) <= float(box[0]) + 0.01 < float(b[2]) <= float(box[2]):
            left = max(left or 0.0, float(b[2]))
        if float(box[0]) <= float(b[0]) < float(box[2]) - 0.01 <= float(b[2]):
            right = min(right if right is not None else 1.0, float(b[0]))
    return left, right


def turned_to_drawing(q: dict, depth: dict | None, wall, W: float, D: float) -> dict:
    """A long thing (a bed, a bench, a sofa) stood the way round its drawing shows it: of its two ways (its length
    into the room, or across it), the one whose block, seen from the drawing's own camera, matches its box in the
    drawing better, by TURN_GAIN (12-04: the quarters' second bunk, along the back wall in its drawing, was built
    facing the camera, its length into the room, behind the first; and the first lay across the room)."""
    kd_ = L.PK.get(q.get("kind")) or {}
    ks = kd_.get("size_m")
    box = ((depth or {}).get("boxes") or {}).get(q.get("id"))
    if (not ks or len(ks) < 3 or kd_.get("placement") != "floor" or q.get("kind") in NO_TURN or not box
            or isinstance(q.get("hangs_m"), (int, float)) or not q.get("_seen_size_m")
            or float(ks[1]) < LONG_K * float(ks[0]) or not (depth or {}).get("camera")):
        return q
    import blocks as BK
    cam = BK.camera(depth)
    xy, h = q["at_xy"], float(q["_seen_size_m"][2])
    ways = {"y": [0.0, -1.0], "x": [-1.0 if float(xy[0]) > 0 else 1.0, 0.0]}
    now = "x" if abs(float((q.get("facing_xy") or [0.0, -1.0])[0])) > 0.5 else "y"
    hid = _hidden_sides(q.get("id"), box, (depth or {}).get("boxes"))
    fit = {a: _axis_fit(xy, ks, h, f, box, cam, wall, W, D, hid) for a, f in ways.items()}
    other = "x" if now == "y" else "y"
    if fit[other][0] < fit[now][0] + TURN_GAIN:
        return q
    _, size, pos = fit[other]
    return dict(q, facing_xy=ways[other], _seen_size_m=[round(v, 3) for v in size],
                at_xy=[round(v, 3) for v in pos], _turned=round(fit[other][0], 3))


PLAN_BIG_K = 2.0     # a plan-sized piece is measured no bigger than this many times the plan's size


def measured_pieces(pieces: list, depth: dict | None) -> list:
    """Each piece where its drawing has it, as big as it shows it (concept_depth "things": "spec:<id>" with "xy",
    "facing", "size_m", "against"): the plan's spots and sizes were the language model's guesses."""
    th = (depth or {}).get("things") or {}
    W, D = [float(v) for v in ((depth or {}).get("room_m") or [0, 0])[:2]]
    out = []
    moved = {}                                     # (id: (where the plan had it, where the drawing has it))
    hung = (depth or {}).get("off_floor") or {}
    for p in pieces:
        t = th.get(f"spec:{p.get('id')}")
        hg = hung.get(f"spec:{p.get('id')}") or {}
        if not t and isinstance(hg.get("hangs_m"), (int, float)) and hg.get("xy") and hg.get("size_m") \
                and p.get("kind") not in ("terrain", "window"):
            # a thing the drawing shows up on a wall hangs there, as high and as big as it shows it (the quarters'
            # wall locker, measured hung 1.25 m up its wall, stood on the floor at the plan's spot, 12-04)
            w_, _, h_ = (float(v) for v in hg["size_m"][:3])
            out.append(dict(p, at_xy=[round(float(v), 3) for v in hg["xy"][:2]], hangs_m=round(float(hg["hangs_m"]), 3),
                            _seen_size_m=[round(w_, 3), round(max(0.15, min(HUNG_DEEP_M, 0.6 * w_)), 3), round(h_, 3)],
                            _measured=True))
            continue
        if not t or not t.get("xy") or p.get("kind") == "terrain":
            out.append(p)
            continue
        xy = [float(v) for v in t["xy"][:2]]
        sz = [float(v) for v in (t.get("size_m") or [0.6, 0.6, 1.0])]
        # a thing the drawing has against a wall stands at that wall, its back to it: its foot hidden behind what
        # stands before it, the floor under its box's bottom was nearer than it (the study's fireplace stood in the
        # middle of the room, behind its desk, 12-04)
        wall = t.get("against") if t.get("against") in WALL_SIDE else None
        bx0 = ((depth or {}).get("boxes") or {}).get(p.get("id"))
        if wall in ("east", "west") and bx0 and SIDE_MIDDLE[0] < (float(bx0[0]) + float(bx0[2])) / 2 < SIDE_MIDDLE[1]:
            # (a thing against a side wall is seen at that side of the picture: one in its middle is not, whatever
            # the measure says; the forge's hearth, at the back wall in the middle of its drawing, was stood against
            # the east wall, 12-04)
            wall = None
        if wall and W and D:
            ax, sg = WALL_SIDE[wall]
            half = (W, D)[ax] / 2
            deep = min(sz[1], 1.0)                  # (its depth off the wall: a kind's ratio can make it deep)
            xy[ax] = round(sg * (half - deep / 2 - 0.02), 3)
        q = dict(p, at_xy=[round(v, 3) for v in xy], _measured=True,
                 **({"_plan_xy": [float(v) for v in p["at_xy"][:2]]} if p.get("at_xy") else {}))
        if isinstance(q.get("hangs_m"), (int, float)) and not t.get("raised_m") and p.get("kind") != "window":
            # the drawing has it down to the floor: the plan's hanging height is dropped (the quarters' curtain, hung
            # from 2 m by the plan and 2.5 m long, showed half a metre of itself under the ceiling, 12-04)
            q.pop("hangs_m")
        if p.get("at_xy") and p.get("at_z") is None:
            moved[p.get("id")] = (list(p["at_xy"][:2]), q["at_xy"])
        if t.get("facing"):
            q["facing_xy"] = [round(float(v), 3) for v in t["facing"][:2]]
        fc = ((depth or {}).get("facings") or {}).get(p.get("id"))
        # (turned as the drawing has it, a seat against a wall too, unless that turns it into its wall: the study's
        # armchair, before its side bookcase, angled toward the fire, was built square to the eye, 12-04)
        if fc and (not wall or float(fc[WALL_SIDE[wall][0]]) * -WALL_SIDE[wall][1] > 0):
            q["facing_xy"] = [round(float(v), 3) for v in fc]
        if t.get("size_m") and len(t["size_m"]) == 3:
            q["_seen_size_m"] = [round(float(v), 3) for v in t["size_m"]]
            ps = p.get("_plan_size_m")
            if isinstance(ps, list) and len(ps) == 3 and min(ps) > 0:
                # (no more than PLAN_BIG_K times what the plan sized it: its box held more than it. The stable's
                # 0.4 m manger trough, boxed with the stall and gate behind it, stood a 1.9 m crate, 12-05)
                foot = PLAN_BIG_K * max(float(ps[0]), float(ps[1]))
                q["_seen_size_m"] = [round(min(q["_seen_size_m"][0], foot), 3), round(min(q["_seen_size_m"][1], foot), 3),
                                     round(min(q["_seen_size_m"][2], PLAN_BIG_K * float(ps[2])), 3)]
            if isinstance(t.get("raised_m"), (int, float)) and \
                    (L.PK.get(p.get("kind")) or {}).get("placement") == "floor":
                # a thing that stands on the floor stands on it, its foot hidden behind what is before it: its height
                # from the floor to its measured top (the study's bookcases, behind its armchair and desk, were
                # measured standing 0.7 m up and 1.3 m tall; in its drawing they reach nearly to its ceiling, 12-04)
                ks0 = (L.PK.get(p.get("kind")) or {}).get("size_m") or []
                hh = q["_seen_size_m"][2] + float(t["raised_m"])
                # (... but no taller than its kind stands, by RAISED_TALL_K: the quarters' table, its gap under it taken
                # for a hidden foot, stood 1.2 m tall, 12-04)
                if len(ks0) < 3 or hh <= RAISED_TALL_K * float(ks0[2]):
                    q["_seen_size_m"][2] = round(hh, 3)
            ks = (L.PK.get(p.get("kind")) or {}).get("size_m")
            if wall in ("east", "west") and p.get("kind") != "work_piece" and ks and len(ks) >= 3 and float(ks[2]) > 0:
                # seen near edge on, a thing against a side wall gives its height and no footprint: its kind's, to that
                # height (the study's side bookcase was measured 0.41 by 0.18 m; no shape fitted it, and it was left
                # out of its set, 12-04)
                # (scaled by its height within SIDE_K: a fold-down table measured with the half metre it is raised
                # off the floor came out 2.3 by 1.5 m, 12-04)
                k_ = min(max(q["_seen_size_m"][2] / float(ks[2]), SIDE_K[0]), SIDE_K[1])
                was_w = q["_seen_size_m"][0]
                q["_seen_size_m"][:2] = [round(float(ks[0]) * k_, 3), round(float(ks[1]) * k_, 3)]
                bx_ = ((depth or {}).get("boxes") or {}).get(p.get("id"))
                if bx_ and (float(bx_[0]) <= EDGE_SHARE or float(bx_[2]) >= 1.0 - EDGE_SHARE):
                    # cut by the picture's edge, the drawing shows its far end: it keeps that end and grows toward the
                    # eye, out of the picture (grown about its seen middle, the study's side bookcase stood out into the
                    # room before its armchair, 12-04)
                    q["at_xy"][1] = round(q["at_xy"][1] - max(0.0, q["_seen_size_m"][0] - was_w) / 2, 3)
                if W and D:                         # (its back to the wall at that depth)
                    ax, sg = WALL_SIDE[wall]
                    q["at_xy"][ax] = round(sg * ((W, D)[ax] / 2 - min(q["_seen_size_m"][1], 1.0) / 2 - 0.02), 3)
            if p.get("kind") == "work_piece":
                # (its depth is no measure, only its kind's ratio: no deeper than WORK_DEEP_K of its width)
                q["_seen_size_m"][1] = round(min(q["_seen_size_m"][1], WORK_DEEP_K * q["_seen_size_m"][0]), 3)
                q["longest_m"] = round(max(float(v) for v in t["size_m"]), 2)
        if not fc:
            q = turned_to_drawing(q, depth, wall, W, D)
        out.append(q)
    # a thing the drawing was not measured for (its box shared, or not seen) moves with the measured thing the plan
    # stood it nearest, as far as that one moved: the study's desk chair, its box the armchair's, stayed at the
    # plan's spot out of the drawing's view while its desk moved to where the drawing has it (12-04)
    fin = []
    for p in out:
        # (a thing measured itself keeps its own place: the quarters' wall lamp, measured hung on its wall, followed
        # the locker it hung nearest and was hung over it, 12-04)
        if p.get("id") in moved or not p.get("at_xy") or p.get("at_z") is not None or not moved or p.get("_measured"):
            fin.append(p)
            continue
        here = [float(v) for v in p["at_xy"][:2]]
        d_, k_ = min((math.dist(here, a), k) for k, (a, _) in moved.items())
        if d_ > FOLLOW_M:
            fin.append(p)
            continue
        a, b = moved[k_]
        fin.append(clear_of(dict(p, at_xy=[round(here[0] + b[0] - a[0], 3), round(here[1] + b[1] - a[1], 3)]),
                            [q for q in out if q.get("_measured")], W, D))
    out = stood_on(fin, depth)
    return out


ON_TOP_LEAST_M = 0.2     # a measured thing raised this much, its box inside another's that reaches lower...
ON_TOP_INSIDE = 0.85     # ... by this share of its width, its bottom resting in that box, stands on it


def stood_on(pieces: list, depth: dict | None) -> list:
    """A measured thing raised off the floor whose box in the drawing lies inside another measured thing's box that
    reaches lower stands on that thing, at its measured height ("at_z"), and the thing under it is that tall (12-04:
    the forge's anvil, measured 0.38 m up on its block, both boxed as one, stood on the floor at the block's spot,
    and the room could not lay it out)."""
    th = (depth or {}).get("things") or {}
    bx = (depth or {}).get("boxes") or {}
    by_id = {p.get("id"): p for p in pieces}
    under = {}
    out = []
    for p in pieces:
        t, b = th.get(f"spec:{p.get('id')}") or {}, bx.get(p.get("id"))
        z = t.get("raised_m")
        if not p.get("_measured") or not b or not isinstance(z, (int, float)) or z < ON_TOP_LEAST_M \
                or p.get("at_z") is not None or isinstance(p.get("hangs_m"), (int, float)):
            out.append(p)
            continue
        host = None
        for k, o in bx.items():
            if k == p.get("id") or not o or k not in by_id or not by_id[k].get("_measured"):
                continue
            # (across, its box within the other's; down, its bottom resting within the other's, the other reaching
            # lower: the forge's bellows, its top above the bench's box, lay on the floor before the camera)
            ov = max(0.0, min(b[2], o[2]) - max(b[0], o[0])) / max(1e-6, b[2] - b[0])
            if ov >= ON_TOP_INSIDE and o[1] < b[3] < o[3] - 0.3 * (b[3] - b[1]):
                host = k
                break
        if not host:
            out.append(p)
            continue
        under[host] = float(z)
        q = dict(p, at_xy=list(by_id[host].get("at_xy") or p["at_xy"]), at_z=round(float(z), 3), _stands_on=host)
        if len(q.get("_seen_size_m") or []) == 3 and len(t.get("size_m") or []) == 3:
            # (its own measured height: no foot of it is hidden, it stands on top)
            q["_seen_size_m"] = [*q["_seen_size_m"][:2], round(float(t["size_m"][2]), 3)]
        out.append(q)
    return [dict(p, _seen_size_m=[*p["_seen_size_m"][:2], round(min(float(p["_seen_size_m"][2]), under[p["id"]]), 3)])
            if p.get("id") in under and len(p.get("_seen_size_m") or []) == 3 else p for p in out]


CURTAIN_OVERLAP_M = 0.1  # a curtain panel covers this much of its window's edge, the glass clear between the pair
CURTAIN_OVER_M = 0.3     # ... and from a rod this far above the window's head, to the floor
CURTAIN_W_M = 0.45       # a drawn-back curtain panel's width
CURTAIN_WORDS = "a single curtain panel, gathered and tied back to one side, hanging from rings"


def curtains_at_windows(pieces: list, plan: dict) -> list:
    """Each window of the room with a curtain drawn back on either side of it, made as the room's own curtain is
    (twins of it, as many as are wanted): placed one by one where the plan or the drawing's measure had them, the
    study's two curtains hung both on one wall, one before its back wall, its other window bare (12-04)."""
    rooms = [p for p in plan.get("parts") or [] if p.get("kind") == "room" and isinstance(p.get("size_m"), list)]
    cur = [p for p in pieces if p.get("kind") == "curtain" or
           (p.get("kind") == "work_piece" and re.search(r"curtain|drape", str(p.get("look") or ""), re.I))]
    if not rooms or not cur:
        return pieces
    W, D = (float(v) for v in rooms[0]["size_m"][:2])
    wins = [w for w in rooms[0].get("windows") or [] if w.get("side") in ("north", "east", "west")]
    if not wins:
        return pieces
    slots = []
    for w in wins:
        a, half = float(w.get("at_m") or 0.0), float(w.get("width_m") or 1.0) / 2 + CURTAIN_W_M / 2 - CURTAIN_OVERLAP_M
        for sg in (-1.0, 1.0):
            if w["side"] == "north":
                slots.append(([round(a + sg * half, 3), round(D / 2 - 0.12, 3)], [0.0, -1.0]))
            else:
                x = -W / 2 + 0.12 if w["side"] == "west" else W / 2 - 0.12
                slots.append(([round(x, 3), round(a + sg * half, 3)], [1.0 if w["side"] == "west" else -1.0, 0.0]))
    first, out, n = cur[0], [p for p in pieces if p not in cur], 0
    # (as tall as from the floor to a rod over the window's head, as wide as a drawn-back curtain: a pair
    # framing it, the same curtain mirrored)
    head = max(float(w.get("z_m") or 1.0) + float(w.get("height_m") or 1.5) for w in wins)
    H = float(rooms[0]["size_m"][2]) if len(rooms[0]["size_m"]) > 2 else 3.0
    tall = round(min(H - 0.05, head + CURTAIN_OVER_M), 3)
    for k, (xy, f_) in enumerate(slots):
        base = cur[k] if k < len(cur) else dict(first, id=f"{first['id']}x{k}", _twin_of=first["id"])
        # (one panel, drawn alone from words: a curtain shaped from the sheet, or asked for as "a curtain", came out
        # a whole dressing, both panels and the rod, 1-1.3 m wide, and two of them hid each window, 12-04)
        said_ = (first.get("look") or "").split(";")
        words_ = CURTAIN_WORDS + (", " + said_[0].split(",", 1)[1].strip() if "," in said_[0] else "")
        out.append(dict({k: v for k, v in base.items() if k != "source"}, at_xy=xy, facing_xy=f_,
                        look=words_ + (";" + said_[1] if len(said_) > 1 else ""),
                        _seen_size_m=[CURTAIN_W_M, 0.2, tall], longest_m=tall, _fit_lo=0.25))
        n += 1
    return out


def mirrored_twins(pieces: list, depth: dict | None) -> list:
    """A twin the drawing was not measured for stands as its measured twin's mirror: on the same wall, facing as
    it does, across the line down the middle of what stands between them (a fireplace on that wall, else the room's
    middle). A pair in a drawn room is drawn as a pair: the study's bookcases flank its fireplace on the back wall;
    the second, placed by the plan's guess, stood on the side wall (12-04)."""
    th = (depth or {}).get("things") or {}
    if not th:
        return pieces
    by_id = {p.get("id"): p for p in pieces}
    out = []
    for p in pieces:
        tw = by_id.get(p.get("_twin_of"))
        if not tw or f"spec:{p.get('id')}" in th or f"spec:{tw.get('id')}" not in th or not tw.get("at_xy"):
            out.append(p)
            continue
        f_ = [float(v) for v in (tw.get("facing_xy") or [0.0, -1.0])[:2]]
        ax = 0 if abs(f_[1]) >= abs(f_[0]) else 1                   # (along its wall: x for a back wall)
        # the middle between them: a fireplace on its wall, else the room's middle
        fire = next((q for q in pieces if re.search(r"fireplace|hearth|chimney", str(q.get("look") or ""), re.I)
                     and q.get("at_xy") and abs(float(q["at_xy"][1 - ax]) - float(tw["at_xy"][1 - ax])) < 1.0), None)
        mid = float(fire["at_xy"][ax]) if fire else 0.0
        xy = list(tw["at_xy"][:2])
        xy[ax] = round(2 * mid - float(xy[ax]), 3)
        out.append(dict(p, at_xy=xy, facing_xy=list(tw.get("facing_xy") or f_)))
    return out


DESK_KINDS = ("writing_desk", "desk", "bureau")
CHAIR_TUCK_M = 0.35          # a desk's chair stands this far out from the desk's working side (to its middle)


def desk_chairs(pieces: list) -> list:
    """A desk's chair (a "desk_chair" near a desk) drawn up to the desk's working side, the side away from where
    the desk faces, facing as the desk does: the sitter looks out over it. (12-04: the study's desk chair stood
    before its desk, between it and the eye; in its drawing it stands behind.)"""
    desks = [p for p in pieces if p.get("kind") in DESK_KINDS and p.get("at_xy") and p.get("facing_xy")]
    if not desks:
        return pieces
    out = []
    for p in pieces:
        if p.get("kind") != "desk_chair" or not p.get("at_xy") or p.get("_measured"):   # (the drawing's, else)
            out.append(p)
            continue
        dk = min(desks, key=lambda q: math.dist(q["at_xy"][:2], p["at_xy"][:2]))
        if math.dist(dk["at_xy"][:2], p["at_xy"][:2]) > FOLLOW_M:
            out.append(p)
            continue
        f_ = [float(v) for v in dk["facing_xy"][:2]]
        deep = float((dk.get("_seen_size_m") or [0, 0.8])[1]) / 2 + CHAIR_TUCK_M
        out.append(dict(p, at_xy=[round(dk["at_xy"][0] - f_[0] * deep, 3), round(dk["at_xy"][1] - f_[1] * deep, 3)],
                        facing_xy=f_))
    return out


WORN_FILL_K = 6000          # a room whose walls wear their drawing is lit near white
SHEET_K = (2700, 7500)       # a room's fill light is kept between these, its drawing's own light's colour


def sheet_kelvin(png) -> int | None:
    """The colour of a drawn room's light, as its drawing has it: its middle red over its middle blue, as a colour
    temperature (a grey drawing near daylight's, a warm one toward a lamp's). (12-04: the space quarters, grey steel
    in their drawing, were lit by a warm fill and stood beige.) None without the drawing."""
    try:
        from PIL import Image, ImageStat
        st = ImageStat.Stat(Image.open(png).convert("RGB").resize((96, 54)))
    except Exception:                    # noqa: BLE001  (no drawing: the fill's own colour)
        return None
    r, _, b = st.median
    rb = (r + 1.0) / (b + 1.0)
    return int(max(SHEET_K[0], min(SHEET_K[1], 6500 - (rb - 1.0) * 6000)))


def bare_walls(plan: dict, sp: dict, depth: dict | None) -> dict:
    """A drawn room's walls wear their drawing's own wall: the evenest patch of its upper wall that none of the
    things the drawing shows stands over (their boxes, the windows'), cut into a tile (scenes/world_land.py
    free_patch). Its plan's finish otherwise."""
    bx = (depth or {}).get("boxes") or {}
    png = sp.get("_sheet_png")
    mats = plan.get("materials") or {}
    if not bx or not png or not Path(png).exists() or "room_wall" not in mats:
        return plan
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scenes"))
    import world_land as WLD
    rooms = [p for p in plan.get("parts") or [] if p.get("kind") == "room"]
    H = float(rooms[0]["size_m"][2]) if rooms and len(rooms[0].get("size_m") or []) > 2 else 3.0
    sd = Path(png).with_name("world_sheet.said.txt")
    said = sd.read_text() if sd.exists() else ""
    # (the wall's patch near the colour its words name, as the floor's: the study's wall was cut from the sky in a
    # window at the picture's edge that no box covered, and its walls were papered off-white, 12-04)
    got = WLD.free_patch(png, WLD.ROOM_PARTS_WALL_BAND, list(bx.values()),
                         Path(png).with_name("world_sheet_swatches") / "wall_free.png",
                         near=WLD.said_colour(said, "wall") if said else None)
    mats = dict(mats)
    # (its wall and floor drawn alone as surfaces from the drawing, story_keys sheet_surfaces: worn before a cut patch)
    drawn = {k: Path(png).with_name("world_sheet_swatches") / f"{k}_tile.png" for k in ("wall", "floor")}
    if drawn["wall"].exists():
        got = (drawn["wall"], None)
    if got:
        m = SURFACE_TILE_M if got[1] is None else max(0.6, got[1] / WLD.ROOM_WALL_SHARE * H)
        wall = dict(mats["room_wall"], preset="picture", texture=str(got[0]), tile_m=round(m, 2))
        if got[1] is None:               # (a surface drawn as a seamless tile is worn as drawn: TILE_MIX)
            wall["mix"] = TILE_MIX
        wall.pop("color", None)
        mats["room_wall"] = wall
    # ... and its floor the drawing's own bare floor, where nothing stands (the quarters' grey waxed boards were laid
    # as orange planks: a floor's named wood stood for its colour, 12-04)
    near = WLD.said_colour(said, "floor") if said else None
    # (a ceiling the drawing's words finish "as the walls" wears the walls': the quarters' was a brown guess, 12-04)
    if got and "room_roof" in mats and re.search(r"\bas the walls?\b", WLD.said_statement(said, "roof")):
        mats["room_roof"] = dict(mats["room_wall"])
    fl = WLD.free_patch(png, FLOOR_BAND, list(bx.values()), Path(png).with_name("world_sheet_swatches") / "floor_free.png",
                        near=near)
    if drawn["floor"].exists():
        fl = (drawn["floor"], None)
    if fl and "room_floor" in mats and (fl[1] is None or not mats["room_floor"].get("texture")):
        floor = dict(mats["room_floor"], preset="picture", texture=str(fl[0]),
                     tile_m=SURFACE_TILE_M if fl[1] is None else FLOOR_TILE_M)
        if fl[1] is None:
            floor["mix"] = TILE_MIX
        floor.pop("color", None)
        mats["room_floor"] = floor
    return dict(plan, materials=mats)


SURFACE_TILE_M = 4.0                 # a drawn surface's tile (two metres drawn, mirrored two by two) to a repeat
TILE_MIX = 0.0                       # ... worn as it is drawn: none of itself read again larger mixed in (the engine's
#                                      break of a cut patch's repeat, ue/set_materials.py PICTURE_MIX, which left a
#                                      rubble wall's tile no stone and a plank floor's no board, 12-26)
FLOOR_BAND = (0.1, 0.9, 0.72, 1.0)   # where a room's sheet shows its floor (x from, x to, y from, y to)
FLOOR_TILE_M = 1.2                   # its patch laid this many metres to a repeat


DRESS_KINDS = {"garland", "lights", "lamp", "lantern", "jars", "sheaf", "cover", "banner", "flags"}


def _said_words(txt: str) -> set:
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z]+", txt.lower())}


def drawn_dressing(plan: dict, sp: dict) -> dict:
    """A drawn room's plan less its dressing the drawing does not show: a part of a dressing kind (a garland, a
    torch, a string of lights) stays only when the drawing's words name it, by the last word of its name (the thing
    it is: a "west wall torch" is a torch, whatever the drawing says of its walls).
    (12-05: the stable's plan hung a "greenery garland" of green and red balls across it, and torches and a lantern
    on its walls, none in its drawing, whose lamps are a row of clay dishes on a chain.)"""
    said = " ".join(str(x) for x in (sp.get("_sheet_shows") or []))
    sd = Path(str(sp.get("_sheet_png") or "")).with_name("world_sheet.said.txt") if sp.get("_sheet_png") else None
    if sd and sd.exists():
        said += " " + sd.read_text()
    if not said.strip():
        return plan
    have = _said_words(said)
    def pole_said(p) -> bool:
        # (a post or a beam stays when the drawing's words name it, by its own noun (its last word but for where it is): the
        # stable's "rope tie ring post" stood floor to roof before the camera, in a drawing with no post, 12-06)
        w = [x for x in re.findall(r"[a-z]+", str(p.get("name") or "").lower()) if x not in WHERE_WORDS]
        return bool(w and _said_words(w[-1]) & have)
    keep = [p for p in plan.get("parts") or []
            if (pole_said(p) if p.get("kind") == "pole" else p.get("kind") not in DRESS_KINDS
                or _said_words((re.findall(r"[a-z]+", str(p.get("name") or "").lower()) or [""])[-1]) & have)]
    return dict(plan, parts=keep)


HUNG_KINDS = {"garland", "lights", "flags"}     # what is strung up to dress a place


def drawn_hangings(plan: dict, sp: dict) -> dict:
    """A place in the open built from its drawing, less what its plan strings up that the drawing does not show: a
    garland, a string of lights or of flags stays only when the drawing's words name one (by its kind, by the last
    word of its name, or as greenery hung up: a wreath, a festoon, bunting). Its other things are the plan's own
    (the land's cover, its sheaves and posts are not judged by a word).
    (12-26: the shepherds' fields, drawn with a banner, a lantern and a fire, were hung with two garlands of
    greenery and red berries between posts, in Roman Judea: the plan's own, for a Christmas song.)"""
    said = " ".join(str(x) for x in (sp.get("_sheet_shows") or []))
    sd = Path(str(sp.get("_sheet_png") or "")).with_name("world_sheet.said.txt") if sp.get("_sheet_png") else None
    if sd and sd.exists():
        said += " " + sd.read_text()
    if not said.strip():
        return plan
    have = _said_words(said)
    def shown(p) -> bool:
        k = str(p.get("kind"))
        if k not in HUNG_KINDS:
            return True
        last = (re.findall(r"[a-z]+", str(p.get("name") or "").lower()) or [""])[-1]
        return bool(_said_words(k) & have or _said_words(last) & have
                    or (k == "garland" and re.search(HUNG_GREEN_RX, said, re.I)))
    keep = [p for p in plan.get("parts") or [] if shown(p)]
    gone = len(plan.get("parts") or []) - len(keep)
    if gone:
        print(f"  hung dressing: {gone} of the plan's left out (its drawing shows none)", flush=True)
    return dict(plan, parts=keep)


SAID_VOICES = 3            # the drawing's own words for its things' sizes set its scale when this many speak ...
SAID_SCALE = (0.35, 2.5)   # ... by a factor kept within this ...
SAID_OFF = 0.1             # ... and only when it is off by more than this
FIT_FLOOR_M = 0.05         # a fitted thing whose bottom is this near the floor stands on it; higher, it hangs there


def scaled(depth: dict, k: float) -> dict:
    """A drawing's measure with every length of it multiplied by k (the room, its things, the hung ones, the eye and
    the camera)."""
    def xs(v):
        return [round(float(x) * k, 3) for x in v] if isinstance(v, list) else v
    def thing(t):
        t = dict(t)
        for key in ("xy", "size_m"):
            if isinstance(t.get(key), list):
                t[key] = xs(t[key])
        for key in ("raised_m", "hangs_m", "at_m"):
            if isinstance(t.get(key), (int, float)):
                t[key] = round(float(t[key]) * k, 3)
        return t
    out = dict(depth, room_m=xs(depth.get("room_m")), eye=xs(depth.get("eye")) if depth.get("eye") else depth.get("eye"),
               things={n: thing(t) for n, t in (depth.get("things") or {}).items()},
               off_floor={n: thing(t) for n, t in (depth.get("off_floor") or {}).items()},
               _rescaled=round(float(depth.get("_rescaled") or 1.0) * k, 3))
    if isinstance(depth.get("camera"), dict) and depth["camera"].get("scale"):
        out["camera"] = dict(depth["camera"], scale=float(depth["camera"]["scale"]) * k)
    return out


def fit_scaled(fit: dict | None, k: float) -> dict | None:
    """The things' fits (img3d/sheet_fit.py) with every length multiplied by k."""
    if not fit or abs(k - 1.0) < 1e-6:
        return fit
    return dict(fit, things={n: dict(t, xy=[round(float(v) * k, 3) for v in t["xy"]], z=round(float(t["z"]) * k, 3),
                                     size_m=[round(float(v) * k, 3) for v in t["size_m"]])
                             for n, t in (fit.get("things") or {}).items()})


def said_scale(depth: dict | None, fit: dict | None) -> float | None:
    """By how much a drawing's measure is off, by the drawing's own words for its things: each thing the sheet was
    read to show with a size ("about 2 m tall") against the size it was measured (its fit's, else the measure's),
    the middle of them (1.0 when it is off by under SAID_OFF). None when fewer than SAID_VOICES speak. (The depth model's metres are near, not exact; the
    scale was set by rules before: a door 2 m high, the kinds' usual sizes, the room's kind's least. The quarters'
    round hatch, taken for a door, made its cabin 6.8 m wide with a bunk 3.4 m high, 12-05.)"""
    by = {}
    for t in (depth or {}).get("drawn") or []:
        if not isinstance(t.get("said_m"), (int, float)) or t["said_m"] <= 0:
            continue
        key = t.get("of") or t.get("id")
        sz = ((fit or {}).get("things") or {}).get(key, {}).get("size_m") or \
            ((depth.get("things") or {}).get(f"spec:{key}") or {}).get("size_m") or \
            ((depth.get("off_floor") or {}).get(f"spec:{key}") or {}).get("size_m")
        if not sz or len(sz) != 3:
            continue
        got = float(sz[2]) if t.get("said_dim") == "h" else max(float(v) for v in sz)
        if got > 0.02:
            by.setdefault(str(t.get("name")), []).append(float(t["said_m"]) / got)
    # (one voice a name, the middle of its things: the king's hall's four small windows, each said "about 1 m
    # tall", outvoted its throne and its tables and the hall stood two and a half times its size, 12-06)
    ks = [sorted(v)[(len(v) - 1) // 2] for v in by.values()]
    if len(ks) < SAID_VOICES:
        return None
    k = sorted(ks)[(len(ks) - 1) // 2]
    k = min(max(k, SAID_SCALE[0]), SAID_SCALE[1])
    return k if abs(k - 1.0) > SAID_OFF else 1.0


MANY_FROM = 3           # this many drawn things of one name are one thing made once


def drawn_pieces(sp: dict, depth: dict | None, sources: dict | None) -> list:
    """The things the place's drawing shows that are no piece of the story's or of the plan's (scenes/concept.py
    drawn_things: no "of", lying "on" no other thing), each a piece made from its own picture cut from the drawing:
    the room holds what its drawing holds."""
    have = {p.get("id") for p in sp.get("pieces") or []}
    per = str(sp.get("period_words") or "").strip()
    out = []
    # (the many of one name are one thing made once, from the largest of their pictures, and stood at each of their
    # places: a row of seven hanging lamps was seven lamps made one by one, each a little unlike the others, and a
    # wall of twelve lockers would be twelve, 12-06)
    groups = {}
    for t in (depth or {}).get("drawn") or []:
        if not (t.get("of") or t.get("on")) and (sources or {}).get(t.get("id")) and t.get("box"):
            groups.setdefault(str(t.get("name")), []).append(t)
    one = {nm: (sources or {}).get(max(g, key=lambda t: (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]))["id"])
           for nm, g in groups.items() if len(g) >= MANY_FROM}
    for t in (depth or {}).get("drawn") or []:
        src = one.get(str(t.get("name"))) or (sources or {}).get(t.get("id"))
        if t.get("of") or t.get("on") or t.get("id") in have or not src or not Path(str(src)).exists():
            continue
        look = str(t["name"]) + (f", {t['words']}" if t.get("words") else "") + (f"; {per}" if per else "")
        out.append({"id": t["id"], "kind": "work_piece", "look": look, "phrases": [], "against": "free",
                    "longest_m": float(t.get("said_m") or 1.0), "source": str(src), "_drawn": True, "_real": True})
    return out


# the plan's plain solids that the drawing's own things stand for (stalls: a row of partitions, posts and troughs
# guessed along a wall; a stable whose drawing has none had a post standing in the middle of its floor, 12-05)
# (and its dressing: a string of lights, a lantern, a garland the plan hung by its words. The stable's drawn lamps,
# each made from its picture, hung beside the plan's own string of lamps, whose ends, above the measured roof, each
# stood on a post from the floor, 12-06. The light is the drawn lights' then, drawn_lights)
DRAWN_STANDS_FOR = ("block", "stalls", "garland", "lights", "lamp", "lantern", "jars", "sheaf", "banner", "flags") \
    + PROP_KINDS
WHERE_WORDS = {"left", "right", "north", "south", "east", "west", "upper", "lower", "mid", "middle", "far", "near",
               "back", "front", "centre", "center", "top", "bottom"}
DRAWN_LEAST = 3                                # ... once the drawing has given this many things of its own
ROOM_OWN_WORDS = re.compile(r"\b(walls?|floors?|ceilings?|roofs?|beams?|rafters?|truss(?:es)?|arch(?:es)?|pillars?|"
                            r"columns?|steps?|stairs?|dais|platform|chimney|breast|hood|alcove|ledge|loft|gallery)\b")


def plan_less_drawn(plan: dict, depth: dict | None, sources: dict | None) -> dict:
    """The plan without the plain solids that stand for things (a block, a barrel, a bench: not the room's own
    parts, a dais, a beam, a chimney breast), once the drawing has given its own things: the drawing is the list of
    what the room holds, each thing made from its picture, and the plan's solids were the same things guessed from
    words. Both built, the quarters had its vent, its panel and its boots twice, once as grey boxes (12-05)."""
    made = [t for t in (depth or {}).get("drawn") or []
            if t.get("of") or t.get("on") or (sources or {}).get(t.get("id"))]
    if len(made) < DRAWN_LEAST:
        return plan
    def own(name) -> bool:
        # (by its own noun, its last word but for where it is: a "wall access panel" is a panel, a "dais step" a step)
        # (and before where it is said to stand: a "barrel near west wall" is a barrel, not a wall; so named, a
        # forge's barrel and its "bench along south wall" stayed as grey solids beside the drawing's things, 12-05)
        said = re.split(r"\b(?:near|along|on|at|by|against|in|under|over|beside|behind|before|above|below|of|to)\b",
                        str(name or "").lower(), 1)[0]
        w = [x for x in re.findall(r"[a-z]+", said) if x not in WHERE_WORDS]
        return bool(w and ROOM_OWN_WORDS.fullmatch(w[-1]))
    st = plan.get("stage_m") or [0, 0, 0]

    def far(p) -> bool:
        # (a tree well off the stage is the land's, not one of the things the drawing lists: it stays)
        at = p.get("at")
        return p.get("kind") == "tree" and isinstance(at, list) and len(at) >= 2 and \
            max(abs(at[0]) - float(st[0]) / 2, abs(at[1]) - float(st[1]) / 2) > PROP_NEAR_M
    parts = [p for p in plan.get("parts") or []
             if p.get("kind") not in DRAWN_STANDS_FOR or own(p.get("name")) or far(p)]
    return dict(plan, parts=parts)


def garlands_kept(plan: dict, was: list, pieces: list) -> dict:
    """The plan's garlands (`was`: as it had them before the drawing's things took their place, plan_less_drawn)
    back in the plan where no drawn garland stands as a piece after all: a cabin's three garlands along its beams
    were taken out for the drawing's one, whose model had no fit and was left out, and the cabin had none (12-15)."""
    if not was or any(p.get("kind") == "garland" for p in plan.get("parts") or []):
        return plan
    if any(re.search(HUNG_GREEN_RX, f"{q.get('kind') or ''} {q.get('called') or ''} {q.get('look') or ''}", re.I)
           for q in pieces or []):
        return plan
    return dict(plan, parts=list(plan.get("parts") or []) + [dict(g) for g in was])


HUNG_GREEN_RX = r"\b(garlands?|wreaths?|festoons?|swags?|bunting)\b"
HUNG_UNDER_M = 0.12        # a garland in a room hangs this far under its ceiling at the highest
HUNG_IN_M = 0.1            # ... and this far inside its walls


def hung_in_room(plan: dict) -> dict:
    """The plan's garlands inside the room as it is measured: under its ceiling and within its walls. Written for a
    room 2.4 m high, a cabin's garlands at 2.2 m hung above the 2.1 m ceiling its drawing measures (12-15)."""
    room = next((p for p in plan.get("parts") or [] if p.get("kind") == "room" and len(p.get("size_m") or []) >= 3), None)
    if not room:
        return plan
    c = [float(v) for v in (list(room.get("at") or [0, 0, 0]) + [0, 0, 0])[:3]]
    hx, hy, top = float(room["size_m"][0]) / 2 - HUNG_IN_M, float(room["size_m"][1]) / 2 - HUNG_IN_M, \
        c[2] + float(room["size_m"][2]) - HUNG_UNDER_M
    parts = []
    for p in plan.get("parts") or []:
        if p.get("kind") == "garland":
            p = dict(p)
            for k in ("at", "from", "to"):
                v = p.get(k)
                if isinstance(v, list) and len(v) >= 3:
                    p[k] = [round(max(c[0] - hx, min(c[0] + hx, float(v[0]))), 3),
                            round(max(c[1] - hy, min(c[1] + hy, float(v[1]))), 3),
                            round(min(top - float(p.get("thick_m") or 0.2) / 2, float(v[2])), 3)]
        parts.append(p)
    return dict(plan, parts=parts)


def drawn_first(fit: dict | None) -> bool:
    """Is the room stood by its drawing's own things (img3d/sheet_fit.py fitted DRAWN_LEAST of them or more)? The
    rules that stand or remake a kind of thing by words (a curtain at each window) are not for such a room."""
    return len((fit or {}).get("things") or {}) >= DRAWN_LEAST


OPENING_NAME = re.compile(r"\b(doorways?|doorframes?|archways?|passage(?:way)?s?|entrance(?:way)?s?)\b")
WINDOW_NAME = re.compile(r"\bwindows?\b")
FIT_SIDE = {"left": "west", "back": "north", "right": "east"}
DOORWAY_M = ((0.6, 3.0), (1.6, 3.2))     # a drawn doorway's width and height kept within these
DOORWAY_DARK = "doorway_dark"            # what stands in it: the dark beyond, set a little into the wall
DOORWAY_NITS = (8.0, 120.0)              # ... as its drawing shows it, this dim where the drawing has it black .. white


WINDOW_M = (0.3, 0.3)                    # a drawn window's width and height, at least
WINDOW_LIT = (0.35, 0.75)                # a window whose picture is this light on the whole lets in none .. all its light
WINDOW_PX = 96                           # its picture's dots to a metre, at least (and no more than 4 times that)


class _Eye:
    """A drawing's camera (img3d/concept_depth.py "camera"), in the room's own frame: x right, y from the eye, z up,
    the eye over its origin; the set's frame is the room's moved to the room's middle and scaled."""

    def __init__(self, depth: dict):
        cam = depth["camera"]
        self.fx, self.fy, self.cx, self.cy = (float(v) for v in cam["intr"])
        self.r, self.f, self.u = ([float(v) for v in a] for a in cam["axes"])
        self.d, self.k = float(cam["d"]), float(cam.get("scale") or 1.0)
        self.mx, self.my = float(cam["cx"]), float(cam["cy"])
        W, D, H = (float(v) for v in depth["room_m"][:3])
        self.H = H / self.k
        self.walls = {"west": ("x", self.mx - W / 2 / self.k), "east": ("x", self.mx + W / 2 / self.k),
                      "north": ("y", self.my + D / 2 / self.k)}

    def ray(self, u, v):
        c = ((u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0)
        return [sum(c[i] * a[i] for i in range(3)) for a in (self.r, self.f, self.u)]

    def hit(self, u, v, side):
        """Where a picture point's line of sight meets a wall's plane: (x, y, z, how far), or None."""
        ax, at = self.walls[side]
        dx, dy, dz = self.ray(u, v)
        den = dx if ax == "x" else dy
        t = at / den if abs(den) > 1e-9 else -1.0
        return (t * dx, t * dy, self.d + t * dz, t) if t > 0 else None

    def seen(self, q):
        """A point of the room in the picture (0..1 each way)."""
        p = [q[0] * self.r[i] + q[1] * self.f[i] + (q[2] - self.d) * self.u[i] for i in range(3)]
        return self.fx * p[0] / p[2] + self.cx, self.fy * p[1] / p[2] + self.cy


def wall_rect(box: list, depth: dict | None) -> dict | None:
    """A flat thing of a wall (a window), by its box in the drawing alone: the wall its middle is seen on, and its
    place on that wall in the set's frame: {"side", "at_m" (along the wall), "z_m" (its foot), "width_m",
    "height_m", "_quad" (its four corners in the picture: upper left, lower left, lower right, upper right, as the
    room sees the wall)}. None where its middle is seen on no wall. On a side wall a thing's near end is the taller
    in the picture: its height is read there."""
    if not box or not (depth or {}).get("camera") or not depth.get("room_m"):
        return None
    try:
        E = _Eye(depth)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    u0, v0, u1, v1 = (float(v) for v in box)
    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
    hits = {s_: E.hit(uc, vc, s_) for s_ in E.walls}
    hits = {s_: h for s_, h in hits.items() if h and -0.2 <= h[2] <= E.H + 0.2}
    if not hits:
        return None
    side = min(hits, key=lambda s_: hits[s_][3])
    a, b = E.hit(u0, vc, side), E.hit(u1, vc, side)
    if not a or not b:
        return None
    i = 0 if side == "north" else 1
    un = uc if side == "north" else (u0 if a[1] <= b[1] else u1)       # (a side wall: at its end nearer the eye)
    top, foot = E.hit(un, v0, side), E.hit(un, v1, side)
    if not top or not foot:
        return None
    lo, hi = sorted((a[i], b[i]))
    z0, z1 = max(0.0, min(foot[2], top[2])), min(E.H, max(foot[2], top[2]))
    if hi - lo <= 0.05 or z1 - z0 <= 0.05:
        return None
    mid = E.mx if side == "north" else E.my
    # (left to right as the room sees the wall: east on its back wall, toward the eye on its right, away on its left)
    l_, r_ = (lo, hi) if side in ("north", "west") else (hi, lo)
    at = E.walls[side][1]
    pt = (lambda al, z: (al, at, z)) if side == "north" else (lambda al, z: (at, al, z))
    quad = [E.seen(pt(l_, z1)), E.seen(pt(l_, z0)), E.seen(pt(r_, z0)), E.seen(pt(r_, z1))]
    return {"side": side, "at_m": round(((lo + hi) / 2 - mid) * E.k, 3), "z_m": round(z0 * E.k, 3),
            "width_m": round((hi - lo) * E.k, 3), "height_m": round((z1 - z0) * E.k, 3),
            "_quad": [[round(u, 5), round(v, 5)] for u, v in quad]}


WINDOW_HID_MOST = 0.7                    # another thing's box over more than this much of a window hides none of it


def window_picture(sheet, rect: dict, dest: Path, box: list | None = None, others: list | None = None) -> float | None:
    """A drawn window's own picture, straightened: what the drawing shows within its place on its wall (wall_rect
    "_quad"), as the room sees it square on. What stands before it in the drawing (the other things' boxes over
    its own) is painted out in the window's own middle colour: a hangar's ship, standing before its window, was
    on the pane. -> how light it is on the whole (0..1), or None when it cannot be cut."""
    try:
        from PIL import Image, ImageDraw, ImageStat
        im = Image.open(sheet).convert("RGB")
        if box and others:
            W_, H_ = im.size
            area = (box[2] - box[0]) * (box[3] - box[1])
            over = []
            for o in others:
                w_, h_ = min(box[2], o[2]) - max(box[0], o[0]), min(box[3], o[3]) - max(box[1], o[1])
                if w_ > 0 and h_ > 0 and w_ * h_ <= WINDOW_HID_MOST * area:
                    over.append([max(box[0], o[0]), max(box[1], o[1]), min(box[2], o[2]), min(box[3], o[3])])
            if over:
                own = im.crop((int(box[0] * W_), int(box[1] * H_), max(int(box[2] * W_), int(box[0] * W_) + 1),
                               max(int(box[3] * H_), int(box[1] * H_) + 1)))
                keep = Image.new("L", own.size, 255)
                dk = ImageDraw.Draw(keep)
                for o in over:
                    dk.rectangle([(o[0] - box[0]) * W_, (o[1] - box[1]) * H_, (o[2] - box[0]) * W_, (o[3] - box[1]) * H_], fill=0)
                mid = tuple(int(v) for v in ImageStat.Stat(own, keep).median) if ImageStat.Stat(keep).sum[0] > 0 \
                    else tuple(int(v) for v in ImageStat.Stat(own).median)
                dr = ImageDraw.Draw(im)
                for o in over:
                    dr.rectangle([o[0] * W_, o[1] * H_, o[2] * W_, o[3] * H_], fill=mid)
        w = max(16, min(int(rect["width_m"] * WINDOW_PX * 4), max(int(rect["width_m"] * WINDOW_PX), 16), 1024))
        h = max(16, min(int(rect["height_m"] * WINDOW_PX * 4), max(int(rect["height_m"] * WINDOW_PX), 16), 1024))
        quad = [c * (im.width if i % 2 == 0 else im.height) for q in rect["_quad"] for i, c in enumerate(q)]
        out = im.transform((w, h), Image.QUAD, quad, Image.BICUBIC)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        out.save(dest)
        return sum(ImageStat.Stat(out.convert("L")).mean) / 255.0
    except Exception:
        return None


def drawn_windows(room: dict, pieces: list, boxes: dict, depth: dict | None, sheet) -> tuple:
    """The room's windows where its drawing has them: each thing the drawing calls a window, by its box alone, is
    a window in the wall its box lies on, as wide and high, its pane the drawing's own picture of it and its light
    as the drawing shows it bright. No thing made from its picture: shaped as a solid and stood by its outline, the
    study's window was a slab, then a window, then stood aslant, and the king's hall's slits were small lit boards
    (the user, 12-06). -> (the windows, the ids of the pieces they stand for)"""
    W, D, H = (float(v) for v in room["size_m"][:3])
    wins, gone = [], set()
    named = [(p["id"], boxes.get(p["id"])) for p in pieces if WINDOW_NAME.search(_thing_head(p))] + \
            [(k, b) for k, b in boxes.items() if str(k).startswith("_window")]
    for i, (pid, box) in enumerate(named):
        r = wall_rect(box, depth) if box else None
        if not r:
            continue
        L_ = W if r["side"] == "north" else D
        w = max(WINDOW_M[0], min(r["width_m"], L_ - 0.2))
        z = max(0.0, min(r["z_m"], H - WINDOW_M[1] - 0.05))
        h = max(WINDOW_M[1], min(r["height_m"], H - z - 0.05))
        a = max(-L_ / 2 + w / 2 + 0.05, min(L_ / 2 - w / 2 - 0.05, r["at_m"]))
        if any(q["side"] == r["side"] and abs(q["at_m"] - a) < 0.5 * (q["width_m"] + w) / 2 and
               abs((q["z_m"] + q["height_m"] / 2) - (z + h / 2)) < 0.5 * (q["height_m"] + h) / 2 for q in wins):
            gone.add(pid)                          # (the same window found twice)
            continue
        dest = Path(str(sheet)).parent / "windows" / f"window_{len(wins)}.png" if sheet else None
        others = [b_ for k_, b_ in boxes.items() if b_ and k_ != pid and b_ != box and not any(b_ == nb for _, nb in named)]
        lum = window_picture(sheet, r, dest, box, others) if dest else None
        if lum is None:
            continue
        lit = max(0.0, min(1.0, (lum - WINDOW_LIT[0]) / (WINDOW_LIT[1] - WINDOW_LIT[0])))
        wins.append({"side": r["side"], "at_m": round(a, 3), "width_m": round(w, 3), "z_m": round(z, 3),
                     "height_m": round(h, 3), "picture": str(dest), "lit": round(lit, 3), "_drawn": pid})
        gone.add(pid)
    return wins, {g for g in gone if not str(g).startswith("_window")}


def _thing_head(p: dict) -> str:
    return re.split(r"[,;:(]", str(p.get("look") or ""), 1)[0].lower()


def drawn_openings(plan: dict, pieces: list, depth: dict | None, fit: dict | None, sheet=None) -> tuple:
    """A room stood by its drawing's things has its doorways and windows where the drawing has them. A doorway the
    drawing shows, fitted at a wall, is a doorway in that wall there, as wide and high, dark beyond: no thing made
    from its picture (a solid of a frame, stood behind the wall), and nothing seen through it is a thing of the room.
    The plan's own doorways (guessed from words, a closed leaf in the wall's finish) go when the drawing gives one.
    Windows the drawing's fit stands on a wall are those things, with their own picture: the windows guessed for
    the shell go (the study's was a white slit in its back wall; its drawn windows are in its right wall, 12-06).
    -> (the plan, the pieces)"""
    th = (fit or {}).get("things") or {}
    room = next((p for p in plan.get("parts") or [] if p.get("kind") == "room"), None)
    if not drawn_first(fit) or room is None:
        return plan, pieces
    W, D, H = (float(v) for v in room["size_m"][:3])
    boxes = dict((depth or {}).get("boxes") or {})
    boxes.update({t["id"]: t["box"] for t in (depth or {}).get("drawn") or [] if t.get("id") and t.get("box")})
    doors, gone, wins, inner = [], set(), False, []
    for p in pieces:
        t = th.get(p.get("id"))
        side = FIT_SIDE.get((t or {}).get("at_wall"))
        if not side:
            continue
        head = _thing_head(p)
        if WINDOW_NAME.search(head):
            wins = True
        if not OPENING_NAME.search(head):
            continue
        L_ = W if side == "north" else D
        w = max(DOORWAY_M[0][0], min(DOORWAY_M[0][1], float(t["size_m"][0]), L_ - 0.4))
        h = max(DOORWAY_M[1][0], min(DOORWAY_M[1][1], float(t.get("z") or 0.0) + float(t["size_m"][2]), H))
        a = float(t["xy"][0] if side == "north" else t["xy"][1])
        a = max(-L_ / 2 + w / 2 + 0.1, min(L_ / 2 - w / 2 - 0.1, a))
        inset = float(t.get("_inset_m") or 0.0)
        if inset:
            # the wall it stands in is beyond everything the drawing shows on the room's side of it: every fitted
            # thing whose box is not inside the doorway's own (those are seen through it). Fitted from a doorway
            # seen along its wall, the bedroom's inner wall stood 2.1 m in, across its window (12-08)
            bd = boxes.get(p["id"])
            for k_, u in th.items():
                bu = boxes.get(k_)
                if k_ == p["id"] or not bu or (bd and bd[0] <= (bu[0] + bu[2]) / 2 <= bd[2]
                                                and bd[1] <= (bu[1] + bu[3]) / 2 <= bd[3]):
                    continue
                _, ax_, h_ = _fit_rect(u)
                ex = [sum(abs(ax_[i_][j_]) * h_[i_] for i_ in (0, 1)) for j_ in (0, 1)]
                far = {"east": W / 2 - (u["xy"][0] + ex[0]), "west": W / 2 + (u["xy"][0] - ex[0]),
                       "north": D / 2 - (u["xy"][1] + ex[1])}[side]
                inset = min(inset, far - 0.05)
        if inset >= PARTITION_OFF_M:
            # (in a wall of its own inside the room, open: what is seen through it is the room beyond, and stays)
            inner.append({"side": side, "inset_m": round(inset, 3), "at_m": round(a, 3), "width_m": round(w, 3),
                          "height_m": round(h, 3), "_drawn": p["id"]})
            gone.add(p["id"])
            continue
        if any(d["side"] == side and abs(d["at_m"] - a) < (d["width_m"] + w) / 2 for d in doors):
            gone.add(p["id"])           # (the same doorway shown twice, or one seen through another)
            continue
        doors.append({"side": side, "at_m": round(a, 3), "width_m": round(w, 3), "height_m": round(h, 3),
                      "material": DOORWAY_DARK, "_drawn": p["id"]})
        gone.add(p["id"])
    # (what the drawing shows through a doorway is beyond the room)
    for i, d in enumerate(doors):
        b = boxes.get(d["_drawn"])
        # the dark beyond is the drawing's own picture of it, straightened as a window's is: a passage, a door
        # ajar, the next room's wall (12-07: every doorway was one flat black board in its keys)
        r = wall_rect(b, depth) if b and sheet else None
        if r and r["side"] == d["side"]:
            dest = Path(str(sheet)).parent / "windows" / f"doorway_{i}.png"
            others = [c_ for k_, c_ in boxes.items() if c_ and k_ != d["_drawn"] and c_ != b
                      and not str(k_).startswith("_window")]
            lum = window_picture(sheet, r, dest, b, others)
            if lum is not None:
                d["picture"], d["nits"] = str(dest), round(DOORWAY_NITS[0] + (DOORWAY_NITS[1] - DOORWAY_NITS[0]) * lum, 1)
        for p in pieces:
            c = boxes.get(p.get("id"))
            if b and c and p["id"] not in gone and p.get("_drawn") and \
                    b[0] <= (c[0] + c[2]) / 2 <= b[2] and b[1] <= c[1] and c[3] <= b[3] and \
                    (c[2] - c[0]) * (c[3] - c[1]) < 0.6 * (b[2] - b[0]) * (b[3] - b[1]):
                gone.add(p["id"])
    made, wgone = drawn_windows(room, [p for p in pieces if p.get("id") not in gone], boxes, depth, sheet)
    if not doors and not wins and not made and not inner:
        return plan, pieces
    q = dict(room)
    if inner:
        # doorways at one depth along one side stand in one wall
        walls_ = {}
        for d_ in sorted(inner, key=lambda d_: d_["inset_m"]):
            key_ = next((k_ for k_ in walls_ if k_[0] == d_["side"] and abs(k_[1] - d_["inset_m"]) <= 0.4),
                        (d_["side"], d_["inset_m"]))
            walls_.setdefault(key_, []).append({k_: d_[k_] for k_ in ("at_m", "width_m", "height_m", "_drawn")})
        q["partitions"] = [{"side": k_[0], "inset_m": round(k_[1], 3), "doors": v_} for k_, v_ in walls_.items()]
        for w_ in q["partitions"]:
            print(f"{', '.join(d_['_drawn'] for d_ in w_['doors'])}: a doorway {w_['inset_m']} m in from the "
                  f"{w_['side']} wall: a wall of its own there, the room beyond it kept", file=sys.stderr)
    if doors:
        q["doors"] = doors
    if wins or made:
        q["windows"] = made
    for w_ in made:
        print(f"{w_['_drawn']}: a window of the drawing's, in the {w_['side']} wall at {w_['at_m']} m, "
              f"{w_['width_m']} x {w_['height_m']} m from {w_['z_m']} m up, lit {w_['lit']}", file=sys.stderr)
    win_ids = wgone
    gone |= wgone
    for i in sorted(gone - win_ids):
        print(f"{i}: a doorway of the drawing's, or seen through one: in the wall, no thing of the room", file=sys.stderr)
    # (marked, not taken out here: the set's build leaves them out, place_layout.take_structure. Taken out here, they
    # were no pieces when the models to fit were listed, their fits were dropped, and the next time through no
    # doorway was found: the stable's doorway was cut one build and gone the next, 12-06)
    return dict(plan, parts=[q if p is room else p for p in plan["parts"]]), \
        [dict(p, _doorway=True) if p.get("id") in gone else p for p in pieces]


def not_in_the_way(pieces: list, fit: dict | None) -> list:
    """The pieces without the drawing's own things whose made model found no place but in front of other things
    the drawing shows whole (img3d/sheet_fit.py in_the_way: a wrong model of it; a hangar's window, made a 12 m
    solid, 12-05). Left out, it is a thing missing; stood by its measure, it hid the room. The story's own pieces
    stay, stood by their measure as before their fit."""
    way = (fit or {}).get("in_the_way") or {}
    out = [p for p in pieces if not (p.get("_drawn") and p.get("id") in way)]
    for p in pieces:
        if p not in out:
            print(f"{p['id']} ({str(p.get('look'))[:40]}): its model stands in the way of {sorted(way[p['id']])}: "
                  f"left out", file=sys.stderr)
    return out


FIT_IOU_LEAST = 0.2     # a drawn thing's model on less of its outline than this is no fit of it


FIT_OFF_MOST_M = 0.5     # a model this far off its drawn outline is no fit of it
FIT_BELOW_MOST_M = 0.3   # ... nor one this far under the floor


def good_fits(fit: dict | None) -> dict | None:
    """The fit with every thing whose model is no fit of its drawing left out, whatever piece it is: on less than
    FIT_IOU_LEAST of its outline, more than FIT_OFF_MOST_M off it, or sunk under the floor. Until 12-13 only the
    drawing's own things were held to it: the stable's gate, a plan piece, was fitted on none of its outline 2.5 m
    under the floor and stood as a partition across the room. A piece whose fit is left out stands by the plan (a
    story piece) or is left out (fitted_or_out: a drawn one)."""
    th = (fit or {}).get("things") or {}
    bad = {k for k, t in th.items() if float(t.get("iou") or 0.0) < FIT_IOU_LEAST
           or float(t.get("off_m") or 0.0) > FIT_OFF_MOST_M or float(t.get("z") or 0.0) < -FIT_BELOW_MOST_M}
    for k in sorted(bad):
        t = th[k]
        print(f"fit: {k} is no fit of its drawing (on {float(t.get('iou') or 0):.2f} of its outline, "
              f"{float(t.get('off_m') or 0):.2f} m off, at {float(t.get('z') or 0):.2f} m): not stood by it", file=sys.stderr)
    return dict(fit, things={k: t for k, t in th.items() if k not in bad}) if bad else fit


def fitted_or_out(pieces: list, fit: dict | None) -> list:
    """In a room stood by its drawing's things, a thing of the drawing's own that has no fit (its model was not
    made, or found no place on its outline) is left out, and said: stood by its box's measure, with whatever of
    the library's goes by its name, it is a wrong thing in a wrong place (a red curtain on the study's back wall,
    12-06). The story's own pieces stay."""
    th = (fit or {}).get("things") or {}
    if not drawn_first(fit):
        return pieces
    out = []
    for p in pieces:
        t = th.get(p.get("id"))
        if p.get("_drawn") and t and float(t.get("iou") or 0.0) < FIT_IOU_LEAST:
            # (its model lies on next to none of its outline: some other thing was made. The forge's "wall-mounted
            # iron tool", a barrel 1.8 m long hung by its lantern, and a second sword in its first one's box, 12-06)
            print(f"{p['id']} ({str(p.get('look'))[:40]}): its model lies on {float(t.get('iou') or 0):.2f} of its "
                  f"outline: left out", file=sys.stderr)
            continue
        if p.get("_drawn") and p.get("source") and p.get("id") not in th:
            print(f"{p['id']} ({str(p.get('look'))[:40]}): the drawing's, with no fit of its model: left out",
                  file=sys.stderr)
            continue
        out.append(p)
    return out


FLAT_FIT_LEAST = 0.5       # a flat thing at a wall whose model fills its outline less than this is not stood by it
WALL_FACING = {"north": [0.0, -1.0], "west": [1.0, 0.0], "east": [-1.0, 0.0]}


def flat_on_wall(fit: dict | None, depth: dict | None) -> dict | None:
    """The fits with each flat thing of a wall that its model did not fill (outline under FLAT_FIT_LEAST) set by its
    box on that wall instead (wall_rect, as a window is): there, that wide and that tall, flat against it. A thin
    thing seen along its wall has little outline to stand a model by: of a study's three curtains, 2.5 m by the
    drawing's words, two were stood 1.35 and 1.63 m tall out in the room (their boxes on the wall: 2.62 and
    2.23 m), and a hall's slit windows a third of their height (12-06)."""
    if not fit or not (fit.get("things") or {}) or not depth:
        return fit
    W, D = (float(v) for v in depth["room_m"][:2]) if depth.get("room_m") else (0.0, 0.0)
    out = {}
    for k, t in fit["things"].items():
        out[k] = t
        # ... and a doorway or a window its fit stood off every wall: it is in a wall whatever its model came out
        # as (seen along its wall, the bedroom's doorway was fitted 1.3 m out in the room and built a frame
        # standing on the floor boards, 12-08)
        head_ = _fit_look(t).split(";")[0].split(",")[0].lower()
        opening = not t.get("at_wall") and bool(OPENING_NAME.search(head_) or WINDOW_NAME.search(head_))
        if not t.get("_key") or not (opening or (t.get("flat") and t.get("at_wall")
                                                 and float(t.get("iou") or 1.0) < FLAT_FIT_LEAST)):
            continue
        if opening:
            # an opening fitted out in the room is in the wall nearest where it was fitted, moved straight to it:
            # there along the wall, that wide and tall, square to it. (Its box read onto a wall, as a flat thing's
            # is, went wrong in a room drawn from a corner: the bedroom's doorway came out 2.8 m wide past the
            # room's end)
            if not W or not D:
                continue
            x_, y_ = float(t["xy"][0]), float(t["xy"][1])
            side_ = min((("north", D / 2 - y_), ("west", x_ + W / 2), ("east", W / 2 - x_)), key=lambda q: q[1])[0]
            sx, sy, sz = (float(v) for v in t["size_m"][:3])
            wide, thin = max(sx, sy), min(sx, sy)
            n = WALL_FACING[side_]
            gap = {"north": D / 2 - y_, "west": x_ + W / 2, "east": W / 2 - x_}[side_]
            # a doorway far in from that wall is in a wall of its own there: the room narrows, and what lies
            # beyond it is the next room (the user, 12-08). It stays where it was fitted, square to that wall;
            # drawn_openings builds the wall round it. (A window is in the room's own wall.)
            inner = gap >= PARTITION_OFF_M and bool(OPENING_NAME.search(head_))
            xy = [x_, y_] if inner else [x_, D / 2 - thin / 2] if side_ == "north" else \
                [(-W / 2 + thin / 2) if side_ == "west" else (W / 2 - thin / 2), y_]
            thin_y = sy <= sx
            facing = n if thin_y else [-n[1], n[0]]
            out[k] = dict(t, xy=[round(v, 3) for v in xy], facing=facing,
                          yaw_deg=round(math.degrees(math.atan2(facing[0], -facing[1])) % 360, 1),
                          at_wall={"north": "back", "west": "left", "east": "right"}[side_], _on_wall=True,
                          **({"_inset_m": round(gap, 3)} if inner else {}))
            continue
        try:
            r = wall_rect(json.loads(t["_key"])[0], depth)
        except (ValueError, TypeError, IndexError):
            r = None
        if not r or not W or not D:
            continue
        sx, sy, sz = (float(v) for v in t["size_m"][:3])
        thin_y = sy <= sx                                    # (the model's own thin side: its y, or its x)
        thin = min(sx, sy) * r["height_m"] / max(sz, 1e-6)
        n = WALL_FACING[r["side"]]
        xy = [r["at_m"], D / 2 - thin / 2] if r["side"] == "north" else \
            [(-W / 2 + thin / 2) if r["side"] == "west" else (W / 2 - thin / 2), r["at_m"]]
        facing = n if thin_y else [-n[1], n[0]]
        out[k] = dict(t, xy=[round(v, 3) for v in xy], z=r["z_m"], facing=facing,
                      yaw_deg=round(math.degrees(math.atan2(facing[0], -facing[1])) % 360, 1),
                      size_m=[round(v, 3) for v in ((r["width_m"], thin, r["height_m"]) if thin_y
                                                     else (thin, r["width_m"], r["height_m"]))],
                      at_wall={"north": "back", "west": "left", "east": "right"}[r["side"]], _on_wall=True)
    return dict(fit, things=out)


HELD_ON_M = 0.6            # a thing that stands on another: the other's top is within this of where it was fitted
HELD_NEAR_M = 0.15         # ... and it rests on a part of one it is over, or this near


def fit_held(fit: dict | None, room=None) -> dict | None:
    """The fit with each raised thing held up by what its drawing says holds it (story_keys sheet_held: "held"):
    on the floor, it stands on the floor; on another thing, on the top of the fitted thing under it (the one its
    middle is over, else the nearest whose top is near its foot); on a wall or the ceiling, where it was fitted.
    Unasked or unanswered, where it was fitted. Each move is said in "set_down"."""
    th = (fit or {}).get("things") or {}
    if not any(t.get("held") in ("floor", "on", "built") for t in th.values()):
        return fit
    out = {k: dict(t) for k, t in th.items()}
    down = {}
    for k, t in out.items():                     # (the floor first: what stands on a thing stands on it where it is)
        z = float(t.get("z") or 0.0)
        if t.get("held") in ("floor", "built") and z > 0.0:
            t["z"], down[k] = 0.0, {"from_z": z, "on": "floor"}
        # (built into a wall is shallow against its width: a bed its drawing was said to be "built" in was laid
        # along its wall, its head board to the eye. And a doorway in a wall of its own inside the room stays there)
        if t.get("held") == "built" and room and len(room) >= 2 and not t.get("_inset_m") \
                and min(float(t["size_m"][0]), float(t["size_m"][1])) <= BUILT_DEEP_K * max(float(t["size_m"][0]), float(t["size_m"][1])):
            # built into a wall: its back in that wall, square to it, where it was fitted along it (turned freely
            # to fill its outline, the sitting room's fireplace stood at 45 degrees out from its wall, a thing of
            # its own on the floor boards, with the desk against it: the user, 12-08)
            W_, D_ = float(room[0]), float(room[1])
            x_, y_ = float(t["xy"][0]), float(t["xy"][1])
            side = {"back": "north", "left": "west", "right": "east"}.get(t.get("at_wall")) or \
                min((("north", D_ / 2 - y_), ("west", x_ + W_ / 2), ("east", W_ / 2 - x_)), key=lambda q: q[1])[0]
            sx, sy = float(t["size_m"][0]), float(t["size_m"][1])
            deep = min(sx, sy)
            n = WALL_FACING[side]
            xy = [x_, D_ / 2 - deep / 2] if side == "north" else \
                [(-W_ / 2 + deep / 2) if side == "west" else (W_ / 2 - deep / 2), y_]
            facing = n if sy <= sx else [-n[1], n[0]]
            new = dict(xy=[round(v, 3) for v in xy], facing=facing,
                       yaw_deg=round(math.degrees(math.atan2(facing[0], -facing[1])) % 360, 1),
                       at_wall={"north": "back", "west": "left", "east": "right"}[side])
            if any(t.get(a_) != v_ for a_, v_ in new.items()):
                down.setdefault(k, {"from_z": z, "on": "floor"}).update(into=side, from_xy=list(t["xy"]))
                t.update(new)
    for k, t in out.items():
        if t.get("held") != "on":
            continue
        z = float(t.get("z") or 0.0)
        best, rests = None, False
        for m, u in out.items():
            if m == k or float(u["size_m"][0]) * float(u["size_m"][1]) <= float(t["size_m"][0]) * float(t["size_m"][1]):
                continue
            uz = float(u.get("z") or 0.0)
            top = uz + float(u["size_m"][2])
            (c, ax, h) = _fit_rect(u)
            dx, dy = t["xy"][0] - c[0], t["xy"][1] - c[1]
            lx, ly = dx * ax[0][0] + dy * ax[0][1], dx * ax[1][0] + dy * ax[1][1]
            off = math.hypot(max(0.0, abs(lx) - h[0]), max(0.0, abs(ly) - h[1]))      # (0: its middle is over it)
            if off <= HELD_NEAR_M and uz + 0.1 < z < top - 0.03:
                rests = True                     # (on a part of it under its top: a chair's seat, a shelf's board)
                break
            if off <= HELD_ON_M and abs(top - z) <= HELD_ON_M and (best is None or abs(top - z) + off < best[0]):
                best = (abs(top - z) + off, m, top, c, ax, h, lx, ly)      # (the nearest top, up and across)
        if best and not rests:
            _, m, top, c, ax, h, lx, ly = best
            lx, ly = max(-h[0], min(h[0], lx)), max(-h[1], min(h[1], ly))          # (and over it: not past its edge)
            xy = [round(c[0] + lx * ax[0][0] + ly * ax[1][0], 3), round(c[1] + lx * ax[0][1] + ly * ax[1][1], 3)]
            if abs(top - z) > 0.005 or xy != [round(v, 3) for v in t["xy"]]:
                down[k] = {"from_z": z, "on": m, **({"from_xy": list(t["xy"])} if xy != list(t["xy"]) else {})}
                t["z"], t["xy"] = round(top, 3), xy
    return dict(fit, things=out, **({"set_down": down} if down else {}))


LEVEL_NEAR_M = 0.25        # hung things of one name within this of their middle height hang at one height
LEVEL_SIZE_K = 1.6         # ... and are one size, those within this much of their middle size
DRAPE_NEAR_M = 1.6         # a curtain or blind this near a window is that window's
DRAPE_OVER_M = 0.15        # ... and hangs from this far over its top
DRAPE_KINDS = ("curtain", "blind", "drape", "shutter")


def _fit_name(t: dict) -> str:
    return kind_word(_fit_look(t).split(";")[0].split(",")[0])


def fit_level(fit: dict | None) -> dict | None:
    """The fit with what hangs in a room hung as a builder hangs it (the user, 12-08: "windows at the same height
    etc... same thing with the placement of blinds"). Each thing is fitted to the drawing by itself, and the same
    window on three walls came out with its sill at 0.92, 0.97 and 1.08 m and three sizes. Hung things of one name
    (on a wall: windows, wall lamps; from the ceiling: hanging lamps) whose heights lie near their middle one are
    set to it, and to one size: on a wall their feet level, from the ceiling their tops. A curtain or a blind is
    its nearest window's: hung from just over that window's top, turned as the window is, at the window's side it
    was fitted nearer, and to the floor when it is long enough to reach. What was changed is said in "levelled"."""
    th = (fit or {}).get("things") or {}
    if len(th) < 2:
        return fit
    out = {k: dict(t) for k, t in th.items()}
    said = {}
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2  # noqa: E731
    hung = lambda t: t.get("held") in ("wall", "ceiling") or (not t.get("held") and float(t.get("z") or 0.0) >= FIT_APART_FLOOR_M)  # noqa: E731
    groups = {}
    for k, t in out.items():
        if hung(t) and _fit_name(t) not in DRAPE_KINDS:
            groups.setdefault((_fit_name(t), "ceiling" if t.get("held") == "ceiling" else "wall"), []).append(k)
    for (name, how), ks in groups.items():
        if len(ks) < 2 or not name:
            continue
        key = (lambda t: float(t["z"]) + float(t["size_m"][2])) if how == "ceiling" else (lambda t: float(t["z"]))
        m = med([key(out[k]) for k in ks])
        ks = [k for k in ks if abs(key(out[k]) - m) <= LEVEL_NEAR_M]
        if len(ks) < 2:
            continue
        m = med([key(out[k]) for k in ks])
        hs = med([float(out[k]["size_m"][2]) for k in ks])
        ws = med([max(float(out[k]["size_m"][0]), float(out[k]["size_m"][1])) for k in ks])
        for k in ks:
            t = out[k]
            sz = [float(v) for v in t["size_m"]]
            w = max(sz[0], sz[1])
            # (what hangs from the ceiling keeps its own length: herbs, lamps on chains; its top is what is level)
            if how == "wall" and max(sz[2] / hs, hs / sz[2]) <= LEVEL_SIZE_K and max(w / ws, ws / w) <= LEVEL_SIZE_K:
                a = 0 if sz[0] >= sz[1] else 1
                sz[a], sz[2] = ws, hs
            z = m - sz[2] if how == "ceiling" else m
            if abs(z - float(t["z"])) > 0.005 or [round(v, 3) for v in sz] != [round(float(v), 3) for v in t["size_m"]]:
                said[k] = {"with": name, "z": [round(float(t["z"]), 3), round(z, 3)]}
                t["z"], t["size_m"] = round(z, 3), [round(v, 3) for v in sz]
    wins = [k for k, t in out.items() if _fit_name(t) == "window"]
    for k, t in out.items():
        if _fit_name(t) not in DRAPE_KINDS or not wins:
            continue
        d, wk = min((math.hypot(t["xy"][0] - out[q]["xy"][0], t["xy"][1] - out[q]["xy"][1]), q) for q in wins)
        if d > DRAPE_NEAR_M:
            continue
        w = out[wk]
        (c, ax, h) = _fit_rect(w)
        a = 0 if h[0] >= h[1] else 1             # (the window's own axis that runs along its wall)
        al, off = ax[a], ax[1 - a]
        side = 1.0 if (t["xy"][0] - c[0]) * al[0] + (t["xy"][1] - c[1]) * al[1] >= 0 else -1.0
        cw = max(float(t["size_m"][0]), float(t["size_m"][1]))
        cd = min(float(t["size_m"][0]), float(t["size_m"][1]))
        ch = float(t["size_m"][2])
        run = h[a] + cw / 2 - 0.05               # (its inner edge just over the window's edge)
        # (into the room from the window: toward the room's middle, the far side of the wall the window is in)
        inn = 1.0 if (0.0 - c[0]) * off[0] + (0.0 - c[1]) * off[1] >= 0 else -1.0
        xy = [round(c[0] + side * run * al[0] + inn * (h[1 - a] + cd / 2) * off[0], 3),
              round(c[1] + side * run * al[1] + inn * (h[1 - a] + cd / 2) * off[1], 3)]
        top = float(w["z"]) + float(w["size_m"][2]) + DRAPE_OVER_M
        z = 0.0 if ch >= top - 0.25 else top - ch
        ch = top if z == 0.0 else ch
        new = dict(t, xy=xy, z=round(z, 3), yaw_deg=w.get("yaw_deg"), size_m=[round(cw, 3) if a == 0 else round(cd, 3),
                                                                             round(cd, 3) if a == 0 else round(cw, 3), round(ch, 3)],
                   **({"facing": w["facing"]} if w.get("facing") else {}),
                   **({"at_wall": w["at_wall"]} if w.get("at_wall") else {}))
        if (new["xy"], new["z"], new["size_m"]) != (list(t["xy"]), t.get("z"), list(t["size_m"])):
            said[k] = {"with": wk, "z": [round(float(t.get("z") or 0.0), 3), new["z"]], "xy": [list(t["xy"]), xy]}
            out[k] = new
    return dict(fit, things=out, **({"levelled": said} if said else {}))


BUILT_DEEP_K = 0.6         # a thing built into a wall is at most this deep against its width
PARTITION_OFF_M = 0.6      # a doorway fitted this far in from its nearest wall is in a wall of its own there
STAGE_OUT_M = 0.3          # a thing put beside a fixed one stands this far clear of it, out into the room and along its wall
BESIDE_FRONT_M = 1.0       # in front of what the director set things beside, this far out is kept clear of loose things
BESIDE_FRONT_LOW_M = 0.5   # ... standing at least this high (a stool, a scuttle, a rug are left)


def fit_staged(fit: dict | None, room=None) -> dict | None:
    """The fit with its loose furniture where the director wants it for the scene (scenes/blocking.py, kept with the
    fit as "stage": {thing: {"to", "said"}}): against a wall (there along it, as far as it stood), in the middle of
    the room, or beside a fixed thing (out from that thing's wall, to its side nearer the room's middle). What is
    then square, level and clear of other things is the later rules' (fit_square, fit_apart). Each move is said in
    "staged"; a move whose thing or fixed thing is not there changes nothing."""
    th = (fit or {}).get("things") or {}
    moves = (fit or {}).get("stage") or {}
    if not moves or not room or len(room) < 2:
        return fit
    W, D = float(room[0]), float(room[1])
    out, said = {k: dict(t) for k, t in th.items()}, {}
    for k, m in moves.items():
        t, to = out.get(k), str((m or {}).get("to") or "")
        if t is None:
            continue
        _, ax, h = _fit_rect(t)
        ex = [sum(abs(ax[i][j]) * h[i] for i in (0, 1)) for j in (0, 1)]
        x, y = float(t["xy"][0]), float(t["xy"][1])
        wall = None
        if to.startswith("wall:") and to[5:] in ("left", "right", "back"):
            wall = to[5:]
            xy = {"left": [-W / 2 + ex[0], y], "right": [W / 2 - ex[0], y], "back": [x, D / 2 - ex[1]]}[wall]
        elif to == "middle":
            xy = [0.0, max(-D / 6, min(D / 6, y))]
        elif to.startswith("beside:") and to[7:] in out and to[7:] != k:
            u = out[to[7:]]
            _, ux, uh = _fit_rect(u)
            ue = [sum(abs(ux[i][j]) * uh[i] for i in (0, 1)) for j in (0, 1)]
            ux_, uy_ = float(u["xy"][0]), float(u["xy"][1])
            side = {"back": "north", "left": "west", "right": "east"}.get(u.get("at_wall")) or \
                min((("north", D / 2 - uy_), ("west", ux_ + W / 2), ("east", W / 2 - ux_)), key=lambda q: q[1])[0]
            if side == "north":              # (out from the back wall, to the side of it nearer the room's middle)
                sg = -1.0 if ux_ > 0 else 1.0
                xy = [ux_ + sg * (ue[0] + ex[0] + STAGE_OUT_M), uy_ - ue[1] - ex[1] - STAGE_OUT_M]
            else:                            # (out from a side wall, to its far side from the eye where there is room)
                # (the side nearer the room's middle put the sitting room's armchair between the eye and the fire,
                # its back to the camera; the user, 12-09: "I don't love how the chair is positioned")
                out_ = 1.0 if side == "west" else -1.0
                sg = 1.0 if uy_ + ue[1] + 2 * ex[1] + STAGE_OUT_M <= D / 2 else -1.0
                xy = [ux_ + out_ * (ue[0] + ex[0] + STAGE_OUT_M), uy_ + sg * (ue[1] + ex[1] + STAGE_OUT_M)]
            # ... and turned to what it is beside and the room: facing a point a metre out in front of that thing,
            # as a chair by a fire is set (a seat facing the wall it stands out from gave its back to the room)
            fr_ = {"north": [ux_, uy_ - ue[1] - 1.0], "west": [ux_ + ue[0] + 1.0, uy_], "east": [ux_ - ue[0] - 1.0, uy_]}[side]
            fx_, fy_ = fr_[0] - xy[0], fr_[1] - xy[1]
            if math.hypot(fx_, fy_) > 0.1:
                yaw_ = math.degrees(math.atan2(fx_, -fy_)) % 360.0
                t["yaw_deg"] = round(yaw_, 1)
                t["facing"] = [round(math.sin(math.radians(yaw_)), 4), round(-math.cos(math.radians(yaw_)), 4)]
                _, ax, h = _fit_rect(t)
                ex = [sum(abs(ax[i][j]) * h[i] for i in (0, 1)) for j in (0, 1)]
        else:
            continue
        xy = [round(max(-W / 2 + ex[0], min(W / 2 - ex[0], xy[0])), 3), round(max(-D / 2 + ex[1], min(D / 2 - ex[1], xy[1])), 3)]
        said[k] = {"to": to, "said": (m or {}).get("said"), "from": [x, y], "at": xy}
        # what stands or lies on it goes with it (a bag drawn on a chair's seat stayed in the air where the chair
        # had been, 12-09): things held "on" something, off the floor, over its footprint as it stood
        r0 = _fit_rect(t)
        for k2, u2 in out.items():
            if k2 != k and u2.get("held") == "on" and float(u2.get("z") or 0.0) > 0.05 and not u2.get("_on_wall"):
                d2 = [float(u2["xy"][0]) - r0[0][0], float(u2["xy"][1]) - r0[0][1]]
                if all(abs(d2[0] * r0[1][i][0] + d2[1] * r0[1][i][1]) <= r0[2][i] + 0.05 for i in (0, 1)):
                    u2["xy"] = [round(float(u2["xy"][0]) + xy[0] - x, 3), round(float(u2["xy"][1]) + xy[1] - y, 3)]
                    said[k].setdefault("with", []).append(k2)
        t["xy"] = xy
        t.pop("at_wall", None)
        if wall:
            t["at_wall"] = wall
    # the front of what the director set things beside is kept clear: a loose thing standing in front of it moves
    # straight out from its wall, past BESIDE_FRONT_M (the user, 12-10: the sitting room's desk stood at the hearth,
    # the armchair "beside the fire" was pushed past it to the window, and Helen, sent to the fire, sat back where
    # she began)
    for f_ in sorted({m_["to"][7:] for m_ in said.values() if str(m_["to"]).startswith("beside:")}):
        u = out.get(f_)
        if u is None:
            continue
        _, ux, uh = _fit_rect(u)
        ue = [sum(abs(ux[i][j]) * uh[i] for i in (0, 1)) for j in (0, 1)]
        ux_, uy_ = float(u["xy"][0]), float(u["xy"][1])
        side = {"back": "north", "left": "west", "right": "east"}.get(u.get("at_wall")) or \
            min((("north", D / 2 - uy_), ("west", ux_ + W / 2), ("east", W / 2 - ux_)), key=lambda q: q[1])[0]
        ax_ = 1 if side == "north" else 0                    # (the axis out from its wall)
        out_ = {"north": -1.0, "west": 1.0, "east": -1.0}[side]
        face_ = (uy_ if ax_ else ux_) + out_ * ue[ax_]
        for k, t in out.items():
            if k == f_ or k in said or t.get("held") in ("on", "wall", "ceiling", "built") or t.get("_on_wall") \
                    or t.get("flat") or float((t.get("size_m") or [0, 0, 0])[2]) < BESIDE_FRONT_LOW_M:
                continue
            _, ax, h = _fit_rect(t)
            ex = [sum(abs(ax[i][j]) * h[i] for i in (0, 1)) for j in (0, 1)]
            c = [float(t["xy"][0]), float(t["xy"][1])]
            al = 1 - ax_
            along = abs(c[al] - (ux_ if al == 0 else uy_)) < ue[al] + ex[al]
            near = out_ * (c[ax_] - face_) - ex[ax_] < BESIDE_FRONT_M
            if not (along and near):
                continue
            to_ = list(c)
            if side in ("west", "east"):         # (to the wall across the room, turned to the room: the desk the
                # user wanted "on the other side" of the sitting room, 12-09)
                yaw_ = 270.0 if side == "west" else 90.0
                t["yaw_deg"] = yaw_
                t["facing"] = [round(math.sin(math.radians(yaw_)), 4), round(-math.cos(math.radians(yaw_)), 4)]
                _, ax, h = _fit_rect(t)
                ex = [sum(abs(ax[i][j]) * h[i] for i in (0, 1)) for j in (0, 1)]
                to_[0] = out_ * (W / 2 - ex[0])
                wh = "the wall across the room"
            else:
                to_[ax_] = face_ + out_ * (BESIDE_FRONT_M + ex[ax_])
                wh = "out from it"
            lim = (W if ax_ == 0 else D) / 2 - ex[ax_]
            to_[ax_] = round(max(-lim, min(lim, to_[ax_])), 3)
            to_[al] = round(c[al], 3)
            said[k] = {"to": f"clear:{f_}", "said": f"out of the way, the front of it kept clear: {wh}", "from": c,
                       "at": to_}
            t["xy"] = to_
            t.pop("at_wall", None)
    return dict(fit, things=out, **({"staged": said} if said else {}))


SQUARE_LEAST_M = 1.0       # what is squared to its wall is at least this long or wide
SQUARE_EITHER_DEG = 15.0   # a thing fitted this far off square may be squared either way: the way that stands clear
SQUARE_FLUSH_M = 0.6       # a thing at a wall, squared to it, is set against it when it stood no farther off than this


def _built_in(t: dict) -> bool:
    """Whether a fitted thing said to be built into its room is: shallow against its width (BUILT_DEEP_K, as
    fit_held sets such a thing into its wall). A bed its drawing was said to be "built" in is furniture: it moves."""
    return t.get("held") == "built" and min(float(t["size_m"][0]), float(t["size_m"][1])) <= BUILT_DEEP_K * max(
        float(t["size_m"][0]), float(t["size_m"][1]))


def fit_square(fit: dict | None, room=None) -> dict | None:
    """The fit with each standing thing at a wall square to the room: turned to the nearest right angle, and set
    against its wall where it stood near it. (The user, 12-08, of the bedroom: "the bed is positioned at an angle
    and not square to either wall", and it ran into the fireplace. A thing is turned freely to fill its outline;
    with the eye's own turn found (concept_depth room_yaw) the room's walls run along the frame, and what stands
    at one stands square to it.) Flat things, things on a wall and things that hang or stand on another are as
    they are. What was turned is said in "squared"."""
    th = (fit or {}).get("things") or {}
    out, said = {}, {}
    for k, t in th.items():
        out[k] = t
        # (large furniture: a bed, a table, a bench, a chest. A chair or an armchair is drawn turned to the room
        # as often as not, and keeps its turn)
        if not t.get("at_wall") or t.get("_on_wall") or t.get("flat") or t.get("held") in ("wall", "ceiling", "on") \
                or float(t.get("z") or 0.0) >= FIT_APART_FLOOR_M \
                or max(float(t["size_m"][0]), float(t["size_m"][1])) < SQUARE_LEAST_M:
            continue
        yaw = float(t.get("yaw_deg") or 0.0)

        def placed(sq):
            new = dict(t, yaw_deg=sq, facing=[round(math.sin(math.radians(sq)), 4), round(-math.cos(math.radians(sq)), 4)])
            if room and len(room) >= 2:
                W_, D_ = float(room[0]), float(room[1])
                _, ax, h = _fit_rect(new)
                ex = [sum(abs(ax[i][j]) * h[i] for i in (0, 1)) for j in (0, 1)]
                x_, y_ = float(t["xy"][0]), float(t["xy"][1])
                gap = {"back": D_ / 2 - (y_ + ex[1]), "left": (x_ - ex[0]) + W_ / 2, "right": W_ / 2 - (x_ + ex[0])}[t["at_wall"]]
                if gap <= SQUARE_FLUSH_M:
                    new["xy"] = {"back": [x_, round(D_ / 2 - ex[1], 3)], "left": [round(-W_ / 2 + ex[0], 3), y_],
                                 "right": [round(W_ / 2 - ex[0], 3), y_]}[t["at_wall"]]
            return new

        def into(new):                           # (how far it then stands into what else stands on the floor)
            r_ = _fit_rect(new)
            return sum(max(0.0, _fit_into(r_, _fit_rect(u))[0] - APART_TOL_M) for m, u in th.items()
                       if m != k and float(u.get("z") or 0.0) < FIT_APART_FLOOR_M
                       and min(float(v) for v in u["size_m"][:2]) >= APART_THIN_M and float(u["size_m"][2]) >= APART_LOW_M)
        # square the nearer way, unless the other way stands clear of things this way runs into (fitted at 25
        # degrees, the bedroom's bed squared the nearer way lay head on into its fireplace; the other way it stands
        # as its drawing has it, its head to the side wall)
        lo = math.floor(yaw / 90.0) * 90.0
        near, far_ = sorted((lo % 360.0, (lo + 90.0) % 360.0), key=lambda a: abs((yaw - a + 180.0) % 360.0 - 180.0))
        a_, b_ = placed(near), placed(far_)
        # (only a thing fitted well askew: one a few degrees off square is the nearer way round, whatever it meets)
        askew = abs((yaw - near + 180.0) % 360.0 - 180.0) >= SQUARE_EITHER_DEG
        # (... and only out of things that cannot step aside themselves: fit_apart moves the rest, and slides this
        # one along its wall out of a built thing. The bedroom's bed took the other way round out of its fireplace
        # and lay across the hearth, its head to the side wall; its drawing has its head to the back wall, 12-08)
        new, sq = (b_, far_) if askew and SQUARE_OTHER_WAY and into(a_) - into(b_) > 0.05 else (a_, near)
        d = abs((yaw - sq + 180.0) % 360.0 - 180.0)
        if d > 1.0 or list(new["xy"]) != list(t["xy"]):
            said[k] = {"yaw": [round(yaw, 1), sq], **({"xy": [list(t["xy"]), list(new["xy"])]} if list(new["xy"]) != list(t["xy"]) else {})}
            out[k] = new
    return dict(fit, things=out, **({"squared": said} if said else {})) if said else fit


SQUARE_OTHER_WAY = False   # a thing well askew may be squared the farther way round where that stands clearer


HEARTH_NEAR_M = 2.5        # a fire the plan put this near a fireplace is that fireplace's fire
HEARTH_FIRE_K = 0.4        # ... and is this wide against the fireplace's width (its opening holds it)


def fire_in_hearth(plan: dict, fit: dict | None) -> dict:
    """The plan with each of its fires that belongs to a fitted fireplace burning in it: where the fireplace
    stands by its drawing, as wide as its opening holds. The plan puts a fire by its own guess of the room and
    builds it a camp fire 0.9 m across; the fireplace is stood by its drawing, and the sitting room's fire burned
    on the floor boards a pace in front of its grate, a white cone as tall as the mantel (12-08)."""
    th = (fit or {}).get("things") or {}
    # (by what its look's first words name, as a plan part is named: a fire fender and a mantel clock are not it)
    hearths = [t for t in th.values() if kind_word(_fit_look(t).split(";")[0].split(",")[0]) == "fireplace"]
    if not hearths or not any(b.get("kind") == "fire" for b in plan.get("parts") or []):
        return plan
    parts = []
    for b in plan.get("parts") or []:
        at = b.get("at")
        if b.get("kind") != "fire" or not isinstance(at, list) or len(at) < 2:
            parts.append(b)
            continue
        d, t = min(((math.hypot(float(at[0]) - h["xy"][0], float(at[1]) - h["xy"][1]), h) for h in hearths),
                   key=lambda q: q[0])
        if d > HEARTH_NEAR_M:
            parts.append(b)
            continue
        wide = max(float(t["size_m"][0]), float(t["size_m"][1]))
        parts.append(dict(b, at=[round(float(t["xy"][0]), 3), round(float(t["xy"][1]), 3),
                                 round(float(t.get("z") or 0.0) + 0.1, 3)],
                          diameter_m=round(min(float(b.get("diameter_m") or 0.9), HEARTH_FIRE_K * wide), 3)))
    return dict(plan, parts=parts)


DAIS_STEP_M = 0.30         # each step of a dais stands this far out past the one over it, in front and at its sides
DAIS_HIGH_M = (0.15, 0.9)  # a dais is no lower and no higher than this
DAIS_RISE_M = 0.25         # ... and one the drawing only speaks of has a step for each this much of its height


def _fit_look(t: dict) -> str:
    try:
        return str(json.loads(t.get("_key") or "[]")[1] or "")
    except (ValueError, IndexError, TypeError):
        return ""


def _fit_box(t: dict):
    try:
        b = json.loads(t.get("_key") or "[]")[0]
        return [float(v) for v in b] if isinstance(b, list) and len(b) == 4 else None
    except (ValueError, IndexError, TypeError):
        return None


def fit_dais(fit: dict | None, plan: dict) -> tuple:
    """(fit, plan, the ids of the fitted things built as a dais instead): a thing its drawing shows standing on a
    dais (a platform, a plinth, a podium, a stage) stands on one. The drawing shows a dais's faces only, its top
    hidden by what stands on it: shaped from that picture, the king's hall's two-step dais was a plank and a slab
    lying in front of the throne, and the throne stood in the air where its top should be, then on the bare floor
    (12-08). What the drawing has on the dais is the thing whose box stands on the dais's boxes; the dais is built
    of plain blocks under it, one for each step the drawing shows (each drawn dais thing is a step), as high in
    all as the thing was fitted off the floor, each step out past the one over it toward the room and at its
    sides. The plan's own dais block, guessed from words, gives way to it."""
    th = (fit or {}).get("things") or {}
    # (by what its look's first words name: a "bench near dais east" is a bench. Taken for the dais, it kept the
    # throne its drawing says stands on a step from getting one, 12-08)
    steps = {k: _fit_box(t) for k, t in th.items() if _fit_name(t) in DAIS_WORDS}
    steps = {k: b for k, b in steps.items() if b}
    said = None
    if not steps:
        # no dais among the drawing's things (it is the room's own, as its floor is), yet the drawing says of a
        # thing fitted off the floor that it stands on one ("on the low stone platform/step at the back"): the
        # king's hall drawn again, its throne was set on the bare floor before a dais the list did not hold (12-08)
        for k, t in th.items():
            w = set(re.findall(r"[a-z]+", str(t.get("held_said") or "").lower()))
            was_ = float(((fit.get("set_down") or {}).get(k) or {}).get("from_z") or 0.0)
            if t.get("held") == "floor" and was_ >= DAIS_HIGH_M[0] and w & (DAIS_WORDS | {"step", "steps"}) \
                    and min(t["size_m"][:2]) >= APART_THIN_M and (said is None or was_ > said[0]):
                said = (was_, k, "stone" in w)
        if said is None:
            return fit, plan, []
    y0, y1 = min([b[1] for b in steps.values()] or [0.0]), max([b[3] for b in steps.values()] or [0.0])
    x0, x1 = min([b[0] for b in steps.values()] or [0.0]), max([b[2] for b in steps.values()] or [0.0])
    on = (0.0, said[1]) if said else None
    for k, t in th.items() if steps else ():
        b = _fit_box(t)
        if k in steps or not b or t.get("held") in ("wall", "ceiling", "on", "built") or min(t["size_m"][:2]) < APART_THIN_M:
            continue
        over = (min(b[2], x1) - max(b[0], x0)) / max(1e-6, b[2] - b[0])
        if over >= 0.5 and y0 - 0.06 <= b[3] <= y1 and b[1] < y0 and (on is None or b[3] - b[1] > on[0]):
            on = (b[3] - b[1], k)                # (the tallest thing whose foot is on it: the seat, not its footstool)
    if on is None:
        return fit, plan, []
    k = on[1]
    out = {a: dict(t) for a, t in th.items() if a not in steps}
    t = out[k]
    was = float(((fit.get("set_down") or {}).get(k) or {}).get("from_z") or t.get("z") or 0.0)
    high = min(DAIS_HIGH_M[1], max(DAIS_HIGH_M[0], was if was >= DAIS_HIGH_M[0]
                                   else max([float(th[q]["size_m"][2]) for q in steps] or [DAIS_HIGH_M[0]])))
    n = len(steps) or max(1, min(3, round(high / DAIS_RISE_M)))       # (said only: a step for each rise of it)
    # the steps lead into the room: away from the wall the thing stands at, else toward the room's middle from the
    # side it is farther out on (a model's own front is not to be trusted for it: the throne's faced its wall)
    w_ = t.get("at_wall")
    along_y = w_ == "back" or (w_ not in ("left", "right") and abs(t["xy"][1]) >= abs(t["xy"][0]))
    front = -1.0 if w_ == "back" else 1.0 if w_ == "left" else -1.0 if w_ == "right" else \
        (-1.0 if (t["xy"][1] if along_y else t["xy"][0]) > 0 else 1.0)
    _, ax, h = _fit_rect(t)
    ex = [sum(abs(ax[i][j]) * h[i] for i in (0, 1)) for j in (0, 1)]      # (its footprint's half sizes, turned)
    wide = max([max(float(th[q]["size_m"][0]), float(th[q]["size_m"][1])) for q in steps] or [0.0])
    old = [b for b in plan.get("parts") or [] if b.get("kind") == "block"
           and set(re.findall(r"[a-z]+", str(b.get("name") or "").lower())) & DAIS_WORDS]
    look = " ".join(_fit_look(th[q]).lower() for q in steps) + (" stone" if said and said[2] else "")
    mats = plan.get("materials") or {}
    mat = next((b.get("material") for b in old if b.get("material")), None) or \
        next((m for m in (("stone",) if "stone" in look else ()) + ("timber", "stone") if m in mats), None) or \
        next((b.get("material") for b in plan.get("parts") or [] if b.get("kind") == "block" and b.get("material")), None)
    blocks = []
    for i in range(n):                           # (from the floor up: the lowest step the widest)
        out_ = DAIS_STEP_M * (n - 1 - i)
        half_w = max(wide / 2 if i == 0 else 0.0, (ex[0] if along_y else ex[1]) + DAIS_STEP_M / 2) + (out_ if i else 0.0)
        half_w = max(half_w, (ex[0] if along_y else ex[1]) + DAIS_STEP_M / 2 + out_)
        deep = 2 * (ex[1] if along_y else ex[0]) + DAIS_STEP_M / 2 + out_
        mid = (t["xy"][1] if along_y else t["xy"][0]) + front * (deep / 2 - (ex[1] if along_y else ex[0]))
        at = [t["xy"][0], mid] if along_y else [mid, t["xy"][1]]
        size = [2 * half_w, deep] if along_y else [deep, 2 * half_w]
        blocks.append({"kind": "block", "name": "dais" if n == 1 else f"dais step {i + 1}",
                       "at": [round(at[0], 3), round(at[1], 3), round(high * i / n, 3)],
                       "size_m": [round(size[0], 3), round(size[1], 3), round(high / n, 3)],
                       **({"material": mat} if mat else {}), "_drawn_dais": True})
    t["z"] = round(high, 3)
    plan = dict(plan, parts=[b for b in plan.get("parts") or [] if not any(b is o for o in old)] + blocks)
    return (dict(fit, things=out, dais={"under": k, "high_m": round(high, 3), "steps": n, "of": sorted(steps)}),
            plan, sorted(steps))


STAND_OVER_K = 1.0         # set on the floor from more than this many times its own height: it stood on a stand
STAND_WIDE_K = 0.7         # the stand is this much of the thing's footprint, each way
STAND_LEAST_M = 0.2        # ... and no thinner than this


def fit_stand(fit: dict | None, plan: dict) -> tuple:
    """(fit, plan, the ids stood on a stand): a thing its drawing has standing on the floor (fit_held), fitted
    higher off it than it is itself tall, was not floating and is not a thing of the floor: something of its own
    carried it down to the floor (a bust on its tall pedestal, a basin on its column). When that carrier is not
    among the fitted things, the thing keeps the height its drawing gave it and a plain block is built under it,
    from the floor to its foot. (Set on the floor, a chamber's bust lay by the skirting board as a severed head and
    nothing could be perched on it, 12-26.) A thing a dais was built under (fit_dais) has its own."""
    th = (fit or {}).get("things") or {}
    down = (fit or {}).get("set_down") or {}
    dais = ((fit or {}).get("dais") or {}).get("under")
    out, blocks, ids = {a: dict(t) for a, t in th.items()}, [], []
    mats = plan.get("materials") or {}
    mat = next((m for m in ("stone", "timber") if m in mats), None) or \
        next((b.get("material") for b in plan.get("parts") or [] if b.get("kind") == "block" and b.get("material")), None)
    for k, m in down.items():
        t = out.get(k)
        if not t or k == dais or m.get("on") != "floor" or m.get("into") or float(t.get("z") or 0.0) > 0.0:
            continue
        was, sz = float(m.get("from_z") or 0.0), [float(v) for v in t["size_m"][:3]]
        if was <= STAND_OVER_K * sz[2] or min(sz[:2]) < APART_THIN_M:
            continue
        _, ax, h = _fit_rect(t)
        ex = [sum(abs(ax[i][j]) * h[i] for i in (0, 1)) for j in (0, 1)]          # (its footprint's half sizes, turned)
        t["z"] = round(was, 3)
        blocks.append({"kind": "block", "name": f"stand under {k}",
                       "at": [round(float(t["xy"][0]), 3), round(float(t["xy"][1]), 3), 0.0],
                       "size_m": [round(max(STAND_LEAST_M, 2 * ex[0] * STAND_WIDE_K), 3),
                                  round(max(STAND_LEAST_M, 2 * ex[1] * STAND_WIDE_K), 3), round(was, 3)],
                       **({"material": mat} if mat else {}), "_drawn_dais": True})
        ids.append(k)
    if not ids:
        return fit, plan, []
    return (dict(fit, things=out, stands={k: down[k]["from_z"] for k in ids}),
            dict(plan, parts=list(plan.get("parts") or []) + blocks), ids)


APART_TOL_M = 0.10         # fitted things may stand this far into each other's boxes (a chair's seat under a table's edge)
APART_THIN_M = 0.20        # a thing thinner than this lies on a wall (a curtain, a window): it is in nothing's way
APART_LOW_M = 0.25         # ... and one lower than this lies on the floor (a rug, a fender, a hearth stone)
APART_ROUNDS = 12
APART_MOVES = 2            # one thing is moved at most this often
APART_FAR_M = 1.2          # ... and no farther than this
FIT_APART_FLOOR_M = 0.2    # what is fitted this near the floor stands on it


def _fit_rect(t: dict):
    a = math.radians(float(t.get("yaw_deg") or 0.0))
    c, s_ = math.cos(a), math.sin(a)
    return ([float(t["xy"][0]), float(t["xy"][1])], [(c, s_), (-s_, c)], [float(t["size_m"][0]) / 2, float(t["size_m"][1]) / 2])


def _fit_into(A, B):
    """How far two turned rectangles stand into each other, and the way out for the first: (metres, [dx, dy])."""
    (ca, ax, ha), (cb, bx, hb) = A, B
    d = (cb[0] - ca[0], cb[1] - ca[1])
    best = None
    for u in list(ax) + list(bx):
        ra = sum(abs(u[0] * ax[i][0] + u[1] * ax[i][1]) * ha[i] for i in (0, 1))
        rb = sum(abs(u[0] * bx[i][0] + u[1] * bx[i][1]) * hb[i] for i in (0, 1))
        along = d[0] * u[0] + d[1] * u[1]
        p = ra + rb - abs(along)
        if p <= 0:
            return 0.0, [0.0, 0.0]
        if best is None or p < best[0]:
            sg = -1.0 if along >= 0 else 1.0
            best = (p, [sg * u[0], sg * u[1]])
    return best


def fit_apart(fit: dict | None, room=None) -> dict | None:
    """The fit with no two standing things in the same space. Each thing is fitted to the drawing by itself
    (img3d/sheet_fit.py), and nothing kept two of them out of each other: the quarters' cot stood 0.34 m into its
    locker and the child lying on it lay through the locker's side (the engine's own check named it, 12-08). Two
    things whose boxes share more than APART_TOL_M, at heights that meet, are moved apart by the shortest way: the
    smaller one moves, one at a wall along that wall, neither out of the room. Thin things on walls and things
    that stand on another are left. Each move is said in "moved"."""
    th = (fit or {}).get("things") or {}
    if len(th) < 2:
        return fit
    out = {k: dict(t) for k, t in th.items()}
    # what stands on the floor and is no thin thing on a wall; a flat thing along a wall (a locker, a bookcase) is
    # in the way of others and is not itself moved
    # (a thing set on its wall that is thick enough stands in the room all the same: a fireplace)
    solid = [k for k, t in out.items() if float(t.get("z") or 0.0) < FIT_APART_FLOOR_M
             and min(float(v) for v in t["size_m"][:2]) >= APART_THIN_M and float(t["size_m"][2]) >= APART_LOW_M]
    area = lambda k: float(out[k]["size_m"][0]) * float(out[k]["size_m"][1])        # noqa: E731
    moved, stuck = {}, set()

    def inside(t, xy):
        if not room:
            return True
        _, ax, h = _fit_rect(t)
        ex = [sum(abs(ax[i][j]) * h[i] for i in (0, 1)) for j in (0, 1)]
        return all(abs(xy[j]) + ex[j] <= float(room[j]) / 2 + 0.02 for j in (0, 1))

    def into(k, m, xy=None):
        t, u = out[k], out[m]
        if min(t["z"] + t["size_m"][2], u["z"] + u["size_m"][2]) - max(t["z"], u["z"]) <= APART_TOL_M:
            return 0.0, [0.0, 0.0]
        return _fit_into(_fit_rect(dict(t, xy=xy) if xy else t), _fit_rect(u))

    def fixed(k):
        t = out[k]
        return bool((t.get("flat") and t.get("at_wall")) or _built_in(t) or t.get("_on_wall"))

    def clear_at(mv, xy, of=None):               # (a move that puts it into a third thing is no way out)
        # ... unless the third thing is a smaller one that can itself step aside, and does so in a later round: a
        # bed along a wall, its head in the fireplace, had a washstand and a table beside it, no clear spot along
        # the wall, and stayed in the fireplace (12-08)
        return inside(out[mv], xy) and all(into(mv, o, xy)[0] <= APART_TOL_M for o in solid if o != mv
                                           and (o == of or fixed(o) or area(o) >= area(mv)))

    for _ in range(APART_ROUNDS):
        pairs = [(into(k, m), k, m) for i, k in enumerate(solid) for m in solid[i + 1:]
                 if (k, m) not in stuck and not ((out[k].get("flat") or out[k].get("_on_wall")) and out[k].get("at_wall")
                                                 and (out[m].get("flat") or out[m].get("_on_wall")) and out[m].get("at_wall"))]
        pairs = [(p, way, k, m) for (p, way), k, m in pairs if p > APART_TOL_M]
        if not pairs:
            break
        p, way, k, m = max(pairs, key=lambda q: q[0])
        done = False
        # (what stands free before what stands at a wall, then the smaller one)
        for mv, sg in sorted(((k, 1.0), (m, -1.0)), key=lambda q: (bool(out[q[0]].get("at_wall")), area(q[0]))):
            t = out[mv]
            if fixed(mv) or len((moved.get(mv) or {}).get("out_of") or []) >= APART_MOVES:
                continue
            w0 = [sg * way[0], sg * way[1]]
            if t.get("at_wall"):                 # (at a wall: along it, the nearer way out first)
                al = [1.0, 0.0] if t["at_wall"] == "back" else [0.0, 1.0]
                first = 1.0 if w0[0] * al[0] + w0[1] * al[1] >= 0 else -1.0
                ways = [[al[0] * first, al[1] * first], [-al[0] * first, -al[1] * first]]
            else:
                ways = [w0, [-w0[1], w0[0]], [w0[1], -w0[0]]]
            best = None
            for w in ways:
                for n in range(1, int(APART_FAR_M / 0.02) + 1):
                    xy = [round(t["xy"][0] + 0.02 * n * w[0], 3), round(t["xy"][1] + 0.02 * n * w[1], 3)]
                    if not inside(t, xy):
                        break
                    if clear_at(mv, xy, m if mv == k else k):
                        if best is None or n < best[0]:
                            best = (n, xy)
                        break
            if best:
                rec = moved.setdefault(mv, {"from": list(t["xy"]), "out_of": []})
                rec["out_of"].append(m if mv == k else k)
                rec["to"] = t["xy"] = best[1]
                done = True
                stuck.clear()                    # (what had no way out may have one now)
                break
        if not done:
            stuck.add((k, m))
    return dict(fit, things=out, **({"moved": moved} if moved else {}),
                **({"stuck": sorted([list(q) for q in stuck])} if stuck else {}))


def fitted_pieces(pieces: list, fit: dict | None) -> list:
    """Each piece its fit has (img3d/sheet_fit.py: its made model stood on its outline in the drawing) where that
    stands it, turned so and that big; up off the floor, it hangs at that height."""
    th = (fit or {}).get("things") or {}
    out = []
    for p in pieces:
        t = th.get(p.get("id"))
        if not t or p.get("kind") == "terrain":
            out.append(p)
            continue
        q = {k: v for k, v in p.items() if k not in ("hangs_m", "at_z", "_plan_size_m")}
        q.update(at_xy=[float(v) for v in t["xy"][:2]], facing_xy=[float(v) for v in t["facing"][:2]],
                 _seen_size_m=[float(v) for v in t["size_m"][:3]], _measured=True, _fitted=True)
        if float(t.get("z") or 0.0) > FIT_FLOOR_M:
            q["hangs_m"] = round(float(t["z"]), 3)
        out.append(q)
    return out


def as_fitted(lay: dict, spec: dict, rec: dict, fit: dict | None) -> list:
    """The layout with each fitted piece exactly where its fit stands it (the layout's own rules moved it by their
    lights; a fitted piece the layout left out is put back). -> the ids set so."""
    th = (fit or {}).get("things") or {}
    by = {q.get("id"): q for q in lay.get("pieces") or []}
    done = []
    for p in spec.get("pieces") or []:
        t, r = th.get(p.get("id")), rec.get(p.get("id"))
        if not t or not r or p.get("_unseen") or p.get("kind") == "terrain":
            continue
        sx, sy, sz = (float(v) for v in r["size_m"][:3])
        x, y = float(t["xy"][0]), float(t["xy"][1])
        fx, fy = float(t["facing"][0]), float(t["facing"][1])
        hx, hy = (abs(fy) * sx + abs(fx) * sy) / 2, (abs(fx) * sx + abs(fy) * sy) / 2   # (its footprint, turned)
        q = by.get(p["id"])
        if q is None:
            q = {"id": p["id"], "name": f"{p['kind']}_{p['id']}", "kind": p["kind"], "asset": r["asset"],
                 "size_m": [sx, sy, sz], "flat": False, "seat": False, "look": p.get("look"), "generate": False}
            if L.own_name(p):                # (called by its own name as any piece is, place_layout.export: a thing
                q["called"] = L.own_name(p)  # stood by its fit was still "the work piece s2" in its keys' words, 12-08)
            lay["pieces"].append(q)
        for k in ("post_m", "post_at", "on", "on_z_m", "hang", "z_m", "wall"):
            q.pop(k, None)
        q.update(position=[round(x, 3), round(y, 3)], facing=[round(fx, 4), round(fy, 4)],
                 rect=[round(x - hx, 3), round(y - hy, 3), round(x + hx, 3), round(y + hy, 3)], fitted=True)
        if float(t.get("z") or 0.0) > FIT_FLOOR_M:
            q.update(hang=True, z_m=round(float(t["z"]), 3))
        done.append(p["id"])
    return done


OPEN_EDGE_IN_M = 0.3        # a thing measured off the stage stands this far inside its edge
OPEN_RAISED_M = 0.3        # a thing measured this far off the ground or more stands raised (a hung lantern)
OPEN_RAISED_SHARE = 0.5    # a measured thing in the open is up on something when raised this share of its own height
OPEN_EYE_BACK_M = 3.0      # the drawing's eye stands this far behind the people's middle


def measured_in_the_open(depth: dict, plan: dict) -> dict:
    """{piece id: {"at_xy", "_seen_size_m", "facing_xy"[, "at_z"]}}: each thing of a place in the open as its drawing
    measures it (img3d/concept_depth.py), at the scale the drawing's own words for sizes give (said_scale), its
    middle the stage's, on the stage. The measure's frame is the plan's: x to the right, y away from the drawing's
    eye, z up."""
    ks = said_scale(depth, None)
    if ks is not None and ks != 1.0:
        depth = scaled(depth, ks)
    st = plan.get("stage_m") or [14, 14]
    hw, hd = float(st[0]) / 2 - OPEN_EDGE_IN_M, float(st[1]) / 2 - OPEN_EDGE_IN_M
    # (the measure's own frame is a room's, centred on what it took for the room: in the open a 34 m "room" whose
    # middle was 15 m off the drawing's eye, and every thing stood at the stage's edge, 12-14. Each thing is taken
    # from the eye instead: as far ahead and aside as the drawing sees it, the eye OPEN_EYE_BACK_M behind the
    # people's middle, looking +y, so the people stand in the drawing's foreground and its things beyond)
    eye = [float(v) for v in (depth.get("eye") or [0.0, 0.0])[:2]]
    look = math.radians(90.0 - float(depth.get("eye_yaw_deg") or 0.0))
    out = {}
    for k, t in (depth.get("things") or {}).items():
        if not k.startswith("spec:") or not isinstance(t, dict) or len(t.get("xy") or []) < 2:
            continue
        rx, ry = float(t["xy"][0]) - eye[0], float(t["xy"][1]) - eye[1]
        r, b = math.hypot(rx, ry), math.atan2(ry, rx) - look
        x, y = -r * math.sin(b), r * math.cos(b) - OPEN_EYE_BACK_M
        rec = {"_drawn_xy": [round(x, 3), round(y, 3)]}        # (where it is drawn, on the stage or beyond it)
        x, y = max(-hw, min(hw, x)), max(-hd, min(hd, y))
        rec["at_xy"] = [round(x, 3), round(y, 3)]
        if len(t.get("size_m") or []) == 3 and all(float(v) > 0 for v in t["size_m"]):
            # (made at that size every way, as a fitted thing is: at its kind's own, a "landmark" barrel was 4 m)
            rec.update(_seen_size_m=[round(float(v), 3) for v in t["size_m"]], _measured=True, _fitted=True)
        if isinstance(t.get("facing"), list) and len(t["facing"]) == 2:
            rec["facing_xy"] = [float(v) for v in t["facing"]]
        # (raised by a good part of its own height: it stands on something. By less, its foot is hidden behind
        # what stands before it and it stands on the ground: of two donkeys side by side the far one, its legs behind
        # the near one, measured 0.3 m "up" and was stood on the near one's back, 12-27)
        own_h = float(t["size_m"][2]) if len(t.get("size_m") or []) == 3 else 0.0
        if float(t.get("raised_m") or 0.0) >= max(OPEN_RAISED_M, OPEN_RAISED_SHARE * own_h):
            rec["at_z"] = round(float(t["raised_m"]), 3)
        out[k[5:]] = rec
    return out


OPEN_NEAR_M = 4.0           # a drawn thing measured within this of the stage is one of the place's own near things


def near_drawn(sp: dict, depth: dict, sources: dict | None, measured: dict, plan: dict) -> list:
    """The drawing's own things of a place in the open, as a room's are (drawn_pieces): each one the drawing shows
    near (measured on the stage or within OPEN_NEAR_M of it), no vessel, made from its own cut of the drawing and
    stood where it is measured. What the drawing shows far off stays the land's and the plan's (the far shore, a
    town, the sky: laid by rule, scenes/world_land.py). In the open only the plan's own pieces were made: of twelve
    things a harbour's drawing was read, cut and measured for (its mooring posts, rope coils, lanterns, a wreath),
    none stood in its set, and the plan's guesses of them were moved about to stand for them (12-15)."""
    half = [float(v) / 2 + OPEN_NEAR_M for v in (plan.get("stage_m") or [14, 14])[:2]]
    near = {k for k, r in measured.items() if not r.get("_vessel") and isinstance(r.get("_drawn_xy"), list)
            and abs(float(r["_drawn_xy"][0])) <= half[0] and abs(float(r["_drawn_xy"][1])) <= half[1]}
    # (no opening of a building, which is the building's own, and nothing strung between two holds, which the world
    # builds along its rail or its posts: neither is a thing a cut of the drawing can be shaped into)
    own = [q for q in drawn_pieces(sp, depth, sources) if q.get("id") in near
           and _noun(q.get("look")) not in OPENING_KINDS and not re.search(HUNG_GREEN_RX, _noun(q.get("look")))]
    # (nor what the plan has from the drawing's own measure already: scenes/world_drawn.py fit)
    mine = of_measured(own, sp.get("_cut_boxes"), measured, plan)
    if mine:
        print("  drawn: the plan's own measured thing, or a part of one made whole, not made again: "
              + ", ".join(f"{k} ({v})" for k, v in sorted(mine.items())), flush=True)
    return [q for q in own if q.get("id") not in mine]


PART_INSIDE = 0.8           # a drawn thing this much of whose box lies in a made structure's box ...
PART_PAD_M = 0.5            # ... and which is measured to stand on that structure's ground, or this near it, is its part


def of_measured(own: list, boxes: dict | None, measured: dict, plan: dict) -> dict:
    """{a drawn thing's id: the plan part it is} for the drawing's near things that the plan has already, set down
    by the drawing's own measure: one whose box in the drawing is that part's box ("_box": the thing itself), or
    one inside the box of a structure made to order and standing on its ground (its column, its window: in its
    model). Made again from their own cuts, a colonnade's columns stood as loose pillars beside it and a temple was
    built twice (12-28). What only stands before a structure in the picture is measured off its ground, and stays."""
    def iou(a, b):
        i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
        return i / u if u > 0 else 0.0
    parts = [p for p in plan.get("parts") or [] if isinstance(p, dict) and isinstance(p.get("_box"), list) and len(p["_box"]) == 4]
    out = {}
    for q in own:
        b = (boxes or {}).get(q.get("id"))
        if not (isinstance(b, list) and len(b) == 4):
            continue
        same = next((p for p in parts if iou(b, p["_box"]) >= PART_SAME), None)
        if same:
            out[q["id"]] = str(same.get("name") or same.get("kind"))
            continue
        xy = (measured.get(q["id"]) or {}).get("_drawn_xy")
        area = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
        for p in parts:
            g, at, sz = p["_box"], p.get("at"), p.get("size_m")
            if not made_to_order(p) or not (isinstance(xy, list) and isinstance(at, list) and isinstance(sz, list) and len(sz) >= 2):
                continue
            inside = max(0.0, min(b[2], g[2]) - max(b[0], g[0])) * max(0.0, min(b[3], g[3]) - max(b[1], g[1])) / area
            if inside >= PART_INSIDE and abs(float(xy[0]) - float(at[0])) <= float(sz[0]) / 2 + PART_PAD_M \
                    and abs(float(xy[1]) - float(at[1])) <= float(sz[1]) / 2 + PART_PAD_M:
                out[q["id"]] = "part of " + str(p.get("name") or p.get("kind"))
                break
    return out


def _noun(name) -> str:
    """A thing's own noun: the last word of its name but for where it is ("deck barrel aft" is a barrel)."""
    w = [x for x in re.findall(r"[a-z]+", re.split(r"[,;(]", str(name or "").lower(), maxsplit=1)[0]) if x not in WHERE_WORDS]
    return re.sub(r"s$", "", w[-1]) if w else ""


def open_plan_less_drawn(plan: dict, own: list) -> dict:
    """The plan of a place in the open without its guess of a thing the drawing gave: a plain solid near the stage
    whose own noun is that of one of the drawing's things made (a barrel for a drawn barrel, a lantern for a drawn
    lantern). Both built, a quay had its barrels and lanterns twice. What the drawing gave no thing of stays: in the
    open the drawing's list is not the whole place (a deck's lanterns and barrels, out of its drawing's view)."""
    nouns = {_noun(q.get("look")) for q in own} - {""}
    if not nouns:
        return plan
    half = [float(v) / 2 + OPEN_NEAR_M for v in (plan.get("stage_m") or [14, 14])[:2]]

    def stood_for(p) -> bool:
        at = p.get("at") or p.get("from")
        # (what the drawing's own measure set down is no guess: three measured jars went for one drawn jar, 12-28)
        return not p.get("_land") and not p.get("_measured") and p.get("kind") in DRAWN_STANDS_FOR \
            and isinstance(at, list) and len(at) >= 2 \
            and _noun(p.get("name")) in nouns and abs(float(at[0])) <= half[0] and abs(float(at[1])) <= half[1]
    return dict(plan, parts=[p for p in plan.get("parts") or [] if not stood_for(p)])


VESSEL_RX = r"\b(ship|boat|brig|schooner|sloop|vessel|barque|trawler|smack|ketch|cutter|galleon)s?\b"
SHORE_PAST_M = 0.6         # a shore measured from its drawing ends this far past the outermost thing standing there
SHORE_LEAST = 2            # ... measured from no fewer things standing on the ground than this
SHIP_APART_M = 2.0         # vessels moored in a line along a shore lie this far apart
SHIP_DRAWN_END = 0.5       # a drawn vessel's measured middle is taken this share of its half length short of its own
SHIP_AHEAD_M = 2.0         # a vessel alongside that the drawing measures no place for: its near end this far before the eye
SHORE_KEEP_M = 2.0         # ... and leaves at least this much of the stage's land behind the people's middle


def shore_as_drawn(plan: dict, measured: dict) -> dict | None:
    """A world in the open whose land was cut back to the stage's edge on its water's side (scenes/world_land.py
    water_side) has that edge moved in to where its drawing shows it: just past the outermost thing the drawing
    stands on the ground that way (a post at the quay's edge, a bollard), and the vessels laid alongside the old edge
    moved in with it. At the stage's edge, a harbour's pilings, drawn at the water, stood 6 m inland on a plain of
    cobbles and its sea was a strip on the horizon (12-14). -> {"way", "edge_m", "ships"} of the change, or None."""
    ground = plan.get("ground") or []
    if not any("water" in str(g.get("material") or "") for g in ground):
        return None
    half = [float(v) / 2 for v in (plan.get("stage_m") or [14, 14])[:2]]
    land = []
    for g in ground:
        c, L = g.get("center"), g.get("extent_m")
        if "water" in str(g.get("material") or "") or not isinstance(c, list) or len(c) < 2 or not L:
            continue
        a = 0 if abs(float(c[0])) > abs(float(c[1])) else 1
        way = -1 if float(c[a]) > 0 else 1
        # (its edge at the stage's: water_side's cut; never a deck as wide as the stage, centred on it)
        if float(L) > 2 * half[a] + 1.0 and abs(float(c[a]) + way * (float(L) / 2 - half[a])) < 0.05:
            land.append((g, a, way, float(L)))
    if not land:
        return None
    _, a, way, _ = land[0]
    pts = [way * float(r["at_xy"][a]) for r in measured.values()
           if isinstance(r.get("at_xy"), list) and len(r["at_xy"]) == 2 and not r.get("at_z")]
    if len(pts) < SHORE_LEAST:
        return None
    edge = min(half[a], max(max(pts) + SHORE_PAST_M, SHORE_KEEP_M))
    if edge >= half[a] - 0.05:
        return None
    for g, a_, way_, L in land:
        if (a_, way_) != (a, way):
            continue
        c = [float(v) for v in g["center"]]
        c[a] = round(way * (edge - L / 2), 2)
        g["center"] = c
    # (and the plan's own slabs of that ground, unturned, cut back to it: a 20 x 10 m "cobblestone quay" block
    # centred on the stage ran 8 m out over the harbour past its drawn edge, and no water showed by the quay, 12-14)
    slabs = []
    for p in plan.get("parts") or []:
        nm = (re.findall(r"[a-z]+", str(p.get("name") or "").lower()) or [""])[-1]
        at, sz = p.get("at"), p.get("size_m")
        if p.get("kind") != "block" or nm not in GROUND_WORDS + GROUND_EXTRA or float(p.get("yaw_deg") or 0) % 180 \
                or not (isinstance(at, list) and isinstance(sz, list) and len(at) >= 2 and len(sz) >= 2):
            continue
        lo, hi = float(at[a]) - float(sz[a]) / 2, float(at[a]) + float(sz[a]) / 2
        near_, far_ = (lo, hi) if way > 0 else (-hi, -lo)
        if far_ <= edge + 0.01 or near_ >= edge:
            continue
        new_far = edge
        mid = (near_ + new_far) / 2
        at[a] = round(way * mid, 3)
        sz[a] = round(new_far - near_, 3)
        slabs.append(p.get("name"))
    moved = []
    # (the drawn vessels, nearest first: each of the plan's vessels alongside takes one's distance along the shore.
    # Laid where the plan put it, a harbour's brig filled the near right of its drawing's view, where the drawing
    # has open water and pilings and the ship lies 12 m off along the quay, 12-14)
    b_ = 1 - a
    drawn = sorted((float(r["_drawn_xy"][b_]) for r in measured.values()
                    if r.get("_vessel") and isinstance(r.get("_drawn_xy"), list)), key=abs)
    alongside = [p for p in plan.get("parts") or [] if p.get("kind") in ("ship", "boat") and isinstance(p.get("at"), list)
                 and len(p["at"]) >= 2 and way * float(p["at"][a]) >= half[a]]
    placed = []                                       # (along the shore: from, to) of each vessel laid where drawn
    for p in alongside:
        at = p["at"]
        at[a] = round(float(at[a]) - way * (half[a] - edge), 2)
        L_ = float(p.get("length_m") or 0.0)
        if drawn:
            # its middle where the drawn vessel's is, along the shore (the drawing sees its near end: the middle
            # lies half its length further off)
            d_ = drawn.pop(0)
            at[b_] = round(d_ + (L_ / 2 if d_ >= 0 else -L_ / 2) * SHIP_DRAWN_END, 2)
            placed.append((float(at[b_]) - L_ / 2, float(at[b_]) + L_ / 2))
        elif b_ == 1 and float(at[b_]) < L_ / 2 - OPEN_EYE_BACK_M + SHIP_AHEAD_M:
            # (one the drawing measures no place for lies before the drawing's eye, which looks +y from
            # OPEN_EYE_BACK_M behind the middle: where the plan moored it, a harbour's only ship lay beside and
            # behind the eye, out of every view its drawing has of it, 12-15)
            at[b_] = round(L_ / 2 - OPEN_EYE_BACK_M + SHIP_AHEAD_M, 2)
        moved.append(p.get("name"))
    for p in alongside:                               # (the others clear of those: moored beyond them, in a line)
        at, L_ = p["at"], float(p.get("length_m") or 0.0)
        lo, hi = float(at[b_]) - L_ / 2, float(at[b_]) + L_ / 2
        mine = (lo, hi) in placed
        for f_, t_ in sorted(placed):
            if not mine and lo < t_ + SHIP_APART_M and hi > f_ - SHIP_APART_M:
                lo, hi = t_ + SHIP_APART_M, t_ + SHIP_APART_M + L_
        if not mine:
            at[b_] = round((lo + hi) / 2, 2)
            placed.append((lo, hi))
    return {"way": ["x", "y"][a] if way > 0 else ["-x", "-y"][a], "edge_m": round(edge, 2), "ships": moved,
            **({"slabs": slabs} if slabs else {})}


ROW_LEAST = 3              # this many uprights of the plan standing in one line are a row
ROW_LINE_M = 0.5           # ... all within this of the line
ROW_IN_M = 0.4             # a row laid along a drawn shore stands this far inside its edge
ROW_HELD_M = 0.7           # what the plan stands this near one of a row's uprights hangs on it, and goes with it
ROW_NOT = ("ship", "boat", "building", "block", "rise", "cover", "town", "garland")


def row_along_shore(plan: dict, shore: dict) -> dict | None:
    """The plan's rows of uprights (ROW_LEAST poles in a line: a quay's mooring pilings) that reach out over the water
    of a shore taken from its drawing (shore_as_drawn) are laid along that shore's edge instead, just inside it,
    in their own order and as far apart, and what the plan hung on them goes with them (a lantern, a garland's
    ends, a gull). The plan wrote a harbour's pilings, garlands and lanterns along a waterside of its own across
    the stage; the drawing's water lay to the right, and the whole row stood in the harbour and behind the eye, the
    quay bare of its Christmas dressing (12-15). -> {"rows", "moved"} of the change, or None."""
    way_ = str((shore or {}).get("way") or "")
    if not way_ or (shore or {}).get("edge_m") is None:
        return None
    a, way, edge = (0 if way_.endswith("x") else 1), (-1 if way_.startswith("-") else 1), float(shore["edge_m"])
    b_ = 1 - a
    parts = plan.get("parts") or []

    def xy(v):
        return [float(v[0]), float(v[1])] if isinstance(v, list) and len(v) >= 2 else None
    ups = [q for q in parts if q.get("kind") == "pole" and xy(q.get("at")) and xy(q.get("to"))
           and math.dist(xy(q["at"]), xy(q["to"])) < 0.05]
    rows, used = [], set()
    for f in (0, 1):                                  # (rows along x share a y, rows along y share an x)
        for q in ups:
            if id(q) in used:
                continue
            row = [r for r in ups if id(r) not in used and abs(float(r["at"][f]) - float(q["at"][f])) <= ROW_LINE_M]
            if len(row) >= ROW_LEAST and any(way * float(r["at"][a]) > edge for r in row):
                rows.append((f, sum(float(r["at"][f]) for r in row) / len(row), row))
                used.update(id(r) for r in row)
    if not rows:
        return None
    moved = 0
    for f, c0, row in rows:
        posts = [xy(r["at"]) for r in row]

        def to_shore(v, f=f, c0=c0):
            """A point of the row's frame on the shore's: along the shore what it was along the row, and as far
            inside the edge as it was off the row's line."""
            u, off = float(v[1 - f]), float(v[f]) - c0
            out = list(v)
            out[a], out[b_] = round(way * (edge - ROW_IN_M) + off, 3), round(u, 3)
            return out

        def held(v, posts=posts):
            return xy(v) is not None and any(math.dist(xy(v), q) <= ROW_HELD_M for q in posts)
        for q in parts:
            if q.get("kind") in ROW_NOT[:-1] or q.get("_land"):
                continue
            ks = [k for k in ("at", "to", "from") if held(q.get(k))]
            if q.get("kind") != "garland" and "at" not in ks:
                continue
            for k in ks:
                q[k] = to_shore(q[k])
            moved += bool(ks)
        for v in (plan.get("spots") or {}).values():   # (and the spots the plan gave beside them)
            if isinstance(v, dict) and xy(v.get("at")) and any(math.dist(xy(v["at"]), q) <= 2 * ROW_HELD_M for q in posts):
                t = to_shore(v["at"])
                t[a] = way * min(way * t[a], edge - 2 * ROW_IN_M)
                v["at"] = t[:2]
    return {"rows": len(rows), "moved": moved}


BOARD_RX = r"\b(ramp|gang-?plank|gangway|plank|duckboards?|boardwalk)$"
BOARD_HEAD_RX = r"[,;(]|\b(connecting|leading|running|laid|lying|from|with|on|at|to|into|onto|against|beside|under|over|between)\b"
BOARD_M = (0.9, 0.08)      # a board to walk on: this wide and this thick ...
BOARD_L_M = (2.4, 5.0)     # ... and no shorter or longer than these
BOARD_PAST_M = 0.4         # one laid to a shore's edge reaches this far past it (onto what lies alongside)


def board_head(look: str) -> bool:
    """Whether a thing's own name (its look's words before what it joins or stands by) is a board to walk on."""
    head = re.split(BOARD_HEAD_RX, str(look or "").strip(), maxsplit=1, flags=re.I)[0]
    return bool(re.search(BOARD_RX, " ".join(re.findall(r"[a-z-]+", head.lower()))))


def boards_laid(measured: dict, words: dict, shore: dict | None) -> list:
    """A drawn board to walk on (a ramp, a gangplank: board_head) is a flat plank, BOARD_M wide and thick, as long
    as its drawing has it, lying on the ground; by a shore taken from the drawing it lies across the edge, its far
    end past it. Shaped from its picture and stood at its measured box, a harbour's "hinged ramp connecting the
    quay to the deck" was a 1.8 m square table in the middle of the quay (12-15). -> the ids laid."""
    out = []
    for k, r in measured.items():
        if not board_head(words.get(k, "")) or not isinstance(r.get("at_xy"), list):
            continue
        seen = r.get("_seen_size_m") or []
        L = min(BOARD_L_M[1], max(BOARD_L_M[0], math.hypot(*[float(v) for v in seen[:2]]) if len(seen) == 3 else 0.0))
        r.update(_seen_size_m=[BOARD_M[0], round(L, 2), BOARD_M[1]], _measured=True, _fitted=True, _board=True)
        r.pop("at_z", None)
        if shore and shore.get("edge_m") is not None:
            way_ = str(shore["way"])
            a, way = (0 if way_.endswith("x") else 1), (-1 if way_.startswith("-") else 1)
            at = [float(v) for v in r["at_xy"]]
            at[a] = round(way * (float(shore["edge_m"]) + BOARD_PAST_M - L / 2), 3)
            r["at_xy"] = at
            r["facing_xy"] = [float(way) if i == a else 0.0 for i in range(2)]
        out.append(k)
    return out


def aboard(plan: dict) -> dict | None:
    """A place on a ship's open deck: its stage is that deck, inside the rails, and no floor of its own lies round it.
    On a 14 m stage round a 7.5 m deck, with a plank ground the stage's size, the deck's crowd stood on its rails and
    out over the sea, and its things in the sea beside it (12-14). -> {"ship", "stage_m"} of the change, or None
    (no ship's deck holds the stage's middle, or the ship lies askew)."""
    import world_parts as WP
    for p in plan.get("parts") or []:
        if p.get("kind") != "ship" or not p.get("length_m"):
            continue
        try:
            d = WP.ship_deck(p)
        except (KeyError, TypeError, ValueError):
            continue
        yaw = float(d["yaw_deg"]) % 180
        if min(yaw, 180 - yaw) > 1 and abs(yaw - 90) > 1:
            continue
        along_x = min(yaw, 180 - yaw) <= 1
        hx, hy = ((d["size_m"][0], d["size_m"][1]) if along_x else (d["size_m"][1], d["size_m"][0]))
        if abs(d["at"][0]) > hx / 2 or abs(d["at"][1]) > hy / 2:
            continue
        st = list(plan.get("stage_m") or [14, 14, 10])
        # (the stage's middle stays the place's origin: as wide each way as the deck reaches from it)
        w_ = 2 * min(hx / 2 - abs(d["at"][0]), hx / 2 + abs(d["at"][0]))
        d_ = 2 * min(hy / 2 - abs(d["at"][1]), hy / 2 + abs(d["at"][1]))
        new = [round(min(float(st[0]), w_), 2), round(min(float(st[1]), d_), 2)] + [float(v) for v in st[2:3]]
        if new[:2] == [float(v) for v in st[:2]]:
            return None
        plan["stage_m"] = new
        plan["ground"] = [g for g in plan.get("ground") or [] if "water" in str(g.get("material") or "")
                          or not (isinstance(g.get("center"), list) and max(abs(float(v)) for v in g["center"][:2]) < 0.01
                                  and float(g.get("extent_m") or 0) <= max(float(v) for v in st[:2]) + 0.01)]
        return {"ship": p.get("name"), "stage_m": new}
    return None


MAST_RX = r"\bmasts?\b"
DECKHOUSE_RX = r"\b(cabin|deckhouse|deck house|wheelhouse|galley|hut|house)s?\b"


SAID_OFF_K = 4.0           # a drawn thing measured this many times the size its reader said it is was boxed wrong


def misboxed(measured: dict, depth: dict) -> list:
    """The measured things whose measure is SAID_OFF_K times or more the size the drawing's reader said they are, along
    the dimension said ("h": height, else the longest)."""
    said = {str(t.get("id")): t for t in depth.get("drawn") or [] if isinstance(t, dict) and t.get("said_m")}
    out = []
    for k, r in measured.items():
        t, sz = said.get(k), r.get("_seen_size_m")
        if not t or not isinstance(sz, list) or len(sz) != 3:
            continue
        got = float(sz[2]) if t.get("said_dim") == "h" else max(float(v) for v in sz)
        if got >= SAID_OFF_K * float(t["said_m"]):
            out.append(k)
    return out


def ship_as_drawn(plan: dict, measured: dict, names: dict, colours: dict | None = None) -> dict | None:
    """The ship a place is aboard (aboard), turned and masted as its drawing has it: turned end for end when the
    drawing has its cabin on the other side of the stage's middle from the ship's own, and its mainmast standing
    where the drawing's nearest mast is measured, along the ship. The deck's drawing looks forward to a green cabin
    with the mast 4 m off; built with its cabin behind the eye and its mast 9 m off, nothing of it was where its
    drawing has it (12-14). `names`: {piece id: its words}. -> what was done, or None."""
    import world_parts as WP
    ship = next((p for p in plan.get("parts") or [] if p.get("kind") == "ship" and p.get("length_m")
                 and _holds_origin(WP.ship_deck(p))), None)
    if not ship:
        return None

    def along(xy):
        d = WP.ship_deck(ship)
        a = math.radians(float(ship.get("yaw_deg") or 0.0))
        at = (ship.get("at") or [0, 0])[:2]
        return (xy[0] - float(at[0])) * math.cos(a) + (xy[1] - float(at[1])) * math.sin(a)

    drawn = {k: (str(names.get(k) or ""), r.get("_drawn_xy") or r.get("at_xy")) for k, r in measured.items()
             if isinstance(r.get("_drawn_xy") or r.get("at_xy"), list)}
    done = {}
    house_k = [k for k, (w, xy) in drawn.items() if re.search(DECKHOUSE_RX, w, re.I)]
    house = [drawn[k][1] for k in house_k]
    colour = next((colours[k] for k in house_k if (colours or {}).get(k)), None)
    if house and colour:
        # (its cabin in the drawing's colour: the drawn deck's cabin is green, built the kit's dark brown, 12-14)
        plan.setdefault("materials", {})["ship_cabin"] = {"like": "painted_timber", "color": colour}
        ship["cabin_material"] = "ship_cabin"
        done["cabin_colour"] = colour
    if house and ship.get("cabin", float(ship["length_m"]) >= 14) and along(house[0]) > 0:
        ship["yaw_deg"] = (float(ship.get("yaw_deg") or 0.0) + 180.0) % 360
        done["turned"] = True                 # (its cabin, at its stern, to the side the drawing has it)
    masts = sorted((xy for w, xy in drawn.values() if re.search(MAST_RX, w, re.I)), key=lambda q: math.hypot(*q))
    if masts:
        ship["masts_x"] = [round(along(masts[0]), 2)]
        done["mast_x"] = ship["masts_x"][0]
    return done or None


def drawn_colour(png, box: list, others: list) -> str | None:
    """The middle colour of a thing in its drawing: its box (shares of the picture) less what other things' boxes
    cover of it, as "#rrggbb"; None when too little of it is its own."""
    if not png or not Path(str(png)).exists() or not isinstance(box, list) or len(box) != 4:
        return None
    from PIL import Image
    im = Image.open(png).convert("RGB")
    im.thumbnail((256, 256))
    W, H = im.size
    px = im.load()
    own = []
    for j in range(int(box[1] * H), int(box[3] * H)):
        for i in range(int(box[0] * W), int(box[2] * W)):
            u, v = i / W, j / H
            if not any(b[0] <= u <= b[2] and b[1] <= v <= b[3] for b in others):
                own.append(px[i, j])
    if len(own) < 40:
        return None
    return "#%02x%02x%02x" % tuple(sorted(c[k] for c in own)[len(own) // 2] for k in range(3))


def _holds_origin(d: dict) -> bool:
    a = math.radians(float(d["yaw_deg"]))
    lx = -d["at"][0] * math.cos(a) - d["at"][1] * math.sin(a)
    ly = d["at"][0] * math.sin(a) - d["at"][1] * math.cos(a)
    return abs(lx) <= d["size_m"][0] / 2 and abs(ly) <= d["size_m"][1] / 2


def with_world(sp: dict, plan: dict, sources=None, depth: dict | None = None, fit: dict | None = None) -> dict:
    """The place as a spot of its story's solid world (sets/world_parts.py for_place): laid out as a floor in the
    open of the plan's stage size with no wall of its own, the world's solids standing round it and on it. Each
    piece the plan gives a spot stands there. `depth`: its drawn sheet measured (img3d/concept_depth.py): the room
    that size, and each piece the sheet shows where it shows it and as big."""
    # a sheet measured too thinly is not trusted: with fewer than MEASURED_LEAST things placed, the room is laid out
    # by its plan, as before it was measured (12-04: a reading of the study's sheet gave every piece one box, two
    # things were measured, and the room stood 6 by 8.5 m with its desk and chairs gone)
    if depth and len([k for k in (depth.get("things") or {}) if k.startswith("spec:")]) < MEASURED_LEAST:
        depth = None
    on_ = aboard(plan)
    if on_:
        print(f"  aboard: the stage is {on_['ship']}'s open deck, {on_['stage_m'][0]} x {on_['stage_m'][1]} m",
              flush=True)
    # a place in the open: its drawing measured for where each thing stands and how big, and nothing else (no room is
    # shaped from it, no walls, no fits). Placed by the plan's spots alone, a ship deck's things stood all at its
    # middle, a 4 m barrel where its drawing has the mast, the mast 9 m off at the ship's usual place (12-14)
    measured, open_eye = {}, {}
    if depth and str(sp.get("sheet", sp).get("kind") or "") == "outdoors":
        measured = measured_in_the_open(depth, plan)
        named = {str(t.get("id")): str(t.get("name") or "") for t in depth.get("drawn") or [] if isinstance(t, dict)}
        wrong = misboxed(measured, depth)
        if wrong:
            # (a drawn thing measured far past the size the drawing's reader gave it was boxed wrong: a harbour's
            # "evergreen garland", said 1 m, was boxed over its ship and sail, measured 12 m, and built a 12 m grey
            # shape before the eye, 12-14). Its measure is not used, and a piece cut from the drawing for it alone
            # is not made
            for k in wrong:
                measured.pop(k, None)
            sp["pieces"] = [q for q in sp.get("pieces") or [] if not (q.get("id") in wrong and q.get("source"))]
            print(f"  misboxed: {', '.join(f'{k} ({named.get(k, k)})' for k in wrong)}: not measured", flush=True)
        for k, r in measured.items():            # (which of them are vessels: the plan's ships go where they are drawn)
            pc = next((q for q in sp.get("sheet", sp).get("pieces") or sp.get("pieces") or [] if q.get("id") == k), {})
            if re.search(VESSEL_RX, f"{pc.get('kind') or ''} {pc.get('look') or ''} {named.get(k, '')}", re.I):
                r["_vessel"] = True
        own = near_drawn(sp, depth, sources, measured, plan)
        if own:
            n_ = len(plan.get("parts") or [])
            plan = open_plan_less_drawn(plan, own)
            if len(plan.get("parts") or []) != n_:
                print(f"  drawn: {n_ - len(plan['parts'])} of the plan's guesses of them not built", flush=True)
            sp["pieces"] = list(sp.get("pieces") or []) + own
            print(f"  drawn: {len(own)} of the drawing's own near thing(s) made from their cuts: "
                  + ", ".join(f"{q['id']} ({named.get(q['id'], '')})" for q in own), flush=True)
        words_ = {str(q.get("id")): f"{q.get('kind') or ''} {q.get('look') or ''}"
                  for q in sp.get("sheet", sp).get("pieces") or sp.get("pieces") or []}
        bx_ = depth.get("boxes") or {}
        cols_ = {k: drawn_colour(sp.get("_sheet_png"), bx_.get(k), [b for q, b in bx_.items() if q != k and b])
                 for k in measured if bx_.get(k)}
        on_ship = ship_as_drawn(plan, measured, {k: f"{words_.get(k, '')} {named.get(k, '')}" for k in measured},
                                cols_)
        for k, c_ in cols_.items():              # (each drawn thing's own colour: a plain piece of it is that colour)
            if c_ and k in measured:
                measured[k]["_drawn_colour"] = c_
        if on_ship:
            print(f"  ship: as drawn: {on_ship}", flush=True)
        shore = shore_as_drawn(plan, measured)
        if shore:
            print(f"  shore: as drawn, {shore['edge_m']} m out toward {shore['way']} (was the stage's edge)"
                  + (f"; moved in alongside it: {', '.join(map(str, shore['ships']))}" if shore["ships"] else ""), flush=True)
        row = row_along_shore(plan, shore) if shore else None
        if row:
            print(f"  shore: {row['rows']} row(s) of the plan's uprights laid along it, {row['moved']} part(s)", flush=True)
        laid = boards_laid(measured, {k: words_.get(k, "").split(" ", 1)[-1] or named.get(k, "") for k in measured}, shore)
        if laid:
            print(f"  boards: laid flat{' across the shore' if shore else ''}: {', '.join(laid)}", flush=True)
        # (and its drawing's eye, in the same frame: OPEN_EYE_BACK_M behind the stage's middle, as high as the
        # drawing sees from, so the set is seen and painted from where its drawing was: with no eye camera a ship's
        # deck and a harbour were never set beside their drawings nor painted before their keys, 12-14)
        e_ = depth.get("eye") or []
        if len(e_) >= 3:
            k_ = said_scale(depth, None) or 1.0
            open_eye = {"_sheet_eye": [0.0, -OPEN_EYE_BACK_M, round(max(0.5, float(e_[2]) * k_), 3)],
                        "_sheet_hfov": depth.get("hfov_deg")}
        depth, fit = None, None
    least = kind_least(sp.get("sheet", sp).get("kind"))
    fit = good_fits(fit)
    fit = flat_on_wall(fit, depth)          # (before any rescaling: the fit and the measure in one frame)
    ks = said_scale(depth, fit) if depth else None
    if depth and ks is not None:
        # (the drawing's own words for its things' sizes set its scale: no rule of kinds after them, and the room
        # is as it measures, measured_room)
        depth, fit = dict(scaled(depth, ks) if ks != 1.0 else depth, _scale_ok=True, _said_scale=round(ks, 3)), \
            fit_scaled(fit, ks)
    elif depth:
        d0 = float(depth["room_m"][0]) if depth.get("room_m") else 0.0
        depth = depth_at_scale(depth, least)
        if d0 > 0 and depth.get("room_m"):
            fit = fit_scaled(fit, float(depth["room_m"][0]) / d0)
    # (measured first, the curtains then beside the windows where the drawing has them)
    plan = curtains_aside(measured_room(same_things(sp, own_parts(sp, plan)), depth, least=least))
    plan = drawn_dressing(plan, sp) if depth else drawn_hangings(plan, sp)
    if not plan.get("_measured"):
        plan = front_clear(plan)        # (a measured room stands as its drawing has it: its eye is the camera's)
    plan = bare_walls(plan, sp, depth)
    props, plan = world_props(sp, plan, sources=sources)
    hung_was = [q for q in plan.get("parts") or [] if q.get("kind") == "garland"]
    plan = plan_less_drawn(plan, depth, sources)
    sp = dict(sp, kind="outdoors", openings=[], outside="", _open_top=True, _edge_m=STAGE_NO_EDGE_M,
              _picture_stage=True, _solid_world=plan,
              _room_m=[float(plan["stage_m"][0]), float(plan["stage_m"][1]),
                       max(float(plan["stage_m"][2]), OPEN_TOP_STAGE_M)])
    # (the world has its own doorways, in its shell: a phrase that named one of the spec's openings names the floor)
    gone = {o.get("id") for o in (sp.get("sheet", sp).get("openings") or []) if isinstance(o, dict)} | \
        {v for v in (sp.get("named_places") or {}).values() if isinstance(v, str) and re.fullmatch(r"o\d+", v)}
    if sp.get("named_places"):
        sp["named_places"] = {k: ("floor" if v in gone else v) for k, v in sp["named_places"].items()}
    spots = plan.get("spots") or {}
    sp["pieces"] = [dict(p, at_xy=[float(v) for v in spots[p["id"]]["at"][:2]],
                         **({"facing_xy": spots[p["id"]]["facing"]} if spots[p["id"]].get("facing") else {}),
                         **({"at_z": spots[p["id"]]["z"]} if spots[p["id"]].get("z") is not None else {}),
                         # (as big as the plan drew it from the drawing: the study's "large writing desk" was made
                         # at a desk's usual size and stood as a small cabinet among its chairs, 12-04)
                         **({"_seen_size_m": own_frame(spots[p["id"]]["size_m"],
                                                       spots[p["id"]].get("facing") or p.get("facing_xy"))}
                            if len(spots[p["id"]].get("size_m") or []) == 3 and not p.get("_seen_size_m") else {}))
                    if p.get("id") in spots and p.get("kind") != "terrain" else p
                    for p in sp.get("pieces") or [] if p.get("kind") != "terrain"] + props
    # (a piece the drawing shows as part of a structure made whole from its cut is in that model already)
    sp["pieces"], nmd = parts_of_made(sp["pieces"], sp.get("_cut_boxes"), sp.get("named_places"))
    if nmd is not None:
        sp["named_places"] = nmd
    if measured:
        # (where the drawing has it, as big: over the plan's spot; the plan's spot follows it)
        # (but for a thing set down by the drawing's own measure already, world_props "_drawn_at": the room's
        # measure sets things against walls the open has none of)
        sp["pieces"] = [dict(p, **measured[p["id"]]) if p.get("id") in measured and not p.get("_drawn_at") else p
                        for p in sp["pieces"]]
        print(f"measured: {len(measured)} thing(s) stood where the drawing has them: "
              + ", ".join(f"{k} {v['at_xy']}" for k, v in sorted(measured.items())), file=sys.stderr)
        plan = dict(plan, spots={k: (dict(v, at=list(measured[k]["at_xy"])) if k in measured and isinstance(v, dict)
                                     else v) for k, v in (plan.get("spots") or {}).items()})
        sp["_solid_world"] = plan
    # (a thing the plan stands on its solids, a mantel, a desk, stands there: it hangs on no post)
    sp["pieces"] = [{k: v for k, v in p.items() if k != "hangs_m"} if p.get("at_z") is not None else p
                    for p in sp["pieces"]]
    # (the place's own pieces too: each shaped from its picture in the sheet, where the sheet shows it)
    sp["pieces"] = [dict(p, source=str(sources[p["id"]])) if (sources or {}).get(p.get("id")) and not p.get("source")
                    and Path(str(sources[p["id"]])).exists() else p for p in sp["pieces"]]
    sp["pieces"] = not_in_the_way(sp["pieces"] + drawn_pieces(sp, depth, sources), fit)
    fit = fit_held(fit, (depth or {}).get("room_m"))     # (each raised thing held by what its drawing says holds it)
    for k_, m_ in ((fit or {}).get("set_down") or {}).items():
        print(f"fit: {k_} was {m_['from_z']} m up with nothing under it: set on {m_['on']}"
              + (f", built into the {m_['into']} wall" if m_.get("into") else ""), file=sys.stderr)
    fit = fit_staged(fit, (depth or {}).get("room_m"))   # (the director's layout for the scene: scenes/blocking.py)
    for k_, m_ in ((fit or {}).get("staged") or {}).items():
        print(f"fit: {k_} moved for the scene, {m_['said']}: {m_['from']} -> {m_['at']}", file=sys.stderr)
    fit = fit_square(fit, (depth or {}).get("room_m"))   # (what stands at a wall stands square to it, against it)
    for k_, m_ in ((fit or {}).get("squared") or {}).items():
        print(f"fit: {k_} squared to its wall: {m_['yaw'][0]} -> {m_['yaw'][1]} degrees"
              + (f", set against it at {m_['xy'][1]}" if m_.get("xy") else ""), file=sys.stderr)
    fit = fit_level(fit)                     # (what hangs in a room hangs at one height; a curtain at its window)
    for k_, m_ in ((fit or {}).get("levelled") or {}).items():
        print(f"fit: {k_} hung level with {m_['with']}: {m_['z'][0]} -> {m_['z'][1]} m", file=sys.stderr)
    fit, plan, dais_ = fit_dais(fit, plan)   # (what the drawing has on a dais stands on one, built of steps)
    if dais_:
        print(f"fit: {fit['dais']['under']} stands on a dais of {fit['dais']['steps']} step(s), "
              f"{fit['dais']['high_m']} m high, built of blocks (for {', '.join(dais_)})", file=sys.stderr)
        sp["pieces"] = [p for p in sp["pieces"] if p.get("id") not in dais_]
    fit, plan, stood_ = fit_stand(fit, plan)  # (what stood on a stand of its own that was not fitted keeps one)
    for k_ in stood_:
        print(f"fit: {k_} stays {fit['stands'][k_]} m up, on a stand built under it", file=sys.stderr)
    fit = fit_apart(fit, (depth or {}).get("room_m"))      # (no two standing things in the same space)
    for k_, m_ in ((fit or {}).get("moved") or {}).items():
        print(f"fit: {k_} moved from {m_['from']} to {m_['to']}: it stood in {', '.join(m_['out_of'])}", file=sys.stderr)
    for a_, b_ in (fit or {}).get("stuck") or []:
        print(f"fit: {a_} and {b_} stand in each other and neither has room to move", file=sys.stderr)
    plan = fire_in_hearth(plan, fit)         # (a fire of a fitted fireplace burns in it, where the drawing has it)
    sp["pieces"] = blocked(fitted_pieces(measured_pieces(sp["pieces"], depth), fit), depth)
    was = {p.get("id") for p in sp["pieces"]}
    plan, sp["pieces"] = drawn_openings(plan, sp["pieces"], depth, fit, sp.get("_sheet_png"))
    sp["pieces"] = fitted_or_out(sp["pieces"], fit)
    # (after the drawn pieces with no fit are out: before it, the drawn garland still stood in the list, 12-15)
    n_ = len(plan.get("parts") or [])
    plan = hung_in_room(garlands_kept(plan, hung_was, sp["pieces"]))
    if len(plan.get("parts") or []) != n_:
        print(f"  garlands: the plan's {len(hung_was)} kept (no drawn one stands as a piece)", flush=True)
    # (a piece that went, a doorframe now a doorway in its wall: a place the plan sends people to by it is the floor,
    # and no relation names it. Left naming it, the stable's "by the wooden doorframe" was a place the set lacked,
    # and its set was not built, 12-06)
    went = was - {p.get("id") for p in sp["pieces"]}
    if went:
        if sp.get("named_places"):
            sp["named_places"] = {k: ("floor" if v in went else v) for k, v in sp["named_places"].items()}
        if sp.get("relations"):
            sp["relations"] = [r for r in sp["relations"] if not {r.get("a"), r.get("b"), r.get("c")} & went]
    # (a thing made from its own picture of the drawing is made as its shape comes, by its longest side, until its
    # fit has sized it: stretched first to its box's guess, the quarters' bunk was as deep as long and no turn of it
    # lay on its outline, 12-05)
    sp["pieces"] = [dict(p, _drawn_fit="fitted" if p.get("_fitted") else "natural")
                    if p.get("source") and p.get("kind") != "terrain" else p for p in sp["pieces"]]
    # a piece its drawing does not show, that the story's words do not name, is left out: built from its drawing, the
    # room holds what the drawing holds (12-04: the forge's plan listed a cabinet, a barrel, a quenching trough and
    # scrap the drawing has none of; the cabinet stood before the hearth). A piece the words name stays
    sp = named_to_drawn(left_unseen(named_as_drawn(sp, depth), depth))
    plan = blocks_follow(plan, sp["pieces"])
    plan, sp["pieces"] = dais_under(plan, sp["pieces"])
    sp["_solid_world"] = plan
    # (and a twin its twin's picture and measured size, after the measuring: made once, the same thing twice)
    by_id = {p.get("id"): p for p in sp["pieces"]}
    # (its own measured size kept: the study's rear bookcase, measured, was given its twin's size, 12-04)
    sp["pieces"] = [dict(p, **{k: by_id[p["_twin_of"]][k] for k in ("source", "_seen_size_m") if by_id[p["_twin_of"]].get(k)
                               and not (k == "_seen_size_m" and p.get("_measured"))})
                    if p.get("_twin_of") in by_id else p for p in sp["pieces"]]
    # (no rule stands an unmeasured twin as its twin's mirror: a guess at what the drawing shows, it put the study's
    # second bookcase behind the camera, 12-04; an unmeasured thing moves with its measured neighbour, above)
    # (not in a room stood by its drawing's own things: each curtain there is the one its drawing shows, made from
    # its picture and stood by its fit. The rule made the study's dark red curtains again from words, as twins at
    # each window, and they stood pink, 12-05)
    # (nor in one that will be: before its things are fitted, the first time through, the rule made the study's
    # second drawn curtain its first one's twin, so it was never made from its own picture nor fitted, and a red
    # curtain of the library's stood for it on the wrong wall, 12-06)
    made = [t for t in (depth or {}).get("drawn") or [] if (sources or {}).get(t.get("id"))]
    sp["pieces"] = desk_chairs(sp["pieces"] if drawn_first(fit) or len(made) >= DRAWN_LEAST
                               else curtains_at_windows(sp["pieces"], plan))
    # a piece with no picture of its own in the sheet is made as the sheet was read to show it: the study's
    # armchair, its box shared, was the library's plain grey one where its drawing has a dark frame and a patterned
    # seat (12-04)
    # (one cut from the sheet too: it is in the sheet's colour, made in it, as the shape model pales what it is given:
    # the study's side bookcase, cut from its drawing, stood grey, 12-04)
    sp["pieces"] = [dict(p, look=f"{p['look'].split(';')[0].rstrip('. ')}, {sw}" + (";" + p["look"].split(";", 1)[1]
                                                                                     if ";" in p["look"] else ""),
                         **({"_sheet_said": True} if p.get("source") else {"_own_words": True}))
                    if p.get("look") and p.get("kind") not in ("work_piece", "terrain")
                    and (sw := sheet_words(sp.get("_sheet_shows"), p.get("kind") or "")) and sw not in p["look"]
                    else p for p in sp["pieces"]]
    if fit and fit.get("things"):
        sp["_sheet_fit"] = fit                   # (the layout stands each fitted piece exactly so: build as_fitted)
    sp.update(open_eye)
    if (depth or {}).get("eye"):
        sp["_sheet_eye"] = depth["eye"]          # (where the drawing was seen from: a camera stands there)
        sp["_sheet_hfov"] = depth.get("hfov_deg")
        if depth.get("boxes"):                   # (and where it shows each piece: the set's blocks checked against it)
            sp["_sheet_boxes"] = depth["boxes"]
            sp["_sheet_cam"] = {"eye": depth["eye"], "hfov_deg": depth.get("hfov_deg"),
                                **({"camera": depth["camera"]} if depth.get("camera") else {})}   # (its exact camera)
    return sp


def with_looks(pieces: list, looks: dict) -> list:
    """Each piece the set check found unlike its drawing (story_keys set_like) given its shape in the drawing's own
    words: its look's first part replaced, the rest (its period) kept; a new look is a new piece to make. One with
    its own picture cut from the sheet keeps that and its look, and is drawn from the picture again ("_remake")."""
    out = []
    plain = set(looks.get("_plain") or [])
    for p in pieces:
        if p.get("id") in plain:
            # (made again and still not the drawing's thing: a plain solid of its measured size, story_keys)
            out.append(dict(p, _plain=True))
            continue
        lk = looks.get(p.get("id"))
        if not lk or not isinstance(lk, str):
            out.append(p)
            continue
        if p.get("source") and Path(str(p["source"])).exists():
            # (a thing with its own picture cut from the drawing is made again from that picture, drawn anew: its
            # words are no better than the picture they were read from, and made from them it was some other
            # thing of its name, 12-05)
            out.append(dict(p, _remake=max(1, int(p.get("_remake") or 0))))
            continue
        rest = str(p.get("look") or "").split(";", 1)
        q = dict(p, look=lk.rstrip(". ") + (";" + rest[1] if len(rest) > 1 else ""), _look_drawn=True)
        q.pop("source", None)
        out.append(q)
    return out

DRAWN_AS_KEYS = ("at_xy", "at_z", "facing_xy", "hangs_m", "_seen_size_m", "_measured", "source")


HEAD_STOPS = ("of", "with", "in", "on", "for", "from", "by", "at", "under", "over", "beside", "against")


def _head(look: str) -> str:
    """A look's head noun: the last word before its first comma, colon or preposition ("manger, a rectangular wooden
    ..." -> "manger"; "A long wooden bench of plain oak, ..." -> "bench", not "oak": by the last word of the whole
    clause the hall's bench was its "oak", found that word in the long table's look, took the table's place in the
    drawing and left the table out, 12-06)."""
    w = re.findall(r"[a-z]+", re.split(r"[,:;]", str(look or "").lower(), 1)[0])
    for i, x in enumerate(w):
        if x in HEAD_STOPS and i:
            w = w[:i]
            break
    return w[-1] if w else ""


def not_shown(sp: dict, depth: dict | None) -> set:
    """The ids of the pieces a place's drawing does not show: the ones its sheet's reading says (depth "unseen"),
    and a piece the sheet was never looked through for (depth "asked": every piece it was; not a thing taken from the
    drawing itself, nor the people and the ground, which it is not asked about). (12-07: the stable's plan "barrel"
    was in no list of its sheet's reading, was neither measured nor unseen, and stood before the bench by the
    plan's guess, hiding the stool.)"""
    unseen, asked = set((depth or {}).get("unseen") or []), set((depth or {}).get("asked") or [])
    if asked:
        unseen |= {p["id"] for p in sp.get("pieces") or [] if p.get("id") not in asked and not p.get("_drawn")
                   and not p.get("_measured") and p.get("kind") not in ("bystander", "terrain")}
    return unseen


GROUND_WORDS = ("floor", "deck", "ground", "room", "quay", "street", "yard", "field", "shore", "beach", "road", "lawn",
                "courtyard", "square")   # a phrase's word for the place's own ground: never a piece's (named_to_drawn)
GROUND_EXTRA = ("wharf", "pier", "jetty", "dock", "pavement", "terrace", "platform", "cobbles", "cobblestones",
                "paving", "slipway", "embankment")    # ... and the rest of a ground's words, for a plan's solids
FLOOR_KINDS = ("rug",)    # what a place phrase lands on when the plan had nothing else: the floor, or a rug on it


def named_to_drawn(sp: dict) -> dict:
    """A place phrase the plan sent to the floor or a rug for want of the thing it names, sent to that thing once the
    drawing has given the room one: the noun of the phrase that names a piece (by its kind, the kind's other names
    or its look's first words), the first in the phrase. (12-10: the sitting room's plan had no fireplace and no
    window, "by the window", "near the fireplace", "by the mantelpiece" were all its rug, and Helen, risen from
    the window seat, stood in the middle of the room by the camera.)"""
    named = sp.get("named_places") or {}
    pieces = [q for q in sp.get("pieces") or [] if not q.get("_unseen")]
    kind = {q["id"]: q.get("kind") for q in pieces}
    moved = {ph: v for ph, v in named.items() if v == "floor" or kind.get(v) in FLOOR_KINDS}
    if not moved:
        return sp
    K = json.loads((HERE.parent / "places" / "piece_kinds.json").read_text())["kinds"]
    of_word = {}                                     # a single word -> the kind it names
    for kk, kv in K.items():
        for n in [kk.replace("_", " ")] + [str(x).lower() for x in kv.get("synonyms") or []]:
            if " " not in n:
                of_word.setdefault(n, kk)

    def names(q, w):
        # (what the piece is: its look's words up to the first comma or preposition. With the whole first clause,
        # "a tall wooden mast rising from the deck" named the deck: "in the centre of the deck" and "toward the
        # deck" went to the mast, and the ship's set had no room for its people round it, 12-10)
        first = look_head(q.get("look"))
        kk = of_word.get(w)
        return w in first or (kk is not None and (q.get("kind") == kk or kk.replace("_", " ") in first
                                                   or bool(first & {str(x).lower() for x in (K.get(kk) or {}).get("synonyms") or []})))
    out = dict(named)
    for ph, v in moved.items():
        for w in re.findall(r"[a-z]+", ph.lower()):
            if w in ("the", "of", "by", "on", "in", "near", "beside", "left", "right", "centre", "center", "picture",
                     "toward", "towards", "before", "at", "a", "an") or w in GROUND_WORDS:
                continue
            hit = [q["id"] for q in pieces if q["id"] != v and kind.get(q["id"]) not in FLOOR_KINDS and names(q, w)]
            if hit:
                out[ph] = hit[0]
                print(f"named place {ph!r}: {v} -> {hit[0]}, the {w} the drawing gave the room", file=sys.stderr)
                break
    return dict(sp, named_places=out)


def named_as_drawn(sp: dict, depth: dict | None) -> dict:
    """A piece the story names that its drawing was not found to show takes the place of an unnamed measured piece
    of its name (its look's head word in that one's look): the one the drawing shows is it, where the drawing
    has it, and the other is left out. (12-05: the stable's "manger" was asked for as a cradle, not found, and kept
    as the story names it; the plan's "left manger trough" was measured where the drawing has it, and the manger
    stood a huge crate at the back by the plan's guess.)"""
    unseen = not_shown(sp, depth)
    if not unseen:
        return sp
    free = {p["id"] for p in L._unnamed(sp)}
    named = set((sp.get("named_places") or {}).values())
    said = {q["id"] for q in sp.get("pieces") or [] if q.get("phrases") or q.get("id") in named}
    pieces = list(sp.get("pieces") or [])
    taken = set()
    for i, p in enumerate(pieces):
        if p.get("id") not in unseen or p.get("id") in free or p.get("_measured"):
            continue
        heads = {h for h in (_head(p.get("look")), str(p.get("kind") or "").replace("_", " ")) if h and len(h) > 2}
        for j, q in enumerate(pieces):
            if j in taken or j == i or not q.get("_measured") or q.get("id") in said:
                continue
            # (in the drawn one's own first clause: what it is, not what it is made of or stands by)
            if heads & set(re.findall(r"[a-z]+", re.split(r"[,:;]", str(q.get("look") or "").lower(), 1)[0])):
                pieces[i] = dict(p, **{k: q[k] for k in DRAWN_AS_KEYS if k in q}, _drawn_as=q["id"])
                pieces[j] = dict(q, _unseen=True)
                taken.add(j)
                unseen.discard(p.get("id"))
                break
    return dict(sp, pieces=pieces)


def left_unseen(sp: dict, depth: dict | None) -> dict:
    """The place without the pieces its drawing does not show (depth "unseen", scenes/concept.py sheet_props) and
    the story's words do not name (place_layout._unnamed); the ones left out in "_unseen_left_out"."""
    unseen = not_shown(sp, depth)
    free = {p["id"] for p in L._unnamed(sp)} if unseen else set()
    gone = [p["id"] for p in sp.get("pieces") or [] if p.get("id") in unseen and p.get("id") in free]
    if not gone:
        return sp
    # (marked, not removed: the spec this writes is also the list the drawing is searched for its pieces by; removed
    # there, a piece was never looked for again, nothing said it unseen, and it came back every other build, 12-04)
    return dict(sp, pieces=[dict(p, _unseen=True) if p.get("id") in gone else p for p in sp["pieces"]],
                _unseen_left_out=gone)

def blocks_follow(plan: dict, pieces: list) -> dict:
    """A block of the plan's solid world (a dais, a platform) that a piece stood on in the plan moves with that piece
    when its drawing measured it elsewhere: what it stands on goes with it (12-04: the king's hall's throne, measured
    at the back wall, stood on the floor behind the dais the plan had put under it, left mid-room)."""
    moved = [(p["_plan_xy"], p["at_xy"]) for p in pieces if p.get("_measured") and p.get("_plan_xy") and p.get("at_xy")
             and (L.PK.get(p.get("kind")) or {}).get("placement") != "flat" and p.get("kind") not in ("rug", "carpet")]
    if not moved:
        return plan
    parts = []
    for b in plan.get("parts") or []:
        if b.get("kind") != "block" or not isinstance(b.get("at"), list) or not isinstance(b.get("size_m"), list) \
                or b.get("_drawn_dais") \
                or (len(b["at"]) > 2 and float(b["at"][2] or 0) > BLOCK_UNDER_M):     # (on the floor: a truss is not)
            parts.append(b)
            continue
        hx, hy = float(b["size_m"][0]) / 2 + BLOCK_UNDER_M, float(b["size_m"][1]) / 2 + BLOCK_UNDER_M
        hit = next(((a, n) for a, n in moved if abs(a[0] - float(b["at"][0])) <= hx and abs(a[1] - float(b["at"][1])) <= hy),
                   None)
        if not hit:
            parts.append(b)
            continue
        (a, n) = hit
        at_ = list(b["at"])
        at_[0], at_[1] = round(float(at_[0]) + n[0] - a[0], 3), round(float(at_[1]) + n[1] - a[1], 3)
        parts.append(dict(b, at=at_))
    return dict(plan, parts=parts)


BLOCK_UNDER_M = 0.3      # a piece's plan spot this near a block's footprint stood on it
DAIS_WORDS = {"dais", "platform", "plinth", "podium", "stage"}   # a floor block of one of these is stood on
DAIS_NEAR_M = 1.5        # ... by the measured piece the plan had this near it
DAIS_MARGIN_M = 0.5      # ... as big as that piece's footprint and this much more


def dais_under(plan: dict, pieces: list) -> tuple:
    """(plan, pieces): a dais of the plan goes under the measured piece the plan stood nearest it, that piece on its
    top. (12-05: the king's hall's plan put its dais 0.8 m before the throne's spot, too far to be stood on, and the
    dais lay a step in the floor before the throne as the drawing has it standing on it.)"""
    meas = [p for p in pieces if p.get("_measured") and p.get("_plan_xy") and p.get("at_xy") and p.get("at_z") is None
            and not p.get("hangs_m") and (L.PK.get(p.get("kind")) or {}).get("placement") == "floor"]
    if not meas:
        return plan, pieces
    parts, on = [], {}
    for b in plan.get("parts") or []:
        words = set(re.findall(r"[a-z]+", str(b.get("name") or "").lower()))
        if b.get("kind") != "block" or not (words & DAIS_WORDS) or b.get("_drawn_dais") or not isinstance(b.get("at"), list) \
                or not isinstance(b.get("size_m"), list) or len(b["size_m"]) < 3 \
                or (len(b["at"]) > 2 and float(b["at"][2] or 0) > BLOCK_UNDER_M):
            parts.append(b)
            continue
        d, p = min(((math.hypot(float(b["at"][0]) - q["_plan_xy"][0], float(b["at"][1]) - q["_plan_xy"][1]), q)
                    for q in meas if q["id"] not in on), key=lambda t: t[0], default=(None, None))
        if p is None or d > DAIS_NEAR_M:
            parts.append(b)
            continue
        at_ = list(b["at"])
        at_[0], at_[1] = round(float(p["at_xy"][0]), 3), round(float(p["at_xy"][1]), 3)
        sz = list(b["size_m"])
        seen = p.get("_seen_size_m") or []
        if len(seen) >= 2:          # (as wide and deep as what stands on it, and a margin: a 0.3 m step held no throne)
            foot = max(float(seen[0]), float(seen[1])) + DAIS_MARGIN_M
            sz[0], sz[1] = round(max(float(sz[0]), foot), 3), round(max(float(sz[1]), foot), 3)
        parts.append(dict(b, at=at_, size_m=sz))
        on[p["id"]] = round(float(at_[2] if len(at_) > 2 else 0.0) + float(b["size_m"][2]), 3)
    return dict(plan, parts=parts), [dict(p, at_z=on[p["id"]]) if p.get("id") in on else p for p in pieces]

def with_solids(sp: dict, listed: dict) -> dict:
    """The place's pieces that are built from plain solids (places/piece_parts.py: {piece id: {"glb", "size_m"}})
    carry that shape: made through the asset chain alone, nothing drawn and no shape model run for them
    (places/pieces.py). A listed shape that is not there is no shape: the piece is made from its picture."""
    return dict(sp, pieces=[dict(p, relief={"glb": listed[p["id"]]["glb"], "size_m": listed[p["id"]]["size_m"],
                                            "solid": True})
                            if p.get("id") in listed and Path(str(listed[p["id"]].get("glb"))).exists()
                            and not p.get("relief") else p for p in sp.get("pieces") or []])


def solids_high(solids: list) -> dict | None:
    """A world's solids as the set's "high_land" (land_high's form): where nobody is stood, where no camera stands,
    and how high each stands for a line of sight."""
    import ground_map as GM
    n = GM.cells(HIGH_HALF_M, HIGH_CELL_M)

    def inside(x, y, s, pad):
        c_, s_ = math.cos(math.radians(-s[6])), math.sin(math.radians(-s[6]))
        dx, dy = x - s[0], y - s[1]
        return abs(dx * c_ - dy * s_) <= s[2] + pad and abs(dx * s_ + dy * c_) <= s[3] + pad
    near = [s for s in solids if math.hypot(s[0], s[1]) - math.hypot(s[2], s[3]) < HIGH_HALF_M * 1.5
            and s[5] > 0.0 and s[4] < 2.2]              # (what a person or a camera at eye height can meet)
    out = {"cell_m": HIGH_CELL_M, "half_m": HIGH_HALF_M}
    for name, least in (("runs", HIGH_M[0]), ("tall_runs", HIGH_M[1])):
        m = [[False] * n for _ in range(n)]
        for s in near:
            if s[5] < least:
                continue
            r = math.hypot(s[2], s[3]) + HIGH_CELL_M
            i0, j0 = GM.cell_of(s[0] - r, s[1] + r, HIGH_HALF_M, HIGH_CELL_M)
            i1, j1 = GM.cell_of(s[0] + r, s[1] - r, HIGH_HALF_M, HIGH_CELL_M)
            for i in range(max(0, i0), min(n, i1 + 1)):
                for j in range(max(0, j0), min(n, j1 + 1)):
                    x, y = GM.cell_mid(i, j, HIGH_HALF_M, HIGH_CELL_M)
                    if inside(x, y, s, HIGH_CELL_M / 2):
                        m[i][j] = True
        out[name] = GM.runs_of(m)
    cells_ = {}
    for s in near:
        if s[5] < HIGH_M[0]:
            continue
        r = math.hypot(s[2], s[3]) + SIGHT_CELL_M
        i0, j0 = GM.cell_of(s[0] - r, s[1] + r, HIGH_HALF_M, SIGHT_CELL_M)
        i1, j1 = GM.cell_of(s[0] + r, s[1] - r, HIGH_HALF_M, SIGHT_CELL_M)
        ns = GM.cells(HIGH_HALF_M, SIGHT_CELL_M)
        for i in range(max(0, i0), min(ns, i1 + 1)):
            for j in range(max(0, j0), min(ns, j1 + 1)):
                x, y = GM.cell_mid(i, j, HIGH_HALF_M, SIGHT_CELL_M)
                if inside(x, y, s, SIGHT_CELL_M / 2):       # (a rail thinner than a cell still stands in one)
                    lo, hi = cells_.get((i, j), (max(0.0, s[4]), s[5]))
                    cells_[(i, j)] = (round(min(lo, max(0.0, s[4])), 2), round(max(hi, s[5]), 2))
    if cells_:
        out["tops"] = {"cell_m": SIGHT_CELL_M, "half_m": HIGH_HALF_M,
                       "cells": [[i, j, z[0], z[1]] for (i, j), z in sorted(cells_.items())]}
    return out if out["runs"] or out["tall_runs"] else None


SCENE_KEY_LUX_EV = 6.0           # scenes/scene.py KEY_LUX_EV: a scene's key in the open, lux per unit of 2^EV100
WORLD_NIGHT_SKY = 4.0            # a solid world's sky light at night (its real sky is dark: the place must still read)
WORLD_DAY_SKY = 1.0
WORLD_CAMERA_R_M = 22.0          # how far from a solid world's stage a camera may stand, where the plan says nothing
WORLD_MOON_LUX = 0.4             # the moon that lights a solid world's night sky (not its people: their key does)
NIGHT_AIR = {"type": "fog", "density": 0.012, "falloff": 0.004, "start_m": 18, "max_opacity": 0.85,
             "color": [0.25, 0.42, 1.1]}       # (luminance: at the night's exposure 0.06 was black)
INSIDE_HAZE = {"type": "fog", "density": 0.03, "falloff": 0.02, "volumetric": True, "extinction": 1.2, "distance_m": 30}
INSIDE_SKY = 0.08                # the sky's share of the light in a place indoors (a room's own)
INSIDE_FILL_Z_M = 2.5   # the fill's height at which its lumens are as set (brighter by the square above it)
INSIDE_FILL_M = 2.6              # its soft fill hangs in a grid about this far apart ...
INSIDE_FILL_K = 3600             # ... a little cooler than a lamp (at a lamp's own 2700 the whole room stood orange)
INSIDE_FILL_LM = 1800            # ... each this strong at night (twice it by day)
INSIDE_CAMERA_OFF_M = 3.0        # ... of a place indoors: this far beyond its floor, out through its open side
WORLD_MAT = "world_"             # the world's materials in the set, apart from the period kit's of the same name


def drawn_materials(mats: dict, png, plan: dict) -> dict:
    """A world in the open: each of its materials drawn from the place's drawing as a surface (story_keys
    sheet_materials: world_sheet_swatches/mat_<material>_tile.png) worn in place of its kit's flat colour, as a
    drawn room's walls wear theirs (bare_walls). (12-13: a sheepfold's drystone walls and two stone huts stood smooth
    pink boxes.)"""
    if not png or plan.get("inside"):
        return mats
    sw = Path(png).with_name("world_sheet_swatches")
    out = dict(mats)
    for k, m in mats.items():
        t = sw / f"mat_{k}_tile.png"
        if t.exists():
            out[k] = dict(m, preset="picture", texture=str(t), tile_m=SURFACE_TILE_M, mix=TILE_MIX)
            out[k].pop("color", None)
            out[k].pop("color2", None)
    return out


DRAWN_SKY_BAND = 0.25           # a drawing's sky: its top quarter, the brighter half of it (masts, rigging and
#                                  lanterns against it are darker)
CLEAR_SKY_BLUE = 0.06            # ... a clear sky is this much bluer than red (sRGB 0..1); anything else is a cloudy,
#                                  hazy or coloured sky, built as air of its colour
DRAWN_SKY_LEAST = 0.45           # ... and a band darker than this is not sky (a roof, trees, rigging fill the top of
#                                  the drawing): the engine's sky stays
DRAWN_AIR = {"type": "fog", "density": 0.05, "falloff": 0.002, "start_m": 150, "max_opacity": 1.0}
DRAWN_AIR_SUN_DEG = 8.0          # ... under it the sun is soft (its disc this wide): shadows without hard edges


def _lin(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def drawn_sky(png) -> dict | None:
    """The sky a place's drawing shows, when it is not a clear blue one: {"hex", "rgb" (sRGB 0..1)} of its top band's
    brighter half, or None (a clear sky, or no drawing). (A ship's deck drawn under a golden overcast was built
    under the engine's clear blue sky, and every key of it was painted blue, 12-14.)"""
    if not png or not Path(png).exists():
        return None
    from PIL import Image
    im = Image.open(png).convert("RGB")
    w, h = im.size
    band = im.crop((0, 0, w, max(1, int(h * DRAWN_SKY_BAND)))).resize((64, 16))
    px = sorted(zip(*[iter(band.tobytes())] * 3), key=lambda c: sum(c))
    top = px[len(px) // 2:]
    rgb = [sorted(c[i] for c in top)[len(top) // 2] / 255 for i in range(3)]
    if rgb[2] - rgb[0] > CLEAR_SKY_BLUE and rgb[2] >= rgb[1] - 0.02:
        return None
    if 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < DRAWN_SKY_LEAST:
        return None
    return {"hex": "#%02x%02x%02x" % tuple(round(v * 255) for v in rgb), "rgb": [round(v, 3) for v in rgb]}


def drawn_air(sky: dict, ev: float) -> dict:
    """The air a drawn sky is built as: height fog of its colour, at the luminance that shows that colour at the
    set's exposure (1.2 x 2^EV100 per unit of linear value), from beyond the stage out (its far land fades into it,
    and above the horizon it is all the sky)."""
    k = 1.2 * 2.0 ** float(ev)
    return dict(DRAWN_AIR, color=[round(_lin(v) * k, 3) for v in sky["rgb"]])


def solid_world_stage(out: dict, spec: dict) -> dict:
    """A place of a solid world on its stage: the world's solids in place of the floor and of any picture, a real
    sky and ground out to the horizon, the world's own lamps beside the pieces' own; the set is good from every
    side ("all_round") and its cameras stay on the stage ("open_top"). -> what was done, for the report."""
    import world_parts as WP
    plan = spec["_solid_world"]
    w = WP.build(plan)
    w["materials"] = drawn_materials(w["materials"], spec.get("_sheet_png"), plan)
    tod = spec.get("_time") or ("night" if plan.get("night") else "day")
    dark = tod in DARK_TIMES
    st = [dict(e, material=WORLD_MAT + e["material"]) for e in w["structure"]]
    # (the world's own deck or ground is the floor: the room's slab would lie in it)
    out["structure"] = [e for e in out.get("structure") or [] if e.get("kind") != "floor"] + st
    out["materials"] = dict(out.get("materials") or {}, **{WORLD_MAT + k: v for k, v in w["materials"].items()})
    own = [l for l in out.get("lights") or [] if l.get("type") not in ("sky", "sun")]
    ev = float(out.get("exposure_ev100") or 5.0)
    # ... and never under the key every scene's still is lit with (scenes/scene.py key_light): the set's own stills
    # are then what its scenes will show. A field at night with no lamp of its own was built at a quarter of that,
    # its stills came out black and the place was stopped as unlit (11-29)
    least = max(OPEN_KEY_LEAST.get(tod, 1.0) * full_lux(ev), SCENE_KEY_LUX_EV * 2.0 ** ev)
    # At night the key that lights the people is not the sky's sun: each still turns the key to the camera's side
    # at the exposure's own strength (scenes/scene.py key_light), and as the sky's sun it made every night a
    # bright blue day (11-28). The sky takes a faint moon of its own instead.
    night = {"lights_sky": False, "moon": {"toward": list(OPEN_SUN_TOWARD), "lux": WORLD_MOON_LUX,
                                           "kelvin": NIGHT_KELVIN}} if dark else {}
    out["lights"] = [{"type": "sun", "toward_sun": list(OPEN_SUN_TOWARD), "lux": round(least, 1),
                      "kelvin": NIGHT_KELVIN if dark else 5800, "volumetric": 0.0, **night},
                     {"type": "sky", "intensity": WORLD_NIGHT_SKY if dark else WORLD_DAY_SKY, "atmosphere": True}
                     ] + own + w["lights"]
    sky = None if dark or plan.get("inside") else drawn_sky(spec.get("_sheet_png"))
    if sky:
        # a day under the drawing's own sky (cloud, haze, a golden overcast): no clear blue atmosphere, the air
        # of the sky's colour, and a soft sun
        out["lights"][0]["angle_deg"] = DRAWN_AIR_SUN_DEG
        out["lights"][1]["atmosphere"] = False
        air = drawn_air(sky, ev)
        import sky_picture as SKP
        tile = SKP.of_sheet(spec.get("_sheet_png"))
        if tile:
            # ... and the sky itself as the drawing shows it, on far walls round the world (sky_picture.py): under
            # air of one flat colour the keys' painter took the even field over a ship's rail for a room's wall
            far = SKP.far_of(out["structure"])
            foot = min([0.0] + [float(g.get("z_m") or 0.0) for g in plan.get("ground") or [] if isinstance(g, dict)])
            wst, wmats = SKP.walls(tile, ev, far, foot)
            out["structure"] = out["structure"] + wst
            out["materials"].update(wmats)
            air = dict(drawn_air({"rgb": SKP.top_colour(tile)}, ev), start_m=round(far * SKP.AIR_START_K))
        out["lights"].insert(2, air)
        print(f"  sky: as drawn, {sky['hex']} (not the engine's clear blue)"
              + (f", its picture on walls {far:.0f} m out" if tile else ""), flush=True)
    if dark and not plan.get("inside"):
        # a night in the open: the air over the far land glows a deep blue, the hills fade into it and the sky
        # above the horizon is that blue, not black (the engine's night sky is empty black, and its ground under
        # the key read as day-for-night: a bright field under a black sky, 12-01)
        out["lights"].insert(2, dict(NIGHT_AIR))
    if plan.get("inside"):
        # a place indoors is lit as a room is, by its own lamps: no sun, almost no sky, and a soft warm fill hung
        # under the roof so that faces read. (Given the open stage's key and sky it stood lit like a studio, flat
        # and bright, every plain surface bare; a room in near darkness with pools of lamp light is what the
        # keys' painter finishes well, 11-30.)
        st = plan["stage_m"]
        # (under a tall roof, as many fewer and as much brighter, reaching the floor: hung 11.5 m up in the hangar,
        # 3 m apart, reaching 8.8 m, not one lit its floor, and every picture of it was black, 12-05)
        z_ = max(1.8, float(st[2]) - 0.5)
        gap = max(INSIDE_FILL_M, z_)
        k_ = max(1.0, (z_ / INSIDE_FILL_Z_M) ** 2)
        nx, ny = max(1, round(st[0] / gap)), max(1, round(st[1] / gap))
        # (walls wearing the drawing's own picture carry its light's colour already: lit white, they show it as
        # drawn; lit in the drawing's colour again, the study's green paper stood ochre, 12-04)
        worn = any(str(k).endswith("room_wall") and (m or {}).get("preset") == "picture"
                   for k, m in (out.get("materials") or {}).items())
        fill_k = WORN_FILL_K if worn else sheet_kelvin(spec.get("_sheet_png"))
        fill = [{"type": "point", "position": [round(-st[0] / 2 + st[0] * (i + 0.5) / nx, 3),
                                                round(-st[1] / 2 + st[1] * (j + 0.5) / ny, 3),
                                                round(z_, 3)],
                 "lumens": round((INSIDE_FILL_LM if dark else INSIDE_FILL_LM * 2) * k_),
                 "kelvin": fill_k or (INSIDE_FILL_K if dark else 4500),
                 "radius_m": round(max(8.8, 1.5 * z_), 1), "source_radius_m": 0.3, "shadows": True, "fill": True}
                for i in range(nx) for j in range(ny)]
        # ... and a little haze in the air: lamp light is seen in it, and the far wall stands back from the near things
        out["lights"] = [{"type": "sky", "intensity": INSIDE_SKY}, dict(INSIDE_HAZE)] + own + w["lights"] + fill
        out["post"] = dict(out.get("post") or {}, bloom=0.25, vignette=0.45)
    # seen from its -y side toward +y, as a picture stage is (the world is solid from every side, but a place has
    # a side worth looking at: free of it, most stills of a deck looked out at empty water, 11-28); a plan that
    # says "all_round" frees it
    out["open_top"] = True
    out["all_round"] = bool(plan.get("all_round"))
    if out["all_round"]:
        out.pop("picture_dir", None)
    else:
        out["picture_dir"] = list(PICTURE_DIR)
    hl = solids_high(w["solids"])
    if hl:
        out["high_land"] = hl
    when = {"night": " at night under a dark sky", "dusk": " at dusk, the light low"}.get(tod, "")
    held = str(out.get("words") or "").partition(": ")[2].strip().rstrip(".")
    said = str(spec.get("_director_room") or spec.get("room") or "").strip().rstrip(".")
    said = re.sub(r"^(outside|inside)\s*:\s*", "", said, flags=re.I)
    inside = bool(plan.get("inside"))
    if inside:                 # (a place indoors: its shell is the world's own "room", seen through its open side)
        when = {"night": " at night, lit by its own lamps", "dusk": " at dusk"}.get(tod, "")
    out["words"] = (f"Indoors{when}" if inside else f"In the open air{when}") + (f", {said}" if said else "") \
        + (f"; standing there: {held}" if held else "") + "."
    # the place's surfaces are the world's own, not the period's room walls (room_words)
    out["surfaces_words"] = WP.surfaces_words(w["structure"], plan["stage_m"], set(plan.get("materials") or {}))
    if "finish" in plan:
        # a world written from its own drawn sheet is plain solids the sheet shows finished: told to keep each as
        # the engine has it, the keys painted a stable as a room of clean pale blocks and bare boxes (11-30)
        out["surfaces_words"] = ("What is built here is plain in the engine's frame and is finished as the place's "
                                 "own drawing shows it: old, rough, worn and of its time, never clean, flat or new"
                                 + (f". {str(plan['finish']).strip()}" if str(plan.get("finish") or "").strip() else "."))
    out["world"] = {"solid": True, "sun": {"dir": list(OPEN_SUN_TOWARD)}, "parts": len(plan.get("parts") or []),
                    # (a camera may stand off the floor of a solid world: on what lies beside it, out over the
                    # water; kept to the floor, a narrow deck's wide stills were all the widest lens from 2 m)
                    "camera_r_m": float(plan.get("camera_r_m") or (
                        max(plan["stage_m"][:2]) / 2 + INSIDE_CAMERA_OFF_M if inside else WORLD_CAMERA_R_M)),
                    **({"inside": True} if inside else {}),
                    "sun_from": "the world's own sky"}
    if not any(c.get("name") == "wide_eye" for c in out.get("cameras") or []):
        out["validation"] = {"figures": [{"position": [0.0, 0.0], "facing": [0, -1]}]}
    return {"world": "solid", "why": "built", "parts": len(plan.get("parts") or []), "solids": len(w["solids"])}


def open_floor_stage(out: dict, spec: dict, library) -> dict:
    """A made floor in the open (open_floor) on its stage: the room's own structure kept (the floor, the low walls
    round its edge), the place's world set round it as round a place on open land (world_stage: the sky and the far
    land, their sky light and the key from where the sky is brightest, the time of day, the redraw's words), its
    ground OPEN_FLOOR_OVER_M under the floor; the lamps and fires of the floor's own pieces burn on. The set's
    "open_top" says what it is: its cameras stay on the floor (scenes/speakers.py open_ground) and its floor is
    still called a floor (redraw/redraw.py). A picture stage (open_floor) has no walls of its own: the picture's
    land stands round the floor where it was measured (world_stage places it, with where it rises: "high_land"),
    and the set says "picture_stage". -> what was done, for the report."""
    structure = out.get("structure") or []
    own = [l for l in out.get("lights") or [] if l.get("type") not in ("sky", "sun")]
    done = world_stage(out, spec, library)
    out["structure"] = structure
    out["open_top"] = True
    if spec.get("_picture_stage"):
        out["picture_stage"] = True
    if done.get("world"):
        fx = next(f for f in out["fixtures"] if f.get("world"))
        fx["position"] = [fx["position"][0], fx["position"][1], round(fx["position"][2] - OPEN_FLOOR_OVER_M, 3)]
        out["lights"] = list(out["lights"]) + own
    return done


def land_marks(spec: dict, world: dict, half: float = 0.0) -> tuple:
    """The parts of the land the plan sends people to (the director's land_places, named_places "floor") that the
    vision judge found on the place's ground map (img3d/pano_shell.py "places_m", set frame): each a place on the
    ground, "land_at<n>", with its words and whether it is in the water; kept on the stage (half: its half side).
    -> (marks, {phrase: mark name}). A land place the map did not show stays the open ground. (Before the map every
    one was "floor", and people sent to a water's edge were stood anywhere, 11-18.)"""
    got = (world or {}).get("places_m") or {}
    lp = spec.get("land_places") if isinstance(spec.get("land_places"), dict) else {}
    marks, named = [], {}
    for ph, v in (spec.get("named_places") or {}).items():
        g = got.get(ph)
        if v != "floor" or ph not in lp or not g or not g.get("at"):
            continue
        x, y = float(g["at"][0]), float(g["at"][1])
        r = math.hypot(x, y)
        if half > 0 and r > half:
            x, y = x * half / r, y * half / r
        nm = f"land_at{len(marks) + 1}"
        marks.append({"name": nm, "position": [round(x, 3), round(y, 3)], "toward": None,
                      "look": g.get("words") or str(lp[ph]), "wet": bool(g.get("wet"))})
        named[ph] = nm
    return marks, named


def world_marks(spec: dict, library) -> dict:
    """The landmarks of a place in the open that its made world shows (img3d/pano_shell.py mark_of), by piece id:
    where people sent to each stand, in the set's frame (the world is set with its spot at the origin, world_stage),
    which way the thing lies from there, and its look. {} for a place with no world or none found in it."""
    import config as C
    t = next((p for p in spec.get("pieces") or [] if p.get("kind") == "terrain"), None)
    if not t or not t.get("marks"):
        return {}
    rp = Path(library or C.LIBRARY) / "prop" / P.generation_request(t)["asset_id"] / "asset.json"
    if not rp.exists():
        return {}
    w = json.loads(rp.read_text()).get("world") or {}
    st = w.get("spot_m") or w.get("stand_m") or [0.0, 0.0, 0.0]
    looks = {p["id"]: p.get("look") or "" for p in spec.get("pieces") or []}
    return {pid: {"at": [mk["stand"][0] - st[0], mk["stand"][1] - st[1]], "toward": mk["toward"], "look": looks.get(pid, "")}
            for pid, mk in (w.get("marks_m") or {}).items() if pid in t["marks"] and pid in looks}


WORLD_HAS_NEAR_M = 4.0     # a part of the solid world this near its stage's edge is the one the plan's piece names
WORLD_HAS_INSET_M = 1.0    # ... and people sent to it stand this far inside the stage's edge


def look_head(look) -> set:
    """What a piece is, by its look: the words up to the first comma or preposition ("a tall wooden mast rising from
    the deck" -> {a, tall, wooden, mast, rising}: not the deck it rises from)."""
    head = re.split(r"[,:;]| (?:with|of|from|on|in|at|by|near|beside|against|under|over|above|below|to) ",
                    str(look or "").lower(), maxsplit=1)[0]
    return set(re.findall(r"[a-z]+", head))


SAID_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-\s*\d+(?:\.\d+)?\s*)?m\b")
NAME_STOPS = {"with", "of", "on", "in", "and", "for", "at", "by"}


def said_sizes(spec: dict) -> dict:
    """A landmark the spec gave no size is as big as the place's drawing was read to show it (its "shows": "Coiled
    heaving rope; 1; near, left deck; ~1 m; ..."), found by the drawn thing's own noun in the landmark's words:
    at its kind's own size, a coil of rope on a ship's deck was made a 4 m block round the people (12-13)."""
    shows = spec.get("_sheet_shows") or []
    if not shows:
        return spec
    heads = []
    for ln in shows:
        f_ = [x.strip() for x in str(ln).split(";")]
        if len(f_) < 4:
            continue
        name = re.split(r"\b(?:" + "|".join(NAME_STOPS) + r")\b", f_[0].lower(), maxsplit=1)[0]
        w = re.findall(r"[a-z]+", name)
        m = SAID_SIZE_RE.search(f_[3])
        if w and m:
            heads.append((w[-1].rstrip("s"), float(m.group(1))))
    out = []
    for p in spec.get("pieces") or []:
        if p.get("kind") == "landmark" and not isinstance(p.get("longest_m"), (int, float)):
            words = [x.rstrip("s") for x in re.findall(r"[a-z]+", re.split(r"[,;:]", str(p.get("look") or "").lower(), maxsplit=1)[0])]
            hit = min(((words.index(h), m) for h, m in heads if h in words), default=None)
            if hit and hit[1] > 0:
                p = dict(p, longest_m=round(hit[1], 2), _size_said=True)
        out.append(p)
    return dict(spec, pieces=out)


def larger_than_the_place(spec: dict, rec: dict) -> tuple:
    """(the spec, the ids left out): a piece whose made thing cannot stand in the place however it is turned (wider
    and longer than the room or the stage) is the place itself or the whole of which the place is a part, never a
    thing in it; each place phrase that named it names the floor. (12-13: a starfighter's cockpit, 5 by 8.6 m, stood
    a model of the whole craft, 8 by 12 m, and every camera in it looked into its hull.) A place in the open is
    sized round its largest piece instead (build), and keeps it."""
    rm = spec.get("_room_m")
    if spec.get("kind") == "outdoors" and not spec.get("_open_top") or not (isinstance(rm, list) and len(rm) >= 2):
        return spec, []
    room = sorted(float(v) for v in rm[:2])
    big = []
    for p in spec.get("pieces") or []:
        r = rec.get(p.get("id")) or {}
        sz = r.get("size_m") or []
        if p.get("kind") in ("terrain", "bystander") or len(sz) < 2:
            continue
        a, b = sorted(float(v) for v in sz[:2])
        if a > room[0] and b > room[1]:
            big.append(p["id"])
    if not big:
        return spec, []
    named = {ph: ("floor" if v in big else v) for ph, v in (spec.get("named_places") or {}).items()}
    return dict(spec, pieces=[p for p in spec["pieces"] if p["id"] not in big], named_places=named,
                relations=[r for r in spec.get("relations") or [] if not {r.get("a"), r.get("b"), r.get("c")} & set(big)],
                _too_big=big), big


WORLD_HAS_BIG_M = 3.0      # a piece this long or longer that the world builds as well is the world's, spot or not
WORLD_HAS_SIZE_SHARE = 0.5  # ... built at least this share of the piece's length


def _num_at_least(v, least: float) -> bool:
    try:
        return float(v) >= least
    except (TypeError, ValueError):
        return False


def solid_marks(spec: dict) -> dict:
    """The pieces of a place in the open that its solid world already builds (sets/world_parts.py), by piece id, in
    world_marks' form: where people sent to each stand (on the stage, at the thing or at the stage's edge nearest
    it), which way the thing lies from there, and its look. A piece is the world's when its own noun (look_head) is
    the noun of a part built at most WORLD_HAS_NEAR_M from the stage, the nearest such part. Asked for as a piece, a
    ship deck's "tall wooden mast" was drawn as a whole boat, 12 m across, on the deck of a ship with three masts of
    its own; it found no room on the 14 x 7.4 m deck and the set failed twice (12-10, 12-11)."""
    plan = spec.get("_solid_world") or {}
    if not plan.get("parts") or plan.get("inside"):
        return {}
    import world_parts as WP
    try:
        built = WP.build(plan)["structure"]
    except (ValueError, KeyError):
        return {}
    W, D = (float(v) / 2 for v in (plan.get("stage_m") or [0, 0])[:2])
    feet = []                                   # (noun, foot x, y) of each standing part near the stage
    for s in built:
        toks = [t for t in re.findall(r"[a-z]+", str(s.get("name") or "").lower())]
        if not toks or s.get("kind") not in ("box", "pole", "beam"):
            continue
        noun = L.noun_stem(toks[-1])
        if len(noun) < 3 or noun in GROUND_WORDS:
            continue
        if s["kind"] == "box" and isinstance(s.get("base"), list):
            x, y = s["base"][:2]
        elif isinstance(s.get("from"), list) and isinstance(s.get("to"), list):
            lo = s["from"] if s["from"][2] <= s["to"][2] else s["to"]
            x, y = (lo[:2] if s["kind"] == "pole" else
                    [(s["from"][0] + s["to"][0]) / 2, (s["from"][1] + s["to"][1]) / 2])
        else:
            continue
        if s["kind"] == "box" and isinstance(s.get("size_m"), list):
            long_ = max(float(v) for v in s["size_m"][:3])
        elif isinstance(s.get("from"), list) and isinstance(s.get("to"), list):
            long_ = math.dist(s["from"][:3], s["to"][:3])
        else:
            long_ = 0.0
        if max(abs(x) - W, abs(y) - D) <= WORLD_HAS_NEAR_M:
            feet.append((noun, float(x), float(y), long_))
    if not feet:
        return {}
    spots = plan.get("spots") or {}
    out = {}
    for p in spec.get("pieces") or []:
        # (one with its own picture cut from the drawing too: the world builds it all the same. A ship's deck stood a
        # second mast, made from its drawn picture as a lump 10 by 6 m, round the people's spot, 12-13)
        # (a spot of its own: the plan's writer stands that thing there as a model of its own, unless it is a big
        # thing the world builds too: a ship's deck given a spot for its "tall wooden mast" stood a model of a whole
        # ship, made from those words, beside the ship's own masts, 12-14)
        if p.get("kind") in ("terrain", "bystander") or p.get("_real") or \
                p.get("id") in spots and not _num_at_least(p.get("longest_m"), WORLD_HAS_BIG_M):
            continue
        words = {L.noun_stem(w) for w in look_head(p.get("look"))}
        # (of a size with it: at least WORLD_HAS_SIZE_SHARE of the piece's length; a ship's 0.8 m window bar
        # claimed the drawing's 3 m capstan bar, 12-14)
        least = WORLD_HAS_SIZE_SHARE * float(p["longest_m"]) if _num_at_least(p.get("longest_m"), 0.0) else 0.0
        near = [(math.hypot(x, y), x, y) for n, x, y, lg in feet if n in words and lg >= least]
        if not near:
            continue
        _, x, y = min(near)
        sx = max(-(W - WORLD_HAS_INSET_M), min(W - WORLD_HAS_INSET_M, x))
        sy = max(-(D - WORLD_HAS_INSET_M), min(D - WORLD_HAS_INSET_M, y))
        d = math.hypot(x - sx, y - sy)
        out[p["id"]] = {"at": [round(sx, 3), round(sy, 3)],
                        "toward": [round((x - sx) / d, 3), round((y - sy) / d, 3)] if d > 0.05 else None,
                        "look": p.get("look") or "", "_on_stage": True}
    return out


def kit_for(period) -> dict:
    """The period's kit; a period without one takes the kit of the period it is most like (period_kits.json
    "_periods_like"; the knight story's medieval rooms fell to no kit lights at all, 11-16), else victorian."""
    kits = json.loads((HERE / "period_kits.json").read_text())
    p = period if period in kits else (kits.get("_periods_like") or {}).get(period)
    kit = kits.get(p) or kits["victorian"]
    if period in ((kits.get("_plain_periods") or {}).get("periods") or []):
        kit = plain(kit)
    return kit


PLAIN_WORDS = {"window": "a small unglazed window opening in a timber frame", "door": "a door of plain planks",
               "fireplace": "an open hearth"}


def plain(kit: dict) -> dict:
    """Another period's kit for a period of plainer buildings that has none of its own (period_kits.json
    "_plain_periods"): its lights and its build, with nothing of that period's style. Its openings are plain ones (an unglazed window in a timber frame, a door of planks), no window
    dressing and no view of that period's street; its words name them so. (A medieval forge got a white
    mantelpiece, a shed crimson drapes and a glazed sash window, each from the kit made for a Victorian sitting
    room, 11-19.) What the room looks like comes from its own picture."""
    k = json.loads(json.dumps(kit))
    dark = next((m for m in ("door_oak", "panel_wood") if m in k.get("materials", {})), None)
    if dark:
        k["window"] = dict(k.get("window") or {}, panes=[1, 1], frame_material=dark, glass_material=None)
        k["door"] = dict(k.get("door") or {}, panel_m=[0.22, 3.0], material=dark, frame_material=dark, braced=False)
    k["window_dressing"] = []
    k.pop("drapes_look", None)
    k["words"] = dict(k.get("words") or {}, **PLAIN_WORDS, surfaces="")
    k["_plain"] = True
    return k


ROOM_LM_M2 = 450.0               # a room whose own lights give less than this (lumens a square metre of floor; a
ROOM_LIGHT_LM = 600              # fire inside a forge's hood lit nothing) gets soft lights over its floor, each at
ROOM_LIGHT_GAP_M = 3.0           # least this, this far apart. (At 150 the forge's stills averaged 12 to 20 of 255
#                                  and its faces were lost in the redraw, 11-17)
ROOM_LIGHT_UNDER_M = 0.4        # the soft lights hang this far under the ceiling; under a ceiling that carries its
ROOM_LIGHT_SPREAD = 0.6          # picture this share of their spacing under it (0.4 m under it each lit a bright
ROOM_LIGHT_HEAD_M = 2.6          # disc on the picture, 11-20), never lower than this over the floor
FIRE_ROOM_SHARE = 0.25           # a fire's light counts this much toward the room's own: it burns low, in a grate or
#                                  under a hood, and lights the hearth more than the faces round the room


def light_of(picture) -> str:
    """The colour of a picture's light: its brightest hundredth, as #rrggbb at full brightness ("" without one)."""
    try:
        from PIL import Image
        px = sorted(Image.open(picture).convert("RGB").resize((96, 54)).getdata(), key=sum)[-52:]
    except (OSError, ValueError, TypeError):
        return ""
    m = [sum(c[i] for c in px) / len(px) for i in range(3)]
    k = 255.0 / max(max(m), 1.0)
    return "#%02x%02x%02x" % tuple(int(min(255, c * k)) for c in m)


def is_fire(light: dict) -> bool:
    """A fire's light (the kit's fire: a low warm point), not a lamp or the room's own fittings."""
    return light.get("type") == "point" and float(light.get("kelvin") or 6500) <= 2000 and \
        float((light.get("position") or [0, 0, 9])[2]) < 1.5


# (3400, not a flame's own 2300: these lights carry the whole room's light, and at 2300 the forge stood orange from
# wall to wall, its colour 15 off its drawing's where it had been 5, 12-06)
FLAME_K = 2700                   # a flame lamp's light, at most (the room's soft light is the drawing's own colour)
FIRE_K = 1900                    # a burning fire's
FIRE_NAMES = re.compile(r"\b(fires?|fireplaces?|hearths?|forges?|furnaces?|braziers?|embers|coals|campfires?|stoves?)\b")
DRAWN_SOFT_SHARE = 0.5           # of a flame-lit drawn room's light, this much is soft light from under its ceiling
EMBER = (0.4, 2.2, 1.4)          # a pixel of a fire shines: this light or lighter, its red this many times its blue
                                 # and this many times its green
FLAME_WORDS = re.compile(r"\b(flames?|oil|candles?|candlesticks?|torch(?:es)?|lanterns?|wick|fire|tallow|rushlight)\b")
LIT_LUM = 0.8                    # a pixel of the drawing this light or lighter shines
LIT_LEAST = 0.03                 # a light with less than this share of the drawing's shine gives the room none
WINDOW_IN_M = 0.35               # a window's light stands this far into the room from it
DRAWN_SOURCE_M = 0.3             # a drawn light's own size: its shadows' edges are soft (at 0.15 they were hard)
# How a room's light spreads in the engine (ue/set_build.py: "bounce" each light's share of light given on by what
# it lights, "pp" the view's own settings by their engine names). A room lit by two ceiling lights had every face
# turned from them black: the quarters' bunks, the study's left side (the user, 12-06: the light does not diffuse).
# SET_POST (a JSON object in the environment) is laid over it, to try settings on one build.
ROOM_POST = {"bounce": 2.5,
             "pp": {"lumen_scene_detail": 4.0, "lumen_scene_lighting_update_speed": 4.0,
                    "lumen_final_gather_lighting_update_speed": 4.0, "lumen_diffuse_color_boost": 2.0,
                    "local_exposure_shadow_contrast_scale": 0.6, "local_exposure_highlight_contrast_scale": 0.8}}


def room_post(out: dict) -> dict:
    """A place under a roof takes the room's own spread of light (ROOM_POST), what its kit set kept. -> its post."""
    post = dict(out.get("post") or {})
    if any(str(e.get("kind")) == "ceiling" or re.search(r"_(roof|ceiling)$", str(e.get("name") or ""))
           for e in out.get("structure") or []):
        post = {**ROOM_POST, **post, "pp": {**ROOM_POST["pp"], **(post.get("pp") or {})}}
    try:
        over = json.loads(os.environ.get("SET_POST") or "{}")
    except ValueError:
        over = {}
    if over:
        post = {**post, **over, "pp": {**(post.get("pp") or {}), **(over.get("pp") or {})}}
    out["post"] = post
    return post


def _hot(im, b):
    """The pixels of a box of the drawing that shine as coals do (EMBER), as a mask over the box."""
    H_, W_ = im.shape[:2]
    c = im[int(b[1] * H_):max(int(b[3] * H_), int(b[1] * H_) + 1), int(b[0] * W_):max(int(b[2] * W_), int(b[0] * W_) + 1)]
    lum = c @ [0.2126, 0.7152, 0.0722]
    return (lum >= EMBER[0]) & (c[..., 0] >= EMBER[1] * (c[..., 2] + 1e-3)) & (c[..., 0] >= EMBER[2] * (c[..., 1] + 1e-3))


def bright_areas(png, boxes: list, ember: bool = False) -> list:
    """How much of the drawing shines within each box: the share of the whole picture that is its pixels of
    LIT_LUM or lighter (0.0 for no box, or no picture)."""
    try:
        import numpy as np
        from PIL import Image
        im = np.asarray(Image.open(png).convert("RGB"), dtype=float) / 255.0
    except Exception:
        return [0.0] * len(boxes)
    lum = im @ [0.2126, 0.7152, 0.0722]
    H_, W_ = lum.shape
    out = []
    for b in boxes:
        if not b:
            out.append(0.0)
            continue
        c = lum[int(b[1] * H_):max(int(b[3] * H_), int(b[1] * H_) + 1), int(b[0] * W_):max(int(b[2] * W_), int(b[0] * W_) + 1)]
        if ember:
            out.append(float(_hot(im, b).sum()) / lum.size)
        else:
            out.append(float((c >= LIT_LUM).sum()) / lum.size)
    return out


def ember_rect(png, box) -> list | None:
    """Where a fire's coals shine within its box on the drawing: [u0, v0, u1, v1], each 0..1 of the box (left to
    right, top to bottom), round the middle nine tenths of its shining pixels. None where none shine."""
    try:
        import numpy as np
        from PIL import Image
        hot = _hot(np.asarray(Image.open(png).convert("RGB"), dtype=float) / 255.0, box)
    except Exception:
        return None
    ys, xs = hot.nonzero()
    if len(xs) < 4:
        return None
    (x0, x1), (y0, y1) = np.percentile(xs, [5, 95]), np.percentile(ys, [5, 95])
    h, w = hot.shape
    return [round(float(x0) / w, 3), round(float(y0) / h, 3), round(float(x1 + 1) / w, 3), round(float(y1 + 1) / h, 3)]


EMBER_GLOW = {"preset": "emissive", "color": "#d92e06", "nits": 90.0}       # a bed of coals, as the set's exposure
TONGUE_GLOW = {"preset": "emissive", "color": "#ff9a2e", "nits": 700.0}    # shows them; the flames over it
TONGUES = 5                      # the flames over a bed of coals
EMBER_BED_M = (0.25, 0.9)        # a bed of coals is this wide, at least and at most


def burning(out: dict, q: dict, rect: list | None) -> list:
    """A fire the drawing shows burning, built where it burns: a low bed of glowing coals and small flames over it,
    where the coals shine within the thing's box on its drawing (across it, and up it), a little before its
    middle. The forge's hearth, made from a crop with coals and flames in it, kept a few specks of them on its
    model: the hearth was lit and nothing in it burned (the user, 12-06). -> where its light stands."""
    w, d, h = (float(v) for v in q["size_m"])
    fx, fy = (float(v) for v in (q.get("facing") or [0.0, -1.0])[:2])
    z0 = float(q.get("z_m") or 0.0)
    u0, v0, u1, v1 = rect or [0.3, 0.5, 0.7, 0.65]
    across = w * abs(fy) + d * abs(fx)                 # (its width as the drawing's eye sees it, from the -y side)
    bw = max(EMBER_BED_M[0], min(EMBER_BED_M[1], (u1 - u0) * across, 0.8 * across))
    x = float(q["position"][0]) + ((u0 + u1) / 2 - 0.5) * across + 0.1 * d * fx
    y = float(q["position"][1]) + 0.1 * d * fy
    # (at the foot of where they shine: at their middle the bed hung over the hearth's own coals, a pale disc, 12-06)
    z = z0 + max(0.1, min(0.6 * h, (1.0 - (v0 + 3 * v1) / 4) * h))
    name = f"{q.get('name') or 'fire'}_burning"
    out.setdefault("materials", {}).setdefault("glow_ember", dict(EMBER_GLOW))
    out["materials"].setdefault("glow_tongue", dict(TONGUE_GLOW))
    st = out.setdefault("structure", [])
    st.append({"kind": "ball", "name": name, "center": [round(x, 3), round(y, 3), round(z, 3)], "diameter_m": round(bw, 3),
               "size_m": [round(bw, 3), round(min(bw, 0.5 * (d * abs(fy) + w * abs(fx))), 3), 0.1],
               "material": "glow_ember"})
    for i in range(TONGUES):                           # (each its own height and lean, the same every build)
        t = (i * 0.618 + 0.3) % 1.0
        a = 2 * math.pi * i / TONGUES
        off = bw * (0.12 + 0.2 * t) if i else 0.0
        st.append({"kind": "cone", "name": name, "base": [round(x + math.cos(a) * off, 3),
                                                           round(y + math.sin(a) * off * 0.5, 3), round(z + 0.02, 3)],
                   "diameter_m": round(bw * (0.12 + 0.08 * t), 3), "height_m": round(bw * (0.55 if not i else 0.25 + 0.3 * t), 3),
                   "material": "glow_tongue", "up": [round(-math.cos(a) * 0.2, 3), 0.0, 1.0]})
    return [round(x, 3), round(y, 3), round(z + 0.25, 3)]


DRAWN_LM_M2 = 270.0              # the light a drawing's own lights share, a square metre of floor
LIGHT_NOUNS = re.compile(r"\b(lights?|lamps?|lanterns?|sconces?|candles?|chandeliers?|torch(?:es)?|bulbs?|"
                         r"light (?:fixture|panel|strip)s?)\b")


def drawn_lights(out: dict, lay: dict, spec: dict) -> list:
    """The room lit from where its drawing has its lights: each fitted thing the drawing calls a light (a ceiling
    light, a lamp, a lantern) shines from where it stands, the room's light shared among them (room_light then
    adds none). A grid of lights under the ceiling stood for them before, in no place the drawing has a light, and
    the quarters' two warm ceiling lights were two dark plates (12-05). -> the lights added."""
    # (a room of its own structure, or a place indoors of a solid world: there its fill under the roof goes)
    inside = bool((spec.get("_solid_world") or {}).get("inside"))
    if not inside and not any(w.get("kind") == "ceiling" for w in out.get("structure") or []):
        return []
    W, D, H = out["size_m"]
    if inside:
        W, D = (float(v) for v in spec["_solid_world"]["stage_m"][:2])
    by = {p.get("id"): p for p in spec.get("pieces") or []}
    src = []
    for q in lay.get("pieces") or []:
        p = by.get(q.get("id")) or {}
        name = str(p.get("look") or "").split(",")[0].split(";")[0].lower()
        if q.get("fitted") and (p.get("_drawn") or p.get("kind") in LAMP_KINDS) and \
                (LIGHT_NOUNS.search(name) or WINDOW_NAME.search(name)):
            src.append((q, p))
        elif q.get("fitted") and FIRE_NAMES.search(name):
            # (a fire the drawing shows burning lights its room: the forge's hearth, the brightest thing in its
            # drawing, gave its set next to no light, and the forge stood dark, the user 12-06)
            src.append((q, p))
    # the room's light is shared as the drawing shows its lights shine: by how much of the picture each is bright
    # (a window by day, a lit lamp's flame; an unlit lamp next to nothing). Shared evenly among the things named
    # lights, the study's whole light came from the unlit lamp on its desk, the desk top burned white, and its
    # two bright windows gave none, 12-06
    bx = dict(spec.get("_sheet_boxes") or {}, **(spec.get("_drawn_boxes") or {}))
    glow = bright_areas(spec.get("_sheet_png"), [bx.get(q.get("id")) for q, _ in src])
    # (a fire's coals are not white: they shine by their red, measured so)
    fires = {id(q) for q, p in src
             if FIRE_NAMES.search(str(p.get("look") or "").split(",")[0].split(";")[0].lower())}
    embers = bright_areas(spec.get("_sheet_png"), [bx.get(q.get("id")) if id(q) in fires else None for q, _ in src],
                          ember=True)
    # (by its red alone: by its white too, the study's cold fireplace, pale marble, was taken for a fire and lit, 12-06)
    glow = [e if id(x[0]) in fires else g for x, g, e in zip(src, glow, embers)]
    src, glow = [x for x, g in zip(src, glow) if id(x[0]) not in fires or g > 0], \
        [g for x, g in zip(src, glow) if id(x[0]) not in fires or g > 0]      # (a cold hearth lights nothing)
    if sum(glow) > 0:
        src, glow = [x for x, g in zip(src, glow) if g >= LIT_LEAST * sum(glow)], \
            [g for g in glow if g >= LIT_LEAST * sum(glow)]
    else:
        # (nothing in the drawing shines: its lamps share the light, as before; a window gives none)
        src = [(q, p) for q, p in src
               if LIGHT_NOUNS.search(str(p.get("look") or "").split(",")[0].split(";")[0].lower())]
        glow = [1.0] * len(src)
    if not src:
        return []
    total = max(ROOM_LIGHT_LM * len(src), DRAWN_LM_M2 * W * D)
    # its flames carry part of the room's light and a soft light under the ceiling the rest, in the drawing's own
    # middle colour: a drawing's room is seen everywhere, warm only round its flames. All of it carried by two
    # lamps, the forge was black a few steps from them, and made as warm as flames it was orange wall to wall;
    # made as cool as the drawing instead, its lamps shone white (12-06)
    flames = any(id(q) in fires or FLAME_WORDS.search(str(p.get("look") or "").lower()) for q, p in src)
    soft = total * DRAWN_SOFT_SHARE if flames else 0.0
    total -= soft
    share = {id(q): g / sum(glow) for (q, _), g in zip(src, glow)}
    # the light's colour is the drawing's own, as its fill's was (measured from the drawing: sheet_kelvin): by its
    # words alone ("warm white") the quarters' grey steel stood orange, 12-05
    was = next((l.get("kelvin") for l in out.get("lights") or [] if l.get("fill") and l.get("kelvin")), None)
    kel = was or sheet_kelvin(spec.get("_sheet_png"))
    out["lights"] = [l for l in out.get("lights") or [] if not l.get("fill")]
    added = []
    for q, p in src:
        z0, hh = float(q.get("z_m") or 0.0), float((q.get("size_m") or [0, 0, 0.2])[2])
        fx, fy = (float(v) for v in (q.get("facing") or [0.0, 0.0])[:2])
        # (just clear of it: under one up at the ceiling, before one on a wall, over one standing)
        up = z0 >= 1.8 and hh <= 0.25             # (a flat thing high up: on the ceiling)
        pos = [round(float(q["position"][0]) + (0.0 if up else 0.15 * fx), 3),
               round(float(q["position"][1]) + (0.0 if up else 0.15 * fy), 3),
               round(z0 - 0.12 if up else z0 + hh + (0.05 if z0 < 0.05 else -hh / 2), 3)]
        look = str(p.get("look") or "").lower()
        win = bool(WINDOW_NAME.search(look.split(",")[0].split(";")[0]))
        if win:
            # (a window's light comes in from it: a little into the room from its wall, at its middle)
            x0, y0 = float(q["position"][0]), float(q["position"][1])
            ax = 0 if abs(x0) / max(W, 1e-6) >= abs(y0) / max(D, 1e-6) else 1
            pos = [round(x0 - (WINDOW_IN_M * (1 if x0 > 0 else -1) if ax == 0 else 0.0), 3),
                   round(y0 - (WINDOW_IN_M * (1 if y0 > 0 else -1) if ax == 1 else 0.0), 3), round(z0 + hh / 2, 3)]
        fire = id(q) in fires
        if fire:                                   # (over its coals, built where the drawing has them burn)
            pos = burning(out, q, ember_rect(spec.get("_sheet_png"), bx.get(q.get("id"))))
        flame = fire or (not win and bool(FLAME_WORDS.search(look)))
        l = {"type": "point", "position": pos, "lumens": round(total * share[id(q)]),
             # (a flame is a flame's colour whatever the drawing's middle colour is: the forge's oil lamps, in a
             # drawing of grey stone, shone daylight white, 12-06)
             "kelvin": FIRE_K if fire else min(kel or FLAME_K, FLAME_K) if flame else
             kel if kel else 3000 if re.search(r"\b(warm|amber|orange|yellow|candle|flame|oil)\b", look) else
             6000 if re.search(r"\b(cold|cool|blue|white)\b", look) else 4000,
             "radius_m": round(max(6.0, 2.5 * min(H, 4.0)), 1), "source_radius_m": 0.4 if win else DRAWN_SOURCE_M,
             "shadows": True, "of": q.get("name"), **({"flame": True} if flame else {})}
        out.setdefault("lights", []).append(l)
        added.append(l)
    if soft > 0:
        rm = next((p for p in (spec.get("_solid_world") or {}).get("parts") or [] if p.get("kind") == "room"), None)
        Hr = float(rm["size_m"][2]) if rm and len(rm.get("size_m") or []) > 2 else float(H)
        nx, ny = max(1, round(W / ROOM_LIGHT_GAP_M)), max(1, round(D / ROOM_LIGHT_GAP_M))
        for i in range(nx):
            for j in range(ny):
                l = {"type": "point", "lumens": round(soft / (nx * ny)), "kelvin": kel or 4500,
                     "radius_m": round(max(6.0, 2.5 * min(Hr, 4.0)), 1), "source_radius_m": 0.5, "shadows": False,
                     "position": [round((i + 0.5) * W / nx - W / 2, 2), round((j + 0.5) * D / ny - D / 2, 2),
                                  round(max(1.2, Hr - ROOM_LIGHT_UNDER_M), 2)], "soft": True}
                out["lights"].append(l)
                added.append(l)
    return added


def room_light(out: dict, spec: dict) -> bool:
    """Every room is lit inside: a closed room without daylight whose kit and pieces gave it too little light of its
    own (a sky light does not reach in) gets a grid of soft lights under its ceiling, in the colour of its concept
    picture's light. Every still of three such sets was black, 11-16. -> whether added."""
    if not any(w.get("kind") == "ceiling" for w in out.get("structure") or []):
        return False
    ls = out.get("lights") or []
    # (daylight through a window does not excuse a room: with the sun at its one window a hall and a shed were dark
    # with hot patches on their walls and nobody in them could be seen. The user's rule, 11-19: inside a building
    # everyone is visible, whatever the time of day; the light from outside is kept on top of it)
    if any(l.get("type") == "strip_lights" for l in ls):
        return False
    W, D, H = out["size_m"]
    # (under the room's own roof where the stage is taller than the room: lit from the stage's height, a hangar's
    # fill lights hung 11.5 m up over its 2.9 m roof, 12-05)
    roofs = [float(e["base"][2]) for e in out.get("structure") or [] if isinstance(e.get("base"), list)
             and len(e["base"]) > 2 and re.search(r"_(roof|ceiling)$", str(e.get("name") or ""))]
    if roofs and min(roofs) < H:
        H = min(roofs)
    own = sum(float(l.get("lumens") or 0) * (FIRE_ROOM_SHARE if is_fire(l) else 1.0)
              for l in ls if l.get("type") in ("point", "spot", "rect"))
    want = ROOM_LM_M2 * W * D
    if own >= want:
        return False
    nx, ny = max(1, round(W / ROOM_LIGHT_GAP_M)), max(1, round(D / ROOM_LIGHT_GAP_M))
    each = max(ROOM_LIGHT_LM, (want - own) / (nx * ny))
    col = light_of((spec.get("_concept") or {}).get("concept") or "")
    under = ROOM_LIGHT_UNDER_M
    if any(f.get("name") == "ceiling_face_picture" for f in out.get("fixtures") or []):
        under = max(under, min(ROOM_LIGHT_SPREAD * max(W / nx, D / ny), H - ROOM_LIGHT_HEAD_M))
    for i in range(nx):
        for j in range(ny):
            l = {"type": "point", "lumens": round(each), "radius_m": round(max(6.0, 2.5 * H), 1),
                 "source_radius_m": 0.3, "shadows": True,
                 "position": [round((i + 0.5) * W / nx - W / 2, 2), round((j + 0.5) * D / ny - D / 2, 2), round(H - under, 2)]}
            l.update({"kelvin": kelvin_of(col)} if col else {"kelvin": 3200})
            out["lights"].append(l)
    return True


LAMP_KINDS = ("lamp", "floor_lamp", "lantern", "candlestick", "candle", "chandelier", "sconce")   # (a lit one burns as a lamp)
HANG_CLEAR_M = 0.9               # a hung thing with no opening named for it keeps this far along its wall from any
HANG_OVER_M = 0.1                # over an opening: this far above its head


def hang(lay: dict, hung: list, rec: dict, top: float | None = None) -> None:
    """The hung pieces put on their walls, into the layout's pieces: over the opening they are against (above its
    head), else on the first stretch of wall clear of the openings and of the pieces standing against it; the back
    on the wall, the front into the room, the lowest point "hangs_m" above the floor. top: the walls' own height
    where they are lower than the room (a made floor's edge, open_floor): a thing that hangs higher than they stand
    keeps its own height (a lantern forced down onto a waist-high edge lit nobody's face, 11-27) and hangs there
    on a post rising from the edge ("post_m": the post's height, to the thing's top; built by hung_posts): nothing
    hangs in the air."""
    W, D, H = lay["size_m"]
    ops = {o["id"]: o for o in lay.get("openings") or []}
    for p in hung:
        r = rec.get(p["id"])
        if not r:
            continue
        sx, sy, sz = r["size_m"]
        z = float(p["hangs_m"])
        o = ops.get(str(p.get("against") or "").replace("opening:", ""))
        if o:
            n, pt = o["normal"], o["point"]
            z = max(z, float(o.get("head_m") or 0.0) + HANG_OVER_M)
        elif isinstance(p.get("at_xy"), list) and len(p["at_xy"]) >= 2:
            # (where its place's plan or drawing has it: on the wall nearest that, at that point along it)
            ax_, ay_ = float(p["at_xy"][0]), float(p["at_xy"][1])
            side = min(NORMAL, key=lambda sd: (D / 2 - ay_) if sd == "north" else (ay_ + D / 2) if sd == "south"
                       else (W / 2 - ax_) if sd == "east" else (ax_ + W / 2))
            n = NORMAL[side]
            pt = [ax_, -n[1] * D / 2] if side in ("north", "south") else [-n[0] * W / 2, ay_]
        else:
            n = pt = None
            for side, nn in NORMAL.items():
                L_ = W if side in ("north", "south") else D
                for t in (0.0, L_ / 4, -L_ / 4):
                    c = [t, -nn[1] * D / 2] if side in ("north", "south") else [-nn[0] * W / 2, t]
                    busy = [q["point"] for q in ops.values() if q.get("wall") == side] + \
                           [q["position"] for q in lay["pieces"] if q.get("wall") == side or q.get("hang")]
                    if all(math.dist(c, b[:2]) >= HANG_CLEAR_M + sx / 2 for b in busy):
                        n, pt = nn, c
                        break
                if n:
                    break
            if not n:
                continue
        z = min(z, max(0.0, H - sz))
        post = {"post_m": round(z + sz, 3), "post_at": [round(pt[0] - n[0] * (OPEN_POST_M / 2 + 0.01), 3),
                                                       round(pt[1] - n[1] * (OPEN_POST_M / 2 + 0.01), 3)]} \
            if top and z + sz > top + 1e-6 else {}
        c = [round(pt[0] + n[0] * (sy / 2 + 0.01), 3), round(pt[1] + n[1] * (sy / 2 + 0.01), 3)]
        hx, hy = (sx / 2, sy / 2) if abs(n[1]) > abs(n[0]) else (sy / 2, sx / 2)
        lay["pieces"].append({"id": p["id"], "name": f"{p['kind']}_{p['id']}", "kind": p["kind"], "asset": r["asset"],
                              "position": c, "facing": [n[0], n[1]], "size_m": [sx, sy, sz], "flat": False,
                              "seat": False, "rect": [round(c[0] - hx, 3), round(c[1] - hy, 3), round(c[0] + hx, 3),
                                                      round(c[1] + hy, 3)],
                              "look": p.get("look"), "generate": False, "hang": True, "z_m": round(z, 3), **post})


def hung_posts(out: dict, lay: dict) -> list:
    """The posts of a made floor's hung things (hang "post_m") built: each a plain square post in the edge wall's
    own material (structure "box", built by sets/layout.py), standing in the wall's thickness behind the thing,
    from the floor to the thing's top. -> their names."""
    # (a picture stage has no wall of its own, open_floor: its posts are of the floor's material)
    mat = next((w.get("material") for k in ("wall", "floor") for w in out.get("structure") or [] if w.get("kind") == k), None)
    done = []
    for q in lay.get("pieces") or []:
        if q.get("post_m") and mat:
            out["structure"].append({"kind": "box", "name": f"post_{q['id']}", "base": [*q["post_at"], 0.0],
                                     "size_m": [OPEN_POST_M, OPEN_POST_M, q["post_m"]], "material": mat})
            done.append(f"post_{q['id']}")
    return done


def base_boxes(out: dict, lay: dict) -> list:
    """The layout's bases (place_layout.lay_bases) built: each a plain box in the room's floor material on the
    floor (structure "box", built by sets/layout.py), and the piece it carries told where its base's front edge
    is (its set item's "base": scenes/from_plan.py stands people sent to it on the floor before that edge). A room
    with no structure of its own (a place in the open) builds none: said in the result."""
    done = []
    floor = next((w for w in out.get("structure") or [] if w.get("kind") == "floor"), None)
    items = {f.get("name"): f for f in out.get("fixtures") or []}
    for b in lay.get("bases") or []:
        if not b.get("of"):
            done.append({"id": b["id"], "built": False, "why": b.get("why")})
            continue
        if floor is None:
            done.append({"id": b["id"], "built": False, "of": b["of"], "why": "no structure to build a box in"})
        else:
            out["structure"].append({"kind": "box", "name": f"base_{b['id']}", "base": [b["center"][0], b["center"][1], 0.0],
                                     "size_m": list(b["size_m"]), "yaw_deg": b["yaw_deg"], "material": floor["material"]})
            done.append({"id": b["id"], "built": True, "of": b["of"], "box": f"base_{b['id']}", "size_m": b["size_m"],
                         "center": b["center"], "said_kind": b.get("kind_said")})
        for n in b["of"]:
            if n in items:
                items[n]["base"] = {"name": f"base_{b['id']}", "edge": b["edge"], "front": b["front"],
                                    "rect": b["rect"], "height_m": b["size_m"][2]}
    return done


def dressing_placed(report: list, lay: dict) -> list:
    """Each dressing item (with_dressing) with how many of its piece, and its copies, the layout placed."""
    got = {}
    for q in lay.get("pieces") or []:
        got[q.get("copy_of") or q["id"]] = got.get(q.get("copy_of") or q["id"], 0) + 1
    return [dict(r, placed=got.get(r["piece"], 0)) if r.get("piece") else dict(r) for r in report or []]


def build(spec: dict, set_id: str, library=None) -> tuple:
    # a piece another floor piece stands on is that piece's base (place_layout.take_bases): no mesh of the kind
    # the spec gave it, no place of its own; laid under what it carries once the room is solved
    spec, bases = L.take_bases(spec)
    # a doorframe, a door or a window named as a loose piece is part of the building: no free-standing mesh
    spec, structure = L.take_structure(spec)
    # a thing the solid world already builds by the stage (solid_marks) is a place on the ground there: no piece
    # of its own to make or lay out, and people sent to it stand by the world's own
    smarks = solid_marks(spec) if spec.get("_open_top") else {}
    if smarks:
        spec = dict(spec, pieces=[p for p in spec.get("pieces") or [] if p.get("id") not in smarks],
                    relations=[r for r in spec.get("relations") or [] if not {r.get("a"), r.get("b"), r.get("c")} & set(smarks)],
                    named_places={ph: v for ph, v in (spec.get("named_places") or {}).items() if v not in smarks},
                    _solid_marks_of=dict(spec.get("named_places") or {}))
        print(f"the world builds them: {', '.join(f'{k} ({v['look'][:40]})' for k, v in smarks.items())}", file=sys.stderr)
    spec = said_sizes(spec)
    rec, res = records_for(spec, library)
    spec, too_big = larger_than_the_place(spec, rec)
    if too_big:
        print(f"larger than the place itself, left out: {', '.join(too_big)}", file=sys.stderr)
    # (a made floor in the open, open_floor: laid out and built as a room, its world round it)
    open_top = bool(spec.get("_open_top"))
    spec0, world = spec, spec.get("kind") == "outdoors" and not open_top
    marks = world_marks(spec, library) if world else {}
    marks = dict(marks, **smarks)
    if open_top:                              # (its world is not laid out: it lies round the floor)
        spec = dict(spec, pieces=[p for p in spec.get("pieces") or [] if p.get("kind") != "terrain"])
        # (nothing is overhead: a thing taller than the stage, a post or a tower on the floor, is no fault of the
        # set's, sets/layout.py check "taller than the room")
        tall = max([float(rec[p["id"]]["size_m"][2]) for p in spec["pieces"] if p["id"] in rec] + [0.0])
        rm = spec.get("_room_m")
        if rm and tall + OPEN_HEAD_M > float(rm[2]):
            spec = dict(spec, _room_m=[rm[0], rm[1], round(tall + OPEN_HEAD_M, 2)])
    if world:                                 # (the place's world is not laid out: it holds the whole stage)
        # ... nor is a landmark the world itself shows (world_marks): it is a place on the ground there
        spec = dict(spec, pieces=[p for p in spec.get("pieces") or [] if p.get("kind") != "terrain" and p["id"] not in marks],
                    relations=[r for r in spec.get("relations") or [] if not {r.get("a"), r.get("b"), r.get("c")} & set(marks)],
                    named_places={ph: v for ph, v in (spec.get("named_places") or {}).items() if v not in marks})
    data = None
    if world:
        # the stage in the open holds what stands on it: each size made wide enough for the largest piece with
        # room all round it and for people beside it (a 20 m landmark found no place on a 12 m stage)
        data = L.load_data()
        big = max([max(rec[p["id"]]["size_m"][:2]) for p in spec.get("pieces") or [] if p["id"] in rec] + [0.0])
        rk = json.loads(json.dumps(data["room_kinds"]["outdoors"]))
        for k, v in rk["sizes_m"].items():
            side = max(v[0], round(big + v[0] / 2 + 2.0, 1))
            rk["sizes_m"][k] = [side, side, max(v[2], round(big, 1))]
        data["room_kinds"]["outdoors"] = rk
    # a thing fixed up on a wall or over an opening ("hangs_m") takes no floor: the room is laid out without it
    # and it is hung afterwards (a sword over the door was a piece with "no free position on a wall", 11-17)
    spec = dict(spec, pieces=[p for p in spec.get("pieces") or [] if not p.get("_unseen")])    # (left_unseen)
    hung = [p for p in spec.get("pieces") or [] if isinstance(p.get("hangs_m"), (int, float))]
    floor_spec = spec if not hung else dict(
        spec, pieces=[p for p in spec["pieces"] if p not in hung],
        relations=[r for r in spec.get("relations") or []
                   if not {r.get("a"), r.get("b"), r.get("c")} & {p["id"] for p in hung}],
        named_places={ph: v for ph, v in (spec.get("named_places") or {}).items() if v not in {p["id"] for p in hung}})
    # solve, then the ladder (never drops a piece the plan names); once for one room (L.solve_once)
    import config as C
    lay = L.solve_once(floor_spec, rec, data, Path(library or C.LIBRARY) / "set" / set_id / "layout_memo.pkl")
    # (a picture stage has no wall to hang anything on: whatever hangs there hangs on a post, however low)
    # (a world room has its walls, its shell's: what hangs, hangs on them, on no post)
    shell_ = any(p.get("kind") == "room" for p in (spec.get("_solid_world") or {}).get("parts") or [])
    hang(lay, hung, rec, (STAGE_NO_EDGE_M if spec.get("_picture_stage") else float(spec.get("_edge_m") or OPEN_EDGE_M))
         if open_top and not shell_ else None)
    fitted = as_fitted(lay, spec, rec, spec.get("_sheet_fit"))
    # (said, each time: a thing the drawing's fit stands that the set does not hold was dropped by some rule on the
    # way here, and for two days nothing said that windows and doors were, 12-06)
    lost = sorted(set((spec.get("_sheet_fit") or {}).get("things") or {}) - set(fitted))
    if lost:
        print(f"fitted on the drawing, not in the set: {lost}", file=sys.stderr)
    lay["bases"] = L.lay_bases(lay, bases)
    ss = L.to_set_spec(spec, lay, data)
    kit = kit_for(spec.get("period"))
    out = dict(id=set_id, place=spec.get("place"),        # (the plan's place it was built for: from_plan picks it)
               description=spec.get("room") or "", style=spec.get("period"), tags=[spec.get("kind")],
               **dress(ss, lay, spec, kit))
    if crowd_line(spec):                                 # the place's crowd, in the story's and the director's words
        out["crowd"] = crowd_line(spec)
        if spec.get("_crowd_size") == "many":
            out["crowd_size"] = "many"
    bare = (spec.get("_concept") or {}).get("bare") or {}       # the place's own walls and floor: the concept's
    if open_top and not (bare.get("walls") or {}).get("colour"):
        # (the edge of a made floor whose picture shows no stretch of it: of the floor's own material, never the
        # period's wall of a room)
        fm = next((w.get("material") for w in out["structure"] if w.get("kind") == "floor"), None)
        for w in out["structure"]:
            if w.get("kind") == "wall" and fm:
                w["material"] = fm
    if bare and out.get("structure"):
        mats = json.loads(json.dumps(out["materials"]))
        if bare.get("walls"):
            # the walls are the picture's: the period's own wall dressing (dado, rails, skirting, panels) comes off
            # them (a white rail ran round the forge's stone walls and through every key, 11-17)
            for w in out["structure"]:
                if w.get("kind") == "wall":
                    for k in ("dado", "trim", "plates"):
                        w.pop(k, None)
        said = str(((spec.get("_concept") or {}).get("surfaces") or {}).get("floor") or "").lower()
        how = next((v for k, v in FLOOR_OF.items() if re.search(rf"\b({k})", said)), None)
        if how:                              # the floor the picture shows, where the period's is another
            for w in out["structure"]:
                if w.get("kind") == "floor" and w.get("material") in mats:
                    mats[w["material"]] = dict(how)
        used = {"walls": {w.get("material") for w in out["structure"] if w.get("kind") == "wall"}
                | {(w.get("dado") or {}).get("material") for w in out["structure"] if w.get("kind") == "wall"},
                "floor": {w.get("material") for w in out["structure"] if w.get("kind") == "floor"}}
        for k, names in used.items():
            for n in names - {None}:
                if bare.get(k, {}).get("colour") and n in mats:
                    mats[n] = dict(mats[n], color=bare[k]["colour"])
                    mats[n].pop("color2", None)
        out["materials"] = mats
    out["words"], out["surfaces_words"] = room_words(out, lay, kit, {r["asset_id"]: r for r in P.load_records(library)})
    if (spec.get("_concept") or {}).get("surfaces_words"):       # the place's own surfaces, as its concept shows them
        out["surfaces_words"] = spec["_concept"]["surfaces_words"]
        out["concept"] = spec["_concept"]["concept"]
    if open_top:                              # (a made floor in the open: its floor's own picture, no wall's)
        wall_pictures(out, spec, library, lay)
    elif not world:                           # (a place in the open has no walls to face: a ring of wall panels
        wall_faces(out, lay, spec, library)   # stood round the forge yard's stage, 11-18)
    cabin_stage(out, spec, library)
    hung_posts(out, lay)
    based = base_boxes(out, lay)
    for b in lay["bases"]:                   # (what else stands where a base is: reported, it is laid out first)
        on_ = [q["name"] for q in lay["pieces"] if b.get("rect") and q["name"] not in b["of"] and not q.get("hang")
               and not q.get("flat") and L.overlap(q["rect"], b["rect"])]
        if on_:
            next(d for d in based if d["id"] == b["id"])["stands_on_it"] = on_
    if spec0.get("_solid_world"):
        # a solid that stood for a piece meanwhile (world_props) goes where that piece is laid: one made under another
        # name than asked was found in the library, and a sheaf's model stood inside the plan's sheaf of cones and
        # sticks, a yellow hourglass in the field (12-13)
        laid = {q.get("id") for q in lay["pieces"] if q.get("asset") and q.get("position")}
        sw_ = spec0["_solid_world"]
        spec0 = dict(spec0, _solid_world=dict(sw_, parts=[p for p in sw_.get("parts") or []
                                                         if not (p.get("_piece") and p["_piece"] in laid)]))
    staged = solid_world_stage(out, spec0) if spec0.get("_solid_world") else \
        world_stage(out, spec0, library) if world else open_floor_stage(out, spec0, library) if open_top else None
    drawn_lights(out, lay, spec)
    lit = room_light(out, spec)
    room_post(out)
    # a window or door is a set thing named by its wall (setfacts: "<window|door>_<wall>"), not the layout's name
    alias = {o["name"]: f"{'window' if 'window' in o['kind'] else 'door'}_{o['wall']}" for o in lay["openings"]
             if o.get("name") and o.get("wall") and o["kind"] in ("window", "door")}
    ss["named_places"] = {ph: alias.get(v, v) for ph, v in ss["named_places"].items()}
    for ph, v in (spec.get("named_places") or {}).items():       # (the open floor is a place with no piece)
        if v == "floor":
            ss["named_places"][ph] = "floor"
    if marks:                                 # the land's own things: places on the ground, named as their pieces were
        half = min(out["size_m"][:2]) / 2 - 1.0
        out["marks"] = []
        for pid, mk in marks.items():
            x, y = mk["at"]
            r = math.hypot(x, y)
            if r > half > 0 and not mk.get("_on_stage"):     # (kept on the stage; a solid mark is already)
                x, y = x * half / r, y * half / r
            out["marks"].append({"name": f"land_{pid}", "position": [round(x, 3), round(y, 3)], "toward": mk["toward"],
                                 "look": mk["look"]})
        for ph, v in (spec0.get("_solid_marks_of") or spec0.get("named_places") or {}).items():
            if v in marks:
                ss["named_places"][ph] = f"land_{v}"
    if world:                                 # the land's places the ground map shows: places on the ground
        import config as C
        t_ = next((p for p in spec0.get("pieces") or [] if p.get("kind") == "terrain"), None)
        rp_ = Path(library or C.LIBRARY) / "prop" / P.generation_request(t_)["asset_id"] / "asset.json" if t_ else None
        lm, ln = land_marks(spec0, (json.loads(rp_.read_text()).get("world") or {}) if rp_ and rp_.exists() else {},
                            min(out["size_m"][:2]) / 2 - 1.0)
        if lm:
            out["marks"] = list(out.get("marks") or []) + lm
            ss["named_places"].update(ln)
    # a place the plan names at a piece that was not made (left out: no picture of it, no shape) is the floor where
    # it would have stood. Held to nothing, one unmade broom on a stable's back wall stopped the whole stable, and
    # none of its 46 shots was staged (12-11). So too one made but with no room left for it: a coiled rope with no
    # free floor stopped a ship's deck and its 18 shots (12-13)
    on_floor = [ph for ph, v in ss["named_places"].items() if not v and (spec.get("named_places") or {}).get(ph)]
    for ph in on_floor:
        ss["named_places"][ph] = "floor"
    report = {"pieces": res["summary"], "left_out": [p for p in res["pieces"] if p["status"] != "library"],
              **({"places_on_floor": on_floor} if on_floor else {}),
              "layout_ok": lay["ok"], "unmet": lay["unmet"], "status": lay.get("status"),
              "ladder": lay.get("ladder"), "dropped": lay.get("dropped"), "reask": lay.get("reask"), "checks": L.check_layout(lay, spec),
              "named_places": ss["named_places"], **({"world": staged} if staged else {}),
              **({"structure_dropped": structure} if structure else {}),
              **({"bases": based} if based else {}),
              **({"base_dropped_relations": spec["_base_dropped_relations"]} if spec.get("_base_dropped_relations") else {}),
              **({"room_light": "a grid of soft lights: the room had no light of its own"} if lit else {}),
              "unresolved_phrases": [ph for ph in spec.get("_phrases") or [] if ph not in ss["named_places"]],
              **({"dressing": dressing_placed(spec.get("_dressing"), lay)} if spec.get("_dressing") else {}),
              **({"picture_left": spec["_picture_left"]} if spec.get("_picture_left") else {}),
              **({"picture_refused": [n for n in lay.get("refused") or [] if n.get("what") != "repeated"]}
                 if lay.get("refused") else {})}
    if spec.get("_sheet_boxes") and spec.get("_sheet_cam"):
        report["blocks"] = blocks_seen(lay, spec)
    elif spec.get("_cut_boxes"):
        report["cut_blocks"] = cut_blocks(lay, spec)
    if fitted:
        report["fitted"] = fitted
    return out, ss["named_places"], report


def cut_blocks(lay: dict, spec: dict) -> dict:
    """{piece id: {"name", "set_name", "box"}}: each laid piece cut from a drawing not measured (a world in the
    open), its box in the drawing, for its model to be set beside its picture there (story_keys set_like). Its name
    is what it is, from its look ("barley bundle"), not its kind: a work piece by its kind's name was passed over,
    and a sheaf made as a yellow hourglass of sticks stood in a field unseen (12-13)."""
    looks = {str(p.get("id")): str(p.get("look") or "") for p in spec.get("pieces") or []}
    out = {}
    for q in lay.get("pieces") or []:
        b = (spec.get("_cut_boxes") or {}).get(q.get("id"))
        if not b or not q.get("name"):
            continue
        what = re.split(r"[,;:(]| of ", looks.get(str(q["id"])) or "", maxsplit=1)[0].strip()
        out[q["id"]] = {"name": what or q["name"], "set_name": q["name"], "box": b}
    return out


def blocks_seen(lay: dict, spec: dict) -> dict:
    """{piece id: {"name", "box", "seen", "iou"}}: each laid piece's block seen from its drawing's camera, against its
    box in the drawing (sets/blocks.py): how well the set stands as its drawing does, thing by thing."""
    import blocks as BK
    cam = BK.camera(spec["_sheet_cam"])
    out = {}
    for q in lay.get("pieces") or []:
        b = spec["_sheet_boxes"].get(q.get("id"))
        if not b or not q.get("position") or not q.get("size_m"):
            continue
        pos = q["position"][:2]
        sz = list(q["size_m"][:3])
        z0 = float(q.get("on_z_m") or q.get("z_m") or 0.0)
        seen = BK.seen_box(cam, pos, sz, q.get("facing") or (0.0, -1.0), z0=z0)   # (a raised thing from its height)
        out[q["id"]] = {"name": q.get("name") or q["id"], "box": b, "seen": seen, "iou": round(BK.iou(seen, b), 3)}
    return out


def main():
    a = sys.argv[1:]
    spec = json.loads(Path(a[0]).read_text())
    spec = spec.get("sheet", spec)
    import world_parts as _WP_
    spec = _WP_.without_far(spec) if spec.get("kind") == "outdoors" else spec
    spec = with_beds(spec)
    if "--style" in a:                                 # the book's art style: what its pieces are drawn in
        spec["_style"] = Path(a[a.index("--style") + 1]).read_text().strip().rstrip(".")
    if "--concept" in a:
        spec = with_concept(spec, json.loads(Path(a[a.index("--concept") + 1]).read_text()))
    if "--dress" in a:                                 # the place's dressing (scenes/place_dress.py), each item placed
        spec = with_dressing(spec, json.loads(Path(a[a.index("--dress") + 1]).read_text()))
    if "--world" in a:                                 # the story's solid world: this place as a spot of it
        import world_parts as WP
        plan = WP.for_place(json.loads(Path(a[a.index("--world") + 1]).read_text()), str(spec.get("place") or ""))
        if plan:
            spec = with_world(spec, plan)
    if "--world-plan" in a:                            # the place's own solid world (scenes/world_plan.py)
        srcs = json.loads(Path(a[a.index("--sheet-props") + 1]).read_text()) if "--sheet-props" in a else None
        dep = json.loads(Path(a[a.index("--sheet-depth") + 1]).read_text()) if "--sheet-depth" in a else None
        shp = Path(a[a.index("--world-plan") + 1]).with_name("world_sheet.json")
        if shp.exists():                               # (what its drawing was read to show: each thing's words)
            spec["_sheet_shows"] = json.loads(shp.read_text()).get("shows") or []
            spec["_sheet_png"] = str(shp.with_suffix(".png"))
        bxp = Path(str(next(iter(srcs.values())))).with_name("boxes.json") if srcs else None
        if bxp and bxp.exists():                       # (where the drawing shows each thing cut from it)
            spec["_cut_boxes"] = {k: v["box"] for k, v in (json.loads(bxp.read_text()).get("spec") or {}).items()
                                  if isinstance(v, dict) and v.get("box")}
        fitp = Path(a[a.index("--sheet-fit") + 1]) if "--sheet-fit" in a else None
        spec = with_world(spec, json.loads(Path(a[a.index("--world-plan") + 1]).read_text()), sources=srcs,
                          depth=dep, fit=json.loads(fitp.read_text()) if fitp and fitp.exists() else None)
        if dep and dep.get("drawn"):                   # (which drawn thing each piece is: its box in the drawing)
            spec["_drawn_boxes"] = {str(t.get("of") or t.get("id")): t["box"] for t in dep["drawn"] if t.get("box")}
        if "--sheet-looks" in a:                       # (a piece unlike its drawing: made again from its words)
            spec["pieces"] = with_looks(spec.get("pieces") or [],
                                        json.loads(Path(a[a.index("--sheet-looks") + 1]).read_text()))
    if "--time" in a:                                  # the place's time of day (scenes/place_spec.py time_of_day)
        spec["_time"] = a[a.index("--time") + 1]
    spec = with_crowd(spec)
    spec, _ = L.take_bases(spec)                       # (a base is no piece to make: places/generate.py reads this)
    if "--solid-pieces" in a:                          # the pieces built from plain solids (places/piece_parts.py)
        spec = with_solids(spec, json.loads(Path(a[a.index("--solid-pieces") + 1]).read_text()))
    if "--emit" in a:                                  # the spec as it is built (after the concept check)
        Path(a[a.index("--emit") + 1]).write_text(json.dumps(spec, indent=1))
        if "--write" not in a and "--models-out" not in a:
            # (asked for the spec alone, the room is not laid out: every step that makes the place's pieces asks
            # for it, up to eight times a place, and each one searched a whole layout nobody read, ten rungs of
            # the ladder with the pieces not yet made: 97 minutes of one night's deck, 12-19)
            return 0
    lib = Path(a[a.index("--library") + 1]) if "--library" in a else None
    if "--models-out" in a:
        # each piece the drawing shows with the model made for it: what img3d/sheet_fit.py stands in the drawing
        import config as C
        rec, _ = records_for(spec, lib)
        bx = dict(spec.get("_sheet_boxes") or {}, **(spec.get("_drawn_boxes") or {}))
        th = {}
        for p in spec.get("pieces") or []:
            g = Path(lib or C.LIBRARY) / "prop" / rec[p["id"]]["asset"] / "export" / f"{rec[p['id']]['asset']}.glb" \
                if p.get("id") in rec else None
            if g and g.exists() and bx.get(p["id"]) and not p.get("_unseen") and p.get("kind") not in ("terrain", "rug"):
                th[p["id"]] = {"box": bx[p["id"]], "glb": str(g), "asset": rec[p["id"]]["asset"],
                               "look": str(p.get("look") or "")}
        Path(a[a.index("--models-out") + 1]).write_text(json.dumps({"things": th}, indent=1))
        print(json.dumps({"models": len(th)}))
        return 0
    out, named, report = build(spec, a[1], lib)
    print(json.dumps(report, indent=1)[:4000])
    if "--write" in a:
        import config as C
        d = Path(lib or C.LIBRARY) / "set" / a[1]
        d.mkdir(parents=True, exist_ok=True)
        (d / "spec.json").write_text(json.dumps(out, indent=1))
        (d / "named_places.json").write_text(json.dumps(named, indent=1))
        (d / "place_build_report.json").write_text(json.dumps(report, indent=1))
        if report.get("blocks") and spec.get("_sheet_png") and Path(spec["_sheet_png"]).exists():
            # (the drawing with each piece's box in it and its block as the set stands it: blocks.png)
            import blocks as BK
            BK.overlay(Path(spec["_sheet_png"]), BK.camera(spec["_sheet_cam"]), list(report["blocks"].values()),
                       d / "blocks.png")
        print("written", d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
