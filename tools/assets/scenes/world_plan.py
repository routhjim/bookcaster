"""A place's world plan written by the directing model (stdlib): the big solid things of the place and of what lies
round it out to the horizon, each by kind, real size and position (sets/world_parts.py, world/1). Validated by code
and re-asked with the faults stated (never patched by hand); cached by the prompt.

    python tools/assets/scenes/world_plan.py PLACE_SPEC.json OUT.json [--concept CONCEPT.json] [--time WORDS]
                                             [--cache DIR] [--url URL] [--mood WORDS]

The model decides what stands where and how large; code builds every part as plain solids at that size. Structure
and scale only: what a surface looks like is the drawing step's.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sets"))
import world_parts as WP  # noqa: E402

SEED = 7
MAX_ASKS = 3
SERVER_FAILED = 3          # this script's exit when the model's server failed (1: a plan written with faults)
CLEAR_R_M = 1.5            # the middle of the stage is kept clear of solids: the people stand there
HILL_OFF_M = 60.0          # a hill's nearest edge is at least this far beyond the stage
HORIZON_M = 2000           # a ground or water at least this wide: the world reaches the horizon
MAX_PARTS = 120
KIND_MOST = 14             # ... and of one such kind whatever their names
SAME_MOST = 5              # how many parts of one kind and one name a plan may hold, of the kinds written one by one
ONE_BY_ONE = ("beast", "sheaf", "stack", "rock", "tree", "barrel", "bench", "table", "jars", "cart", "tent", "lantern", "lamp")
MAX_DRESSING = 30          # how many dressing parts a plan may hold
DRESSING = ("bench", "table", "barrel", "lantern", "garland", "star")
# How full a world is. A plan that can be built but stands bare is asked again with what it lacks; the last answer
# is built as it is (a bare world is still a world: these never send a place back to the picture route).
SIDES = (("east", 0), ("north", 90), ("west", 180), ("south", 270))
SIDE_FAR_M = 120.0         # a side is furnished by what stands within this of the stage's edge ...
SIDE_NEAR_M = 6.0          # ... and at least this far from the stage's middle (on its rim or beyond)
SIDE_LEAST = 2             # ... at least this many things on every side
NEAR_M = 12.0              # "by the people": within this of the stage's edge
NEAR_LEAST = 8             # the things by the people, dressing and all
NIGHT_LIGHT_M = 25.0       # at night, lights within this of the stage ...
NIGHT_LIGHTS = 3           # ... at least this many
FAR_KINDS = ("hill", "stars")          # what furnishes no side: the far land and the sky
MANY = ("trees", "rocks", "flock")
TINY_M = 0.3               # a block smaller than this every way is no part of a world
# real sizes a part's numbers must lie in (metres): a wrong scale is the fault this plan exists to prevent
RANGES = {"building": {"w": (2.5, 60), "d": (2.5, 80), "h": (2.2, 45)},
          "room": {"w": (2.5, 40), "d": (2.5, 40), "h": (2.0, 12)}, "mast": {"height_m": (3, 60)},
          "hull": {"length_m": (3, 120), "beam_m": (1, 25), "depth_m": (0.5, 15)}, "lamp": {"height_m": (1.5, 8)},
          "ship": {"length_m": (3, 120)}, "tree": {"height_m": (1.5, 40)}, "wall": {"height_m": (0.3, 8)},
          "fence": {"height_m": (0.5, 3)}, "fire": {"diameter_m": (0.4, 4)}, "flock": {"height_m": (0.2, 2.2)},
          "stack": {"diameter_m": (0.5, 12), "height_m": (0.4, 10)}, "sheaf": {"height_m": (0.4, 4)},
          "beast": {"height_m": (0.2, 2.2)}, "jars": {"height_m": (0.2, 2)}, "town": {"rise_m": (0, 150)},
          "steps": {"w": (0.8, 60), "d": (0.5, 40), "h": (0.3, 20)}, "arcade": {"w": (1.2, 80), "d": (1.2, 80), "h": (2.0, 15)}}

ASK = """You are laying out a film set as a SOLID 3D WORLD for the place "{place}" of a story.
What the story says of the place: {words}
{seen}{time}{mood}{inside}
Write the big solid things of the place and of everything round it, out to the horizon, each by its kind, its REAL
size in metres and where it stands, and then DRESS the place: the smaller things that make it that place at that
hour and season in the story (see "Dressing" below). Things people hold or wear are not yours: leave them out.
Surfaces need no detail, only the right shape, size, place and material.

Frame: metres; x = east, y = north, z = up. The people of the story stand on a flat floor round the origin [0, 0],
its top at z = 0. Scale: a person is 1.75 m tall, a door 2 m, one storey of a house 2.8 m.

Reply with JSON only:
{{"schema": "world/1",
 "stage_m": [W, D, H],        the flat floor the people stand and walk on, centred on the origin (H: the clear height);
                              only as large as the story's people need there, seldom more than 14 m either way: the
                              place goes on beyond it as parts
 "ground": [{{"name", "material", "z_m"}}],     what lies under and round everything, out to the horizon: water, or land
 "parts": [ ... ],
 "spots": {{{spots}}},        where each named thing of the place stands: {{"at": [x, y], "facing": [dx, dy]}}
 "night": true | false}}

Part kinds. Every part has "kind", "name" (short, lowercase, what it is), "at": [x, y, z] (the middle of its BASE)
and may have "yaw_deg" (turned counter-clockwise seen from above):
- "ship": a WHOLE sailing vessel (hull, open main deck with rails, cabin under a raised stern, foredeck, masts,
  yards, rigging) from "length_m"; may have "beam_m", "masts" (1 to 3), "cabin": true | false, "sails": "furled" |
  "set". "at" is the middle of its open main deck (the deck's top), the bow toward +x before "yaw_deg". Use this for
  any ship or boat, never a hull and masts of your own.
- "row": buildings side by side along a line, "from": [x, y, z] "to": [x, y, z], their fronts toward "front": [x, y];
  may have "width_m": [least, most], "height_m": [least, most] (to the eaves), "depth_m", "gap_m", "lit" (share of
  lit windows). Use this for a street, a waterfront or a town's edge, never house by house.
- "room": the shell of a place INDOORS, round the stage: "at": [0, 0, 0], "size_m": [width x, depth y, height to
  the roof's timbers], "wall": material, "floor": material, "roof": "beams" | "flat" | "none", "roof_material",
  "doors": [{{"side": "north" | "east" | "west", "at_m": how far along that wall from its middle, "width_m",
  "height_m"}}], "windows": [{{"side", "at_m", "width_m", "z_m": its sill's height, "height_m"}}]. Its south side is
  left open: the place is seen through it, as a stage is. Only for a place indoors, and then exactly one.
- "stalls": a row of stalls for beasts along a wall, whole (partitions, posts, half-doors, a trough, straw):
  "from": [x, y, z] "to": [x, y, z] (the wall's line), "front": [x, y] (the side they open to), "count",
  "depth_m", "height_m". Use this wherever beasts are kept, never partitions and posts of your own; a beast that
  stands in a stall is a "beast" placed inside it.
- "beast": ONE animal standing or lying at "at", "yaw_deg" (the way it faces), "height_m" (at the shoulder: an ox
  1.4, a donkey 1.1, a goat 0.7), "material": "hide_brown" | "hide_grey" | "wool", "lying": true | false.
- "town": a far village or town seen whole from the stage, its houses stepped up its own rising ground: "at" (its
  middle), "size_m": [across, deep], "count" (houses), "height_m": [least, most], "rise_m" (how far its back stands
  above its front), "roof": "flat" | "gable", "wall", "lit". Use this for any settlement more than 80 m off, and
  make it large enough to be seen from the stage: at least a third as wide as it is far away.
- "deck": a flat floor people can stand on, its TOP at at's z. "size_m": [x, y], "material", "rail_m" (height of a
  rail or low wall round it, 0 for none), "rail_open": the sides without it, of "north", "south", "east", "west".
- "block": any plain solid (a wall, a cabin, a quay, a rock). "size_m": [x, y, z], "material".
- "steps": a flight of steps people climb. "size_m": [width, depth, height], "up": the side it rises toward ("north",
  "south", "east" or "west"), "material". Never a "block".
- "arcade": a roof on posts with open sides, people walking under it (a colonnade, a porch, a roofed walkway, a
  market shelter). "size_m": [x, y, height to the eaves], "posts": how many along each long side, "back": the one
  side closed by a wall ("north", "south", "east" or "west"; leave it out when all sides are open), "material",
  "roof_material". Never a "block" or a "building": those are solid.
- "building": a house, a shed, a hall, a tower. "size_m": [width x, depth y, height to the eaves], "roof": "gable" or
  "flat", "pitch_deg", "ridge": "x" or "y", "wall": material, "roof_material", "windows": {{"rows", "cols", "lit":
  the share of windows with light in them, 0 to 1, "sides": [...]}}, "door_side".
- "hull": the body of a ship or boat under its deck, pointed toward +x before "yaw_deg". "at" is the middle of its
  DECK LINE. "length_m", "beam_m", "depth_m" (deck down to the keel; the water stands about two thirds up it).
- "mast": "height_m", "diameter_m", "yards": [{{"z_m", "length_m", "sail": "furled" | "set" | null}}],
  "stays": [[x, y, z], ...] where its ropes come down to.
- "pole": a round bar from "at" to "to": [x, y, z], "diameter_m", "material" (a spar, a post, a flagstaff).
- "lamp": a post with a lit head. "height_m", "lumens" (a lantern 600, a street lamp 1500), "head": "flame" (a
  torch, a cresset, a fire basket) | "globe" (a glass street lamp, only in a time that has them).
- "lights": a string of small lamps hanging from "from": [x, y, z] to "to": [x, y, z], "count", "sag_m" (only in a
  time and country that has them).
- "hill": far high land, a broad rounded rise. "size_m": [x, y, z], "material". Its middle stands at least as far
  from the stage as half its own width.
- "tree": one tree at "at", "height_m", "form": "broad" | "tall" (narrow, like a cypress or a fir) | "bare".
  "trees": many at once, scattered over "area": [[x, y], [x, y]] (two opposite corners), "count", "height_m":
  [least, most], "form". Use "trees" for a wood, an orchard, a line of trees, never tree by tree. (Many at once
  never stand in the middle of the stage or on a spot: the area may cross them.)
- "rock": one boulder at "at", "size_m" (its width). "rocks": "count" of them over "area", "size_m": [least, most].
- "wall": a low wall along a line (a field wall, a garden wall, a parapet), "from": [x, y, z] "to": [x, y, z],
  "height_m", "thick_m", "material". "fence": posts and rails along "from" "to", "height_m".
- "fire": an open fire on the ground at "at" (a campfire, a brazier's coals): it glows and lights what is near.
- "tent": "size_m": [width, depth, ridge height], "material". "stack": a rounded heap standing on the ground (hay,
  straw, sacks, nets), "diameter_m", "height_m", "material". "sheaf": cut stalks standing tied in a bundle (grain,
  reeds, flax), "height_m", "diameter_m" (at its foot), "material"; one part for each sheaf (a bundle of
  stalks is a sheaf, never a stack).
- "cart": a two-wheeled cart or wagon, "size_m": [length, width, height of its bed's rim], "load": "jars" | "sacks" |
  "hay" (what stands in it, if anything), its shafts toward +x before "yaw_deg". "jars": "count" tall clay jars
  or pots standing together at "at", "height_m".
- A bush is a "tree" (or "trees") lower than 1.5 m.
- "flock": "count" grazing animals scattered over "area", "height_m" (at the shoulder: a sheep 0.7, a cow 1.4),
  "material".
- "stars": the stars of a clear night sky, "count" (150 for a sky full of them). One such part, with "at": [0, 0, 0].
Dressing, at the people's own scale (a bare place reads as an empty stage: dress it with what the story's words and
the hour give, several of each where a place would have several):
- "bench": "size_m": [length, depth, seat height], "material". "table": "size_m": [length, width, height], "material".
- "barrel": "height_m", "diameter_m", "material".
- "lantern": a small lit lantern hung or standing at "at": [x, y, z] (its own height above the floor), "lumens".
- "garland": greenery hung from "from": [x, y, z] to "to": [x, y, z], "sag_m" (along a rail, over a door, between
  posts, never across the middle of the place), "thick_m" (0.08 a string of herbs, 0.2 a swag of boughs),
  "berries": true only where red berries or fruit hang among it.
- "star": a lit paper star hung at "at": [x, y, z], "diameter_m" (only where the story's words have one).
At most {dress} dressing parts in all, none smaller than 0.3 m: things one would notice from across the place.
Never scatter many copies of one small thing (what lies strewn on the ground is the ground's own look, not a part).
A thing that has a spot (see "spots") is made on its own: never build it as a part too.
Materials: {materials}.

Rules:
- The stage's floor is real: a "deck" (or the ground itself at z_m 0) lies under the whole stage, its top at z = 0.
- Nothing solid stands within {clear} m of the origin, and every spot is on the stage, clear of every solid.
- Build the place itself whole (all of it, not only the side a picture shows), then what is near it (what one
  would see standing there and turning right round), then the far things, and the ground or water to the horizon.
- Three distances: the place itself in full; within about 100 m the nearby things as plain buildings and blocks;
  beyond that only large masses (hills, a far shore, a far town as a few big blocks).
- Where the light of the place comes from at this hour is yours too: lamps and strings of lights where the story
  has them, lit windows at night.
- Sizes are real. A thing the people stand beside is as large beside them as it would be in life.
- Every part is of the story's own time and country: nothing of a later age or another land (no lamp posts or
  strings of lamps where light is fire, torches and oil lamps), and nothing the story's people would not have.
{fill}- At night at least {lights} lights burn within {lightm:g} m of the stage (lamps, lanterns, a fire, strings of lights,
  lit windows), a far town or village is a "town" with lit windows, never bare blocks, and a clear sky has "stars".
"""


FILL = """- FILL THE WORLD. A camera may look any way from the stage, and every way it looks it must find something: on EACH
  of the four sides (north, east, south, west), from the stage's rim out to {far:g} m beyond it, at least {side} things stand
  (buildings, a row, walls, fences, trees, rocks, tents, stacks, a flock: what that country and that story would
  have there). Open country is never empty: it has its trees, walls, rocks, paths' edges, beasts and far roofs.
- By the people, within {near:g} m of the stage's edge, at least {nearn} things stand, the dressing among them.
"""
# a place whose land is laid from its drawn sheet stands in a full world already: nothing is asked for to fill it
DRAWN = """- The drawing is the place. Add no sort of thing it does not show: on the sides it does not show, more of the
  very things it shows, placed as unevenly as they lie in it (never one at each corner or side). The ground's cover,
  the land's rolling and the far hills are laid for you: write no "hill".
- The open ground stays open: nothing taller than a person stands within {open:g} m of the stage's edge unless the
  drawing has it there.
"""
OPEN_M = 5.0


# a place indoors: its shell is one "room", and the world is what stands in it
# how large a place indoors is, by the size its story gives it: its floor's width and depth and its height, metres
ROOM_SIZES = {"small": (6.0, 5.0, 3.0), "medium": (8.0, 6.5, 3.2), "large": (12.0, 9.0, 4.0)}
ROOM_OVER = 1.3            # a room may be this much larger than its size's either way, no more

INSIDE = """This place is INDOORS. Its shell is ONE "room" part round the origin, about {w:g} m wide (x) and {d:g} m deep (y) and
{h:g} m high: the story's place is {size}, and a room larger than its people need stands empty. "stage_m" is that
room's own floor (the same width and depth, its height the room's), and everything of the place stands inside it as parts: what is built
in along its back and side walls, as THIS kind of place has it (in a stable: stalls, partitions as "wall" or
"fence", racks, troughs as "block"; in a house: a fireplace, shelves, cupboards), what is kept and used there, any
beasts that live there (each a "beast"), what hangs and what gives light. Fill the back wall and both side walls; keep the middle of the floor and the open south
side clear. Write no "hill", "stars", "town", "trees" or "flock", and nothing outside the room but the ground.
"""
# ... and when it has been drawn: the drawing is the room
DRAWN_INSIDE = """- The drawing is the place. Build every thing it shows where it shows it, and add no sort of thing it lacks.
"""


# a room of a kind the set builder knows (sets/room_kinds.json: a study, a bedroom, a sitting room) is of that
# kind's size: one size larger than its own, for the open side the cameras stand at (12-04: every room was barn
# sized, a London study 8 m by 6.5 under 3.2 m beams, its furniture lost in it)
ROOM_KIND_STEP = {"small": "medium", "medium": "large", "large": "large"}


def room_size(spec: dict) -> tuple:
    """(the size's name, its floor and height) of a place indoors, from its spec's "size" and, where the set
    builder knows its kind of room, that kind's own sizes; else ROOM_SIZES (a stable, a hall, a barn)."""
    s = spec.get("sheet", spec)
    k = str(s.get("size") or "medium")
    k = k if k in ROOM_SIZES else "medium"
    try:
        rk = json.loads((Path(__file__).resolve().parents[1] / "sets" / "room_kinds.json").read_text())
        rk = rk.get("room_kinds") or rk
        sz = (rk.get(str(s.get("kind") or "")) or {}).get("sizes_m") or {}
        v = sz.get(ROOM_KIND_STEP[k])
        if v and len(v) == 3:
            return k, (max(v[0], v[1]), min(v[0], v[1]), v[2])        # (wide across its open side)
    except (OSError, ValueError):
        pass
    return k, ROOM_SIZES[k]


def is_inside(spec: dict) -> bool:
    return str(spec.get("sheet", spec).get("kind") or "") not in ("", "outdoors")


def land_drawn(concept) -> bool:
    """Whether the place's land is laid from its drawn sheet (world_land.lay does so from six parts read)."""
    return bool(concept) and len(concept.get("land") or []) >= 6


def words_of(spec: dict) -> str:
    s = spec.get("sheet", spec)
    out = [str(s.get(k) or "").strip() for k in ("_director_room", "whole", "room", "outside")]
    fx = s.get("fixtures") or []
    return " ".join(dict.fromkeys(x for x in out if x)) + (f" Fixed things named: {', '.join(fx)}." if fx else "")


def spot_ids(spec: dict) -> list:
    s = spec.get("sheet", spec)
    # (a far-off piece is the land's, never given a spot on the stage: WP.far_off)
    return [p["id"] for p in s.get("pieces") or [] if p.get("id") and not WP.far_off(p)]


def beasts_of(spec: dict) -> dict:
    """{animal: how many} that stand in the place, as its spec says (12-02: a stable had none, though its song's
    sheep made a chorus there: the plan was only told that a place has "the beasts that live there")."""
    out = {}
    for b in spec.get("sheet", spec).get("beasts") or []:
        if isinstance(b, str) and b.strip():
            k = b.strip().lower()
            out[k] = out.get(k, 0) + 1
    return out


def beast_word(name: str) -> str:
    """An animal's name as one plain word for matching ("a grey donkey" -> "donkey", "sheep" -> "sheep")."""
    ws = re.findall(r"[a-z]+", str(name).lower())
    w = ws[-1] if ws else ""
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


import world_drawn as WD          # noqa: E402  (a place in the open set down where its drawing has it)


def parse_any(txt: str):
    """The JSON object in an answer, whatever it is of; None when there is none."""
    m = re.search(r"\{.*\}", str(txt or ""), re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except ValueError:
        return None


def measured_of(concept) -> dict:
    """The drawing's measure (world_drawn.in_plan) when the plan is written by it: it has things."""
    m = concept.get("measured") if isinstance(concept, dict) else None
    return m if isinstance(m, dict) and m.get("things") else {}


def beasts_missing(plan: dict, spec: dict) -> list:
    """[(animal, how many more)] the place's animals the plan's beast parts lack."""
    have = {}
    for p in plan.get("parts") or []:
        if isinstance(p, dict) and p.get("kind") == "beast":
            w = beast_word(p.get("name") or "")
            have[w] = have.get(w, 0) + 1
    return [(b, n - have.get(beast_word(b), 0)) for b, n in beasts_of(spec).items() if have.get(beast_word(b), 0) < n]


def prompt(spec: dict, concept: dict | None, time: str, mood: str = "", period: str = "") -> str:
    return _prompt(spec, concept, time, mood, period) + (
        "The animals that stand in this place, each its own \"beast\" part (named for the animal, at the side or "
        "back of the place, clear of the spots where people stand): "
        + ", ".join(f"{n} {b}" for b, n in beasts_of(spec).items()) + ".\n" if beasts_of(spec) else "")


def _prompt(spec: dict, concept: dict | None, time: str, mood: str = "", period: str = "") -> str:
    s = spec.get("sheet", spec)
    seen = ""
    if concept and concept.get("shows"):
        # the place's world sheet, read line by line (scenes/concept.py read_sheet): the world is that drawing built
        bits = [f"its ground: {concept['ground']}" if concept.get("ground") else "",
                f"far off: {concept['far']}" if concept.get("far") else "",
                f"the light: {concept['light']}" if concept.get("light") else ""]
        seen = ("The place has been DRAWN, full and dressed, and the world you write is that drawing built whole. The "
                "drawing is seen from the south looking north: its left is west (-x), its right is east (+x), what "
                "is near in it lies to the south (-y), what is far lies to the north (+y). It shows, one thing per "
                "line (what; how many; where; how large; of what):\n"
                + ("\n".join(f"- {ln}" for ln in concept["shows"]) + "\n" if not measured_of(concept) else
                   "\n".join(WD.lines(concept["shows"], measured_of(concept))) + "\n"
                   "Where a line is MEASURED the drawing itself was measured: x is metres east of the stage's "
                   "middle, y metres north of it. Its thing stands exactly there, whatever the line's own words for "
                   "where: one part for each measure, with those x and y and that height, and every part written "
                   "for a line carries \"of\": that line's number. A line with no measure is placed by its words, "
                   "beside the measured ones.\n" + WD.sight(measured_of(concept)))
                + (f"The drawing was made from this description of the set, which names its things more exactly: "
                   f"{concept['said']}\n" if concept.get("said") else "")
                + ("Also " + "; ".join(b for b in bits if b) + ".\n" if any(bits) else "")
                + "Build EVERY thing of it where the drawing has it, with the kind that fits it best, and then what "
                "must stand on the sides the drawing does not show (behind the viewer too), in the same manner: "
                "more of the same things the drawing has, not things of another sort. The ground's own cover "
                "(grass, straw, grain, scrub) and the land's rolling are laid for you from the drawing: write none.\n")
    elif concept:
        things = [f"{x['name']}" + (f" (about {max(x['real_m']):g} m)" if x.get("real_m") else "")
                  for x in concept.get("seen") or [] if x.get("name")]
        bits = [f"round it: {concept['around']}" if concept.get("around") else "",
                f"far off: {concept['far']}" if concept.get("far") else "",
                f"the light: {concept['light']}" if concept.get("light") else "",
                f"things seen there: {', '.join(dict.fromkeys(things))}" if things else ""]
        seen = "A picture of the place shows, " + "; ".join(b for b in bits if b) + ".\n" if any(bits) else ""
    pieces = {p["id"]: p for p in s.get("pieces") or [] if p.get("id")}
    yours = ""
    if WP.BIG_TRIAL:
        # (the trial of world_parts.BIG_TRIAL: what is left to the land gets no spot, and the writer is told to
        # build it. Offered a spot, such a thing fell under "never build it as a part too" and was left out)
        left = [p for p in pieces.values() if WP.far_off(p)]
        pieces = {i: p for i, p in pieces.items() if not WP.far_off(p)}
        yours = ("These things of the place are not made on their own: build each of them from parts, where the "
                 "drawing has it and at its own size: " + "; ".join(
                     str(p.get("look") or "").split(",")[0].strip()[:80]
                     + (f" (about {p['longest_m']:g} m)" if isinstance(p.get("longest_m"), (int, float)) else "")
                     for p in left) + ".\n") if left else ""
    spots = ", ".join(f'"{i}" ({(p.get("look") or p.get("kind") or "")[:80]})' for i, p in pieces.items())
    return ASK.format(place=s.get("place") or "", words=words_of(spec), seen=seen,
                      time=(f"The story's time and country: {period.strip()}. Where its words name a thing that time "
                            f"and country did not have, build what it had in its place for the same use (a kind "
                            f"that fits that, or a \"block\"), named for what it is.\n" if period.strip() else "")
                      + (f"The hour: {time}.\n" if time else "") + yours, spots=spots or "(none)",
                      materials=", ".join(m for m in WP.MATERIALS if not m.startswith(("glow_", "window_"))),
                      clear=CLEAR_R_M, dress=MAX_DRESSING, lights=NIGHT_LIGHTS, lightm=NIGHT_LIGHT_M,
                      inside="\n" + INSIDE.format(size=room_size(spec)[0], w=room_size(spec)[1][0],
                                                  d=room_size(spec)[1][1], h=room_size(spec)[1][2])
                      if is_inside(spec) else "",
                      fill=(DRAWN_INSIDE if concept and concept.get("shows") else "") if is_inside(spec) else
                      DRAWN.format(open=OPEN_M) if land_drawn(concept) else
                      FILL.format(far=SIDE_FAR_M, side=SIDE_LEAST, near=NEAR_M, nearn=NEAR_LEAST),
                      mood=f"The film's maker asks for this feeling in how the place is built and dressed: {mood.strip()}\n"
                      if mood.strip() else "")


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _in_solid(xy, sol, pad=0.0) -> bool:
    cx, cy, hx, hy, z0, z1, yaw = sol
    if z1 < 0.3 or z0 > 2.0:                       # (under the floor, or overhead: nothing a person walks into)
        return False
    c, s = math.cos(math.radians(-yaw)), math.sin(math.radians(-yaw))
    dx, dy = xy[0] - cx, xy[1] - cy
    lx, ly = dx * c - dy * s, dx * s + dy * c
    return abs(lx) <= hx + pad and abs(ly) <= hy + pad


def clear_of(xy, sol, pad=0.6) -> list:
    """The nearest point outside a solid's footprint (pad clear of it) to a point inside it."""
    cx, cy, hx, hy, _, _, yaw = sol
    c, s = math.cos(math.radians(-yaw)), math.sin(math.radians(-yaw))
    dx, dy = xy[0] - cx, xy[1] - cy
    lx, ly = dx * c - dy * s, dx * s + dy * c
    if hx - abs(lx) <= hy - abs(ly):
        lx = math.copysign(hx + pad, lx or 1.0)
    else:
        ly = math.copysign(hy + pad, ly or -1.0)
    return [round(cx + lx * c + ly * s, 1), round(cy - lx * s + ly * c, 1)]


STAGE_LEAST_M = 3.0      # the least a stage is each way, but for a room the place's own size makes narrower


def faults(plan, spec: dict) -> list:
    """What is wrong with a plan, in words the model can act on; [] when it can be built."""
    if not isinstance(plan, dict) or plan.get("schema") != WP.SCHEMA:
        return [f'the answer is not a JSON object with "schema": "{WP.SCHEMA}"']
    f = []
    st = plan.get("stage_m")
    if not (isinstance(st, list) and len(st) == 3 and all(_num(v) and v > 0 for v in st)):
        return ['"stage_m" must be three positive numbers [W, D, H]']
    # (the least a stage may be is never more than the room this same check asks for: a small hall's 6 by 2.8 m was
    # faulted "between 3 and 80 m each way" in every answer, and the place fell back to a build with no drawing, 12-26)
    lo = [min(STAGE_LEAST_M, v) for v in room_size(spec)[1][:2]] if is_inside(spec) else [STAGE_LEAST_M] * 2
    if not (lo[0] <= st[0] <= 80 and lo[1] <= st[1] <= 80):
        f.append(f"the stage is {st[0]:g} by {st[1]:g} m: at least {lo[0]:g} by {lo[1]:g} m, at most 80 m each way")
    parts = plan.get("parts")
    if not isinstance(parts, list) or not parts:
        return ['"parts" must list the solid things of the place']
    small = [p for p in parts if isinstance(p, dict) and p.get("kind") in DRESSING]
    tiny = [p.get("name") or "a part" for p in parts if isinstance(p, dict) and p.get("kind") == "block"
            and isinstance(p.get("size_m"), list) and len(p["size_m"]) == 3 and all(_num(v) for v in p["size_m"])
            and max(p["size_m"]) < TINY_M]
    if len(small) > MAX_DRESSING:
        f.append(f"{len(small)} dressing parts: at most {MAX_DRESSING}, the ones one would notice from across the place")
    if tiny:
        f.append(f"{len(tiny)} blocks smaller than {TINY_M} m ({', '.join(tiny[:3])}, ...): too small to be parts; "
                 "leave them out (what lies strewn on the ground is the ground's own look)")
    if len(parts) > MAX_PARTS:
        f.append(f"{len(parts)} parts: at most {MAX_PARTS}; far things as fewer, larger masses")
    names = set()
    for i, p in enumerate(parts):
        k, n = p.get("kind"), p.get("name") or f"part {i}"
        if k not in WP.KINDS:
            f.append(f'{n}: unknown kind "{k}"; the kinds are {", ".join(WP.KINDS)}')
            continue
        if k not in ("lights", "row", "garland", "wall", "fence", "stalls", "stars") + MANY and not (isinstance(p.get("at"), list) and len(p["at"]) in (2, 3) and all(_num(v) for v in p["at"])):
            f.append(f'{n}: "at" must be [x, y, z]')
        names.add(n)
        for m in (p.get(x) for x in ("material", "wall", "roof_material")):
            if m and m not in WP.MATERIALS:
                f.append(f'{n}: unknown material "{m}"')
        need = {"deck": ("size_m",), "room": ("size_m",), "stalls": ("from", "to"), "block": ("size_m",), "building": ("size_m",), "hill": ("size_m",),
                "steps": ("size_m",), "arcade": ("size_m",),
                "garland": ("from", "to"), "wall": ("from", "to"), "fence": ("from", "to"),
                "trees": ("area", "count"), "rocks": ("area", "count"), "flock": ("area", "count"),
                "hull": ("length_m", "beam_m"), "mast": ("height_m",), "pole": ("to",), "lights": ("from", "to"),
                "ship": ("length_m",), "row": ("from", "to")}.get(k, ())
        for key in need:
            v = p.get(key)
            if key == "size_m":
                want = 2 if k == "deck" else 3
                if not (isinstance(v, list) and len(v) >= want and all(_num(x) and x > 0 for x in v[:want])):
                    f.append(f'{n}: "size_m" must be {want} positive numbers')
            elif key == "area":
                if not (isinstance(v, list) and len(v) == 2 and all(isinstance(c, list) and len(c) >= 2
                                                                    and all(_num(x) for x in c[:2]) for c in v)):
                    f.append(f'{n}: "area" must be two opposite corners [[x, y], [x, y]]')
            elif key == "count":
                if not (_num(v) and 1 <= v <= 60):
                    f.append(f'{n}: "count" must be between 1 and 60')
            elif key in ("to", "from"):
                if not (isinstance(v, list) and len(v) in (2, 3) and all(_num(x) for x in v)):
                    f.append(f'{n}: "{key}" must be [x, y, z]')
            elif not (_num(v) and v > 0):
                f.append(f'{n}: "{key}" must be a positive number')
        rg = RANGES.get(k) or {}
        vals = dict(zip(("w", "d", "h"), p.get("size_m") or [])) if k in ("building", "room", "steps", "arcade") else p
        for key, (lo, hi) in rg.items():
            v = vals.get(key)
            if isinstance(v, list) and v and all(_num(x) for x in v):       # (a [least, most] of many at once)
                v = v[0] if not lo <= v[0] <= hi else v[-1]
            if _num(v) and not lo <= v <= hi:
                f.append(f"{n}: {key} {v:g} m is not a real size for a {k} ({lo:g} to {hi:g} m)")
    if f:
        return f
    try:
        built = WP.build(plan)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return [f"the plan cannot be built: {type(exc).__name__} {exc}"]
    # the stage's floor: a deck whose top is at z = 0 under the whole stage, or a ground at z = 0
    hw, hd = st[0] / 2, st[1] / 2
    floor = any(abs((g.get("z_m") or 0)) < 0.06 for g in plan.get("ground") or [])
    rooms = [p for p in parts if p["kind"] == "room"]
    if is_inside(spec) and len(rooms) != 1:
        f.append(f'the place is indoors: exactly one "room" part round the origin is its shell ({len(rooms)} written)')
    if is_inside(spec) and len(rooms) == 1 and isinstance(rooms[0].get("size_m"), list) and len(rooms[0]["size_m"]) == 3 \
            and all(_num(v) for v in rooms[0]["size_m"]):
        k, (w_, d_, _) = room_size(spec)
        if rooms[0]["size_m"][0] > w_ * ROOM_OVER or rooms[0]["size_m"][1] > d_ * ROOM_OVER:
            f.append(f'{rooms[0].get("name")}: {rooms[0]["size_m"][0]:g} by {rooms[0]["size_m"][1]:g} m is too large for a '
                     f"{k} place: about {w_:g} by {d_:g} m, and everything in it moved in to fit")
    if rooms and not is_inside(spec):
        f.append('a "room" is the shell of a place indoors: this place is in the open, build its buildings as "building"')
    for p in parts:
        if p["kind"] in ("deck", "room") and abs((list(p["at"]) + [0])[2]) < 0.06 and not (p.get("yaw_deg") or 0) % 180:
            a, sz = p["at"], p["size_m"]
            floor = floor or (a[0] - sz[0] / 2 <= -hw + 0.05 and a[0] + sz[0] / 2 >= hw - 0.05
                              and a[1] - sz[1] / 2 <= -hd + 0.05 and a[1] + sz[1] / 2 >= hd - 0.05)
    for p in parts:
        if p["kind"] == "hill":                    # (a hill's flank 30 m from the stage stood there as a wall, 11-29)
            a, sz = p["at"], p["size_m"]
            far = max(abs(a[0]) - sz[0] / 2 - hw, abs(a[1]) - sz[1] / 2 - hd)
            if far < HILL_OFF_M:
                f.append(f'{p.get("name") or "a hill"}: its edge comes within {max(far, 0):.0f} m of the stage: a hill '
                         f"is far land, its nearest edge at least {HILL_OFF_M:g} m beyond the stage; move it out or "
                         "make it smaller")
    if not floor:
        f.append("no floor under the whole stage: one deck with its top at z = 0 that covers the stage "
                 f"({st[0]:g} by {st[1]:g} m round the origin), or a ground at z_m 0")
    if not any((g.get("extent_m") or 6000) >= HORIZON_M for g in plan.get("ground") or []):
        f.append('"ground" must give what lies round everything out to the horizon (water or land)')
    cr = clear_r(plan)
    for sol in built["solids"]:
        if _in_solid([0.0, 0.0], sol, cr):
            f.append(f"a solid at [{sol[0]:g}, {sol[1]:g}] stands within {cr:g} m of the origin, where the "
                     "people stand")
    spots = plan.get("spots") or {}
    for i in spot_ids(spec):
        sp = spots.get(i)
        if not (isinstance(sp, dict) and isinstance(sp.get("at"), list) and len(sp["at"]) >= 2
                and all(_num(v) for v in sp["at"][:2])):
            f.append(f'"spots" must say where "{i}" stands: {{"at": [x, y], "facing": [dx, dy]}}')
            continue
        x, y = sp["at"][:2]
        if abs(x) > hw or abs(y) > hd:
            f.append(f'spot "{i}" at [{x:g}, {y:g}] is off the stage ({st[0]:g} by {st[1]:g} m round the origin)')
        elif (hit := next((sol for sol in built["solids"] if _in_solid([x, y], sol, 0.2)), None)):
            # (told only "is inside a solid", the same spot came back three times: said with the solid it is in
            # and the nearest free point)
            to = clear_of([x, y], hit)
            f.append(f'spot "{i}" at [{x:g}, {y:g}] is inside the solid whose middle is at [{hit[0]:g}, {hit[1]:g}]: '
                     f'a spot is where a thing of its own stands, beside what you build, never in it. Put it at '
                     f'about [{to[0]:g}, {to[1]:g}], or build no part there if the part is that same thing')
    f += spots_apart(spots, spot_ids(spec), clear_r(plan), (hw, hd))
    return f


SPOTS_APART_M = 0.6        # two things' spots nearer than this stand one in the other


def spots_apart(spots: dict, ids, cr: float, half=None) -> list:
    """Spots that stand things in one another or in the people's middle, each said with the nearest free point (on
    the stage, out of the middle, clear of the spots before it): what the writer does not mend is moved there
    (without_faulty). A ship's deck had all twelve of its things (two masts, a capstan, a hatch, a barrel, coils of
    rope, lanterns) at [0, 0], and they were built there, one in the other, a great lump where the people stand;
    told without a point, three were still on one spot after three asks and the whole plan was lost (12-14)."""
    f, seen = [], []
    hw, hd = half or (1e9, 1e9)

    def free(x, y):
        return (math.hypot(x, y) >= cr and abs(x) <= hw - SPOT_IN_M and abs(y) <= hd - SPOT_IN_M
                and all(math.hypot(x - a, y - b) >= SPOTS_APART_M for _, (a, b) in seen))

    def nearest_free(x, y):
        r0 = math.hypot(x, y)
        a0 = math.atan2(y, x) if r0 > 0.05 else math.pi / 2           # (at the very middle: toward the back first)
        for k in range(1, 40):
            r = k * SPOTS_APART_M
            for j in range(16):
                a = a0 + (j // 2 + 1) * (math.pi / 8) * (1 if j % 2 else -1) if j else a0
                cx, cy = (x + r * math.cos(a), y + r * math.sin(a)) if r0 >= cr else \
                    ((cr + r - SPOTS_APART_M + 0.1) * math.cos(a), (cr + r - SPOTS_APART_M + 0.1) * math.sin(a))
                if free(cx, cy):
                    return round(cx, 2), round(cy, 2)
        return None

    for i in ids:
        sp = spots.get(i)
        if not (isinstance(sp, dict) and isinstance(sp.get("at"), list) and len(sp["at"]) >= 2
                and all(_num(v) for v in sp["at"][:2])):
            continue
        x, y = float(sp["at"][0]), float(sp["at"][1])
        mid = math.hypot(x, y) < cr
        same = [j for j, (a, b) in seen if math.hypot(x - a, y - b) < SPOTS_APART_M]
        to = nearest_free(x, y) if (mid or same) else None
        put = f" Put it at about [{to[0]:g}, {to[1]:g}]" if to else ""
        if mid:
            f.append(f'spot "{i}" at [{x:g}, {y:g}] is in the people\'s middle (within {cr:g} m of the origin): each '
                     f'thing stands where it stands in the place, round the people, not where they stand.{put}')
        elif same:
            f.append(f'spot "{i}" at [{x:g}, {y:g}] is where spot "{same[0]}" is: every thing has a spot of its own, '
                     f'at least {SPOTS_APART_M:g} m from any other.{put}')
        seen.append((i, to if to else (x, y)))
    return f


def _where(p: dict):
    """The point a part is counted at: its "at", else the middle of its line or area."""
    for a, b in (("from", "to"),):
        if isinstance(p.get(a), list) and isinstance(p.get(b), list):
            return [(p[a][0] + p[b][0]) / 2, (p[a][1] + p[b][1]) / 2]
    if isinstance(p.get("area"), list):
        return [(p["area"][0][0] + p["area"][1][0]) / 2, (p["area"][0][1] + p["area"][1][1]) / 2]
    return list(p["at"])[:2] if isinstance(p.get("at"), list) else None


def _lit(p: dict) -> bool:
    k = p.get("kind")
    if k in ("lamp", "lantern", "fire", "lights"):
        return True
    if k in ("row", "town"):
        return (p.get("lit", 0.4) or 0) > 0
    win = p.get("windows") or {}
    return k == "building" and bool(win.get("rows") and win.get("cols") and (win.get("lit", 0.5) or 0) > 0)


def thin(plan: dict, drawn: bool = False) -> list:
    """Where a plan that can be built stands bare, in words the model can act on; [] for a full world. `drawn`:
    its land is laid from its sheet, so no side of it is bare and nothing is asked for to fill it."""
    st, out = plan["stage_m"], []
    hw, hd = st[0] / 2, st[1] / 2
    per, near, lights = {n: 0 for n, _ in SIDES}, 0, 0
    for p in plan.get("parts") or []:
        if p.get("kind") in FAR_KINDS:
            continue
        if p.get("kind") in MANY:          # many at once: each where it is built
            one = WP.build({"schema": WP.SCHEMA, "parts": [p], "spots": plan.get("spots")})
            pts = [s[:2] for s in one["solids"]]
        else:
            pts = [w] if (w := _where(p)) else []
        for w in pts:
            off = max(abs(w[0]) - hw, abs(w[1]) - hd)             # how far beyond the stage's edge
            if off <= NEAR_M:
                near += 1
            if _lit(p) and off <= NIGHT_LIGHT_M:
                lights += 1
            if off <= SIDE_FAR_M and math.hypot(*w) >= SIDE_NEAR_M and p.get("kind") not in DRESSING:
                a = math.degrees(math.atan2(w[1], w[0])) % 360
                per[min(SIDES, key=lambda s: min(abs(a - s[1]), 360 - abs(a - s[1])))[0]] += 1
    bare = [] if drawn else [n for n, _ in SIDES if per[n] < SIDE_LEAST]
    if bare:
        out.append(f"the world stands bare to the {', '.join(bare)}: from the stage's rim out to {SIDE_FAR_M:g} m "
                   f"beyond it at least {SIDE_LEAST} things stand on every side (buildings, a row, walls, fences, trees, rocks, "
                   "tents, stacks, a flock: what that country and that story would have there); add them there and "
                   "keep everything you already have")
    if near < NEAR_LEAST and not drawn:
        out.append(f"only {near} thing(s) stand by the people: within {NEAR_M:g} m of the stage's edge at least "
                   f"{NEAR_LEAST}, the dressing among them; add them and keep everything you already have")
    if plan.get("night") and lights < NIGHT_LIGHTS:
        out.append(f"it is night and only {lights} light(s) burn within {NIGHT_LIGHT_M:g} m of the stage: at least "
                   f"{NIGHT_LIGHTS} (lamps, lanterns, a fire, strings of lights, lit windows)")
    return out


# a material word the table does not hold, as the nearest it does (a plan is never lost to the name of a surface)
LIKE = {"rock": "stone", "rocks": "stone", "marble": "stone", "concrete": "stone", "cobble": "stone",
        "clay": "tile", "terracotta": "tile", "pottery": "tile", "ceramic": "tile",
        "wood": "timber", "wooden": "timber", "oak": "timber", "pine": "timber", "bark": "timber",
        "straw": "thatch", "hay": "thatch", "reed": "thatch", "reeds": "thatch",
        "cloth": "canvas", "linen": "canvas", "fabric": "canvas", "hide": "canvas", "leather": "canvas",
        "metal": "iron", "steel": "iron", "bronze": "iron", "copper": "iron",
        "dirt": "earth", "soil": "earth", "mud": "earth", "gravel": "earth", "dust": "earth",
        "leaves": "greenery", "foliage": "greenery", "moss": "greenery", "ivy": "greenery",
        "adobe": "plaster", "mudbrick": "plaster", "stucco": "plaster", "lime": "plaster",
        "hemp": "rope", "fleece": "wool", "ice": "snow", "turf": "grass", "lawn": "grass"}


def _usual_size(name) -> list | None:
    """The usual size (w, d, h) of the furniture a part's name says (places/piece_kinds.json, the longest of its
    names found in the part's), or None."""
    try:
        kinds = json.loads((HERE.parent / "places" / "piece_kinds.json").read_text())["kinds"]
    except (OSError, ValueError, KeyError):
        return None
    words = " " + " ".join(re.findall(r"[a-z]+", str(name or "").lower())) + " "
    best = max(((len(n), kv.get("size_m")) for kk, kv in kinds.items()
                for n in {kk.replace("_", " ")} | {str(x).lower() for x in kv.get("synonyms") or []}
                if f" {n} " in words and isinstance(kv.get("size_m"), list) and len(kv["size_m"]) == 3), default=None)
    return [float(v) for v in best[1]] if best else None


def bed_nouns(spec: dict) -> set:
    """The words of the pieces someone in the story lies in (the manger the baby is laid in): the piece's kind and
    the last word of its look's first clause ("manger, a rectangular wooden feeding trough..." -> manger)."""
    s = spec.get("sheet", spec)
    lying = set(s.get("_lying_phrases") or [])
    out = set()
    for p in s.get("pieces") or []:
        if not (isinstance(p, dict) and lying & set(p.get("phrases") or [])):
            continue
        if p.get("kind") and p["kind"] not in ("work_piece", "landmark"):
            out.add(str(p["kind"]).lower())
        # (each of its look's first two clauses names it: "manger, a rectangular wooden feeding trough for
        # livestock" is a manger and a trough; the plan built a "wooden trough" beside it, 12-12)
        for cl in re.split(r"[,;:(]", str(p.get("look") or ""))[:2]:
            head = re.split(r"\b(?:for|of|with|in|on|from|that|which|where)\b", cl.strip().lower())[0].split()
            if head and head[-1] not in ("a", "an", "the"):
                out.add(head[-1].rstrip("."))
    return out


SURFACE_WORDS = re.compile(r"\b(walls?|floors?|ceilings?|roofs?|ground|timbers?|beams?|plaster|stones?work)\b", re.I)


# (a surface named only as where a thing stands, "against the right wall", tells of the thing, not the wall)
SURFACE_AT = re.compile(r"\b(?:against|near|beside|by|along|on|onto|of|from|to|toward|across|under|over|in)\s+the\s+"
                        r"(?:[a-z-]+\s+){0,2}(?:walls?|floors?|ceilings?|roofs?|ground|timbers?|beams?)\b", re.I)


SUBJECT_WORDS = 4


def finish_words(said: str, inside: bool) -> str:
    """How the place is finished, in its drawing's own words: indoors, the last two of its sentences that tell its
    walls, floor or ceiling (its last two sentences were taken as they came, and the stable's were "A small clay
    manger ... near the right wall" and its walls': every key of the stable was told of a manger by the right wall,
    and drew one there beside the story's own, three mangers in a room, the baby in one, 12-12). Outdoors its last."""
    ss = [x for x in re.split(r"(?<=[.!?])\s+", said.strip()) if x]
    if not inside:
        return " ".join(ss[-1:])[:400]
    def tells(x: str) -> bool:
        # (its subject a surface: one named, not as where a thing stands, within its first words; a sentence that
        # ends "... covers the central floor" or "... lines both side walls" tells of the rug or the tables)
        head = " ".join(SURFACE_AT.sub(" ", x).split()[:SUBJECT_WORDS])
        return bool(SURFACE_WORDS.search(head))
    return " ".join([x for x in ss if tells(x)][-2:])[:400]


def not_twice(plan, spec: dict) -> list:
    """The parts that build again a piece someone lies in, left out: the stable's world plan added two "wooden manger
    trough" blocks beside the story's own manger, and the baby lay in one of three mangers, the other two drawn
    empty in every shot that saw them (12-11). Returns the names left out."""
    nouns = bed_nouns(spec)
    if not (nouns and isinstance(plan, dict) and isinstance(plan.get("parts"), list)):
        return []
    twice = lambda q: isinstance(q, dict) and bool(nouns & set(re.findall(r"[a-z]+", str(q.get("name") or "").lower())))  # noqa: E731
    gone = [q.get("name") for q in plan["parts"] if twice(q)]
    plan["parts"] = [q for q in plan["parts"] if not twice(q)]
    return gone


def bed_drawn_once(drawn: list, spec: dict, boxes: dict) -> list:
    """The things of a room's drawing that are what someone lies in, made one: the story's own bed (the piece a lying
    phrase is at) is the first of them, by its box, when no drawn thing is it yet; the rest are left out. The
    stable's drawing showed two "wooden trough"s that no piece was found to be, each built as a thing of its own
    beside the story's manger, and the keys drew three mangers, the baby in one (12-12). Returns the names left
    out; `drawn` and `boxes` are changed in place."""
    nouns = bed_nouns(spec)
    s = spec.get("sheet", spec)
    lying = set(s.get("_lying_phrases") or [])
    bed = next((p["id"] for p in s.get("pieces") or [] if isinstance(p, dict) and lying & set(p.get("phrases") or [])),
               None)
    if not (nouns and bed and isinstance(drawn, list)):
        return []
    import concept as CO
    hits = [t for t in drawn if isinstance(t, dict) and not t.get("of") and CO.thing_heads(t.get("name")) & nouns]
    if not hits:
        return []
    if not any(isinstance(t, dict) and t.get("of") == bed for t in drawn):
        hits[0]["of"] = bed
        if hits[0].get("box"):
            boxes[bed] = hits[0]["box"]
        hits = hits[1:]
    drop = {id(t) for t in hits}
    drawn[:] = [t for t in drawn if id(t) not in drop]
    return [t.get("name") for t in hits]


def mend(plan):
    """A plan's unknown material names made known ones: the table's own word in the name, else the nearest (LIKE),
    else the part's own default. Returns what was changed, for the log."""
    did = []
    if not isinstance(plan, dict):
        return did
    # a block written by its middle (its "at" half its own height up) stands on the ground: it hung in the air
    for p in plan.get("parts") or []:
        if (isinstance(p, dict) and p.get("kind") == "block" and isinstance(p.get("at"), list) and len(p["at"]) == 3
                and isinstance(p.get("size_m"), list) and len(p["size_m"]) == 3 and all(_num(v) for v in p["at"] + p["size_m"])
                and p["size_m"][2] > 0 and abs(p["at"][2] - p["size_m"][2] / 2) < 0.02 * max(1.0, p["size_m"][2])
                and p["at"][2] > 0.1):
            p["at"] = [p["at"][0], p["at"][1], 0]
            did.append(f'{p.get("name")}: written by its middle, stood on the ground')
    # a part written without a name is named by its kind (the build knows parts by their names)
    for i, p in enumerate(plan.get("parts") or []):
        if isinstance(p, dict) and not str(p.get("name") or "").strip():
            p["name"] = f'{p.get("kind") or "part"} {i + 1}'
            did.append(f'part {i + 1}: no name, named {p["name"]}')
    # a block with a side written as 0 (or left out) takes that side from the usual size of the thing its name says:
    # the sitting room's desk, sofa and armchair came back three times as [w, d, 0] and the whole room was built from
    # an older picture instead (12-10)
    for p in plan.get("parts") or []:
        sz = p.get("size_m") if isinstance(p, dict) else None
        if not (isinstance(p, dict) and p.get("kind") == "block" and isinstance(sz, list) and len(sz) <= 3
                and all(_num(v) for v in sz) and (len(sz) < 3 or any(float(v) <= 0 for v in sz))):
            continue
        usual = _usual_size(p.get("name"))
        if usual:
            p["size_m"] = [float(sz[i]) if i < len(sz) and float(sz[i]) > 0 else float(usual[i]) for i in range(3)]
            did.append(f'{str(p.get("name"))[:40]}: a side written as 0 or left out, from its usual size {usual}')
    # a "lamp" is a post with a lit head: one written lower than a post stands is a small lamp set down, a lantern
    for p in plan.get("parts") or []:
        if isinstance(p, dict) and p.get("kind") == "lamp" and _num(p.get("height_m")) \
                and p["height_m"] < RANGES["lamp"]["height_m"][0]:
            p["kind"] = "lantern"
            p.pop("height_m")
            did.append(f'{p.get("name")}: a lamp lower than a post, set down as a lantern')
    # a block too small to be a part of a world is left out (asked about, it cost a whole answer)
    tiny = [p for p in plan.get("parts") or [] if isinstance(p, dict) and p.get("kind") == "block"
            and isinstance(p.get("size_m"), list) and len(p["size_m"]) == 3 and all(_num(v) for v in p["size_m"])
            and max(p["size_m"]) < TINY_M]
    if tiny:
        plan["parts"] = [p for p in plan["parts"] if not any(p is t for t in tiny)]
        did.append(f"{len(tiny)} block(s) smaller than {TINY_M} m left out")
    # one small thing written many times over (a field of sheaves in rows) is the ground's look, not parts: the
    # first SAME_MOST of a kind and name stay, spread through the rest
    seen = {}
    for i, p in enumerate(plan.get("parts") or []):
        if isinstance(p, dict) and p.get("kind") in ONE_BY_ONE:
            seen.setdefault((p.get("kind"), re.sub(r"[\s_#-]*\d+$", "", str(p.get("name")))), []).append(i)
    drop = set()
    for (k, n), ix in seen.items():
        if len(ix) > SAME_MOST:
            keep = {ix[int(j * len(ix) / SAME_MOST)] for j in range(SAME_MOST)}
            drop |= set(ix) - keep
            did.append(f"{n}: {len(ix)} of them, {SAME_MOST} kept")
    if drop:
        plan["parts"] = [p for i, p in enumerate(plan["parts"]) if i not in drop]
    # ... and under names that change each time (a post "back far left 7"): no more than KIND_MOST of a kind
    by_kind = {}
    for i, p in enumerate(plan.get("parts") or []):
        if isinstance(p, dict) and p.get("kind") in ONE_BY_ONE + ("pole", "block"):
            by_kind.setdefault(p["kind"], []).append(i)
    over = set()
    for k, ix in by_kind.items():
        if len(ix) > KIND_MOST:
            over |= set(ix[KIND_MOST:])
            did.append(f"{k}: {len(ix)} of them, the first {KIND_MOST} kept")
    if over:
        plan["parts"] = [p for i, p in enumerate(plan["parts"]) if i not in over]
    for p, keys, drop in ([(q, ("material", "wall", "roof_material"), True) for q in plan.get("parts") or []]
                          + [(q, ("material",), False) for q in plan.get("ground") or []]):
        if not isinstance(p, dict):
            continue
        for k in keys:
            m = p.get(k)
            if not m or not isinstance(m, str) or m in WP.MATERIALS:
                continue
            ws = re.findall(r"[a-z]+", m.lower())
            to = (m.lower().replace(" ", "_") if m.lower().replace(" ", "_") in WP.MATERIALS else None) \
                or next((w for w in ws if w in WP.MATERIALS), None) or next((LIKE[w] for w in ws if w in LIKE), None)
            if to:
                p[k] = to
            elif drop:
                del p[k]
            else:
                continue
            did.append(f'{p.get("name")}: "{m}" -> {to or "its own"}')
    did += near_sizes(plan)
    return did


SIZE_NEAR = 2.0            # a size no further than this many times outside its kind's range is taken as its nearest end


def near_sizes(plan) -> list:
    """A size a little outside what is real for its kind (RANGES) is that range's nearest end, and nothing is asked:
    two coils of rope written 0.35 m high (a stack is 0.4 m and up) were asked about, the two answers that followed
    were each worse, and a ship's deck lost its whole world to them and was built from its picture, a ship's model
    standing on a slab (12-26). A size further out (SIZE_NEAR) is still a fault: the writer mistook the thing."""
    did = []
    for p in plan.get("parts") or []:
        if not isinstance(p, dict) or p.get("kind") in ("building", "room"):
            continue
        for key, (lo, hi) in (RANGES.get(p.get("kind")) or {}).items():
            v = p.get(key)
            vs = v if isinstance(v, list) else [v]
            if not vs or not all(_num(x) for x in vs):
                continue
            new = [lo if lo / SIZE_NEAR <= x < lo else hi if hi < x <= hi * SIZE_NEAR else x for x in vs]
            if new != vs:
                p[key] = new if isinstance(v, list) else new[0]
                did.append(f'{p.get("name")}: {key} {v} a little outside a {p.get("kind")}\'s, taken as {p[key]}')
    return did


def without_faulty(plan, fl, spec):
    """The plan without the parts its faults are about, when that leaves one that can be built; else None. A part
    is known by its name at the fault's head, or by a solid of its own where the fault says one stands (several
    parts may share a name: only the one that stands there goes). A spot inside a solid loses that solid's part
    (it is most often the spot's own thing, built twice); a spot still not free is moved to where it is."""
    parts = [p for p in plan.get("parts") or [] if isinstance(p, dict)]
    where = {}                                   # each part's own solids' middles (a cart's is not its "at")

    def solids_of(i):
        if i not in where:
            p = parts[i]
            try:
                # (with the posts its hung things are stood on: a lantern's post in the people's middle is the
                # lantern's, and without it no part was found to blame and the whole plan was lost, 12-26)
                where[i] = [list(q) for q in WP.build({"schema": WP.SCHEMA, "parts": [p], "spots": plan.get("spots"),
                                                       "posts": plan.get("posts")})["solids"]]
            except Exception:                    # noqa: BLE001  (a part that cannot be built alone: by its "at")
                # (only then: a hull builds no solid a person walks into; known by its "at", at the origin under
                # the deck, it was blamed for a garland's post there and the ship went, 12-26)
                where[i] = []
                if isinstance(p.get("at"), list) and len(p["at"]) >= 2 and _num(p["at"][0]) and _num(p["at"][1]):
                    where[i].append(p["at"][:2])
            for k in ("from", "to"):         # (the post a hung thing is stood on is that thing's: its ends)
                if p.get("kind") in ("garland", "lights") and isinstance(p.get(k), list) and len(p[k]) >= 2 \
                        and _num(p[k][0]) and _num(p[k][1]):
                    where[i].append(p[k][:2])
        return where[i]

    def of(x):
        m = re.search(r"(?:^a solid at|the solid whose middle is at) \[(-?[\d.]+), (-?[\d.]+)\]", x)
        if m:                               # (never the room itself: a spot by its wall is moved, the room stays)
            # (... nor the deck that is its floor: without it there is "no floor under the whole stage")
            return [i for i in range(len(parts)) if parts[i].get("kind") not in ("room", "deck")
                    and any(abs(q[0] - float(m.group(1))) < 0.01 and abs(q[1] - float(m.group(2))) < 0.01
                            # (in the people's middle: the solid that stands there, not one under the floor with
                            # the same middle; a hull was blamed for a garland's post and the ship went, 12-26)
                            and (len(q) < 6 or not x.startswith("a solid at") or _in_solid([0.0, 0.0], q, cr_))
                            for q in solids_of(i))]
        return [i for i, p in enumerate(parts) if x.startswith(str(p.get("name")) + ": ")]
    cr_ = clear_r(plan)
    bad, less = set(), plan
    for _ in range(6):                          # (a fault of the solids shows only once the parts' own are gone)
        if not fl:
            break
        hit = [of(x) for x in fl]
        if not all(hit):
            # what is left may be a spot off its place with no part to blame: moved to where the fault says
            moved = False
            for x, h in zip(fl, hit):
                m = None if h else re.match(r'spot "([^"]+)" at .* Put it at about \[(-?[\d.]+), (-?[\d.]+)\]', x)
                sp = (less.get("spots") or {}).get(m.group(1)) if m else None
                if isinstance(sp, dict):
                    less = dict(less, spots=dict(less["spots"], **{m.group(1): dict(sp, at=[float(m.group(2)), float(m.group(3))])}))
                    moved = True
                elif not h:
                    return None
            if not moved:
                return None
        bad |= {i for h in hit for i in h}
        less = dict(less, parts=[p for i, p in enumerate(parts) if i not in bad])
        if not less["parts"]:
            return None
        fl = faults(less, spec)
    else:
        return None
    return less if less is not plan else None


OPEN_ONLY = ("stars", "hill", "town", "trees", "flock")      # the kinds a place indoors has none of
SHELL_COVERS = 0.6         # a slab over this share of a room's floor is its floor or roof written again
SHELL_ALONG = 0.7          # a part this long along one of its walls, by that wall, is the wall written again


def mend_inside(plan) -> list:
    """A place indoors: the parts that are its room's own shell written a second time (a wall as a block, the
    roof as a slab) are left out: the "room" builds them, and a slab over the stage shades it. -> what went."""
    did = []
    rooms = [p for p in plan.get("parts") or [] if isinstance(p, dict) and p.get("kind") == "room"]
    if len(rooms) != 1 or not isinstance(rooms[0].get("size_m"), list) or len(rooms[0]["size_m"]) != 3:
        return did
    w, d, h = [float(v) for v in rooms[0]["size_m"]]
    sky = [p for p in plan["parts"] if isinstance(p, dict) and p.get("kind") in OPEN_ONLY]
    if sky:                                 # (what belongs to the open: no sky or far land stands in a room)
        plan["parts"] = [p for p in plan["parts"] if not any(p is q for q in sky)]
        did += [str(p.get("name")) for p in sky]
    keep = []
    for p in plan["parts"]:
        sz, at = (p.get("size_m"), p.get("at")) if isinstance(p, dict) else (None, None)
        if isinstance(p, dict) and p.get("kind") == "wall" and isinstance(p.get("from"), list) and isinstance(p.get("to"), list):
            a, b = p["from"], p["to"]
            if all(_num(v) for v in list(a[:2]) + list(b[:2])):
                sz, at = [abs(b[0] - a[0]), abs(b[1] - a[1]), 1.0], [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
        if (isinstance(p, dict) and p.get("kind") in ("block", "deck", "wall") and isinstance(sz, list) and len(sz) >= 2
                and isinstance(at, list) and len(at) >= 2 and all(_num(v) for v in list(sz[:2]) + list(at[:2]))):
            slab = sz[0] >= SHELL_COVERS * w and sz[1] >= SHELL_COVERS * d
            by_ns = sz[0] >= SHELL_ALONG * w and abs(abs(at[1]) - d / 2) < 0.6
            by_ew = sz[1] >= SHELL_ALONG * d and abs(abs(at[0]) - w / 2) < 0.6
            if slab or by_ns or by_ew:
                did.append(str(p.get("name")))
                continue
        keep.append(p)
    plan["parts"] = keep
    return did


CLEAR_SHARE = 0.2          # of a small stage's narrower side: the middle kept clear on a stage too small for CLEAR_R_M
SETTLE_STEP_M = 0.2        # a thing in the people's middle is moved out by steps of this ...
SETTLE_MOST_M = 3.0        # ... no farther than this
SPOT_IN_M = 0.3            # a spot written off the stage stands this far inside its edge
STANDS_ALONE = ("block", "stack", "sheaf", "beast", "barrel", "bench", "table", "jars", "cart", "rock", "tree", "fire",
                "tent", "lamp", "building", "ship", "hull", "mast", "steps", "arcade")     # the kinds that stand at one "at" and can be moved
# as they are (a ship: its rail 0.1 m inside the people's middle, it was asked about three times and then left out,
# and a harbour stood with no ship and no sea, 12-13)


def clear_r(plan) -> float:
    """How far round the origin nothing solid stands: CLEAR_R_M, less on a stage too small for it."""
    st = plan.get("stage_m") if isinstance(plan, dict) else None
    if isinstance(st, list) and len(st) >= 2 and all(_num(v) for v in st[:2]):
        return round(min(CLEAR_R_M, CLEAR_SHARE * min(st[0], st[1])), 2)
    return CLEAR_R_M


def settle(plan, spec: dict | None = None) -> list:
    """Where a plan's numbers are a little off, code places the thing instead of asking again: a thing standing in
    the people's middle is moved straight out from the origin until it is clear of it (never off the stage), and a
    spot written off the stage is stood just inside its edge. (Asked again, a small room's plan came back the same
    three times and the whole world was lost to things a step too near the middle, 11-30.) -> what was moved."""
    did = []
    st = plan.get("stage_m") if isinstance(plan, dict) else None
    if not (isinstance(st, list) and len(st) >= 2 and all(_num(v) for v in st[:2])):
        return did
    fl_ = floor_stage(plan)
    if fl_:
        st = plan["stage_m"]
        did.append(fl_)
    hw, hd, cr = st[0] / 2, st[1] / 2, clear_r(plan)
    if spec is not None and isinstance(plan.get("spots", {}), dict):
        # a named thing the plan gave no spot stands where code puts it: along the back of the stage, clear of
        # what is built (asked again for want of one spot, a whole plan was written anew)
        missing = [i for i in spot_ids(spec) if not (isinstance((plan.get("spots") or {}).get(i), dict)
                                                    and isinstance(plan["spots"][i].get("at"), list))]
        if missing:
            try:
                sol = WP.build(plan)["solids"]
            except Exception:              # noqa: BLE001  (a plan that cannot be built says so itself)
                sol = None
            for n, i in enumerate(missing):
                if sol is None:
                    break
                x = (n + 1) / (len(missing) + 1) * 2 * (hw - SPOT_IN_M) - (hw - SPOT_IN_M)
                at = [round(x, 2), round(hd * 0.55, 2)]
                for _ in range(6):         # (out of whatever solid it falls in, a few times)
                    hit = next((q for q in sol if _in_solid(at, q, 0.3)), None)
                    if hit is None:
                        break
                    at = clear_of(at, hit)
                at = [max(-hw + SPOT_IN_M, min(hw - SPOT_IN_M, at[0])), max(-hd + SPOT_IN_M, min(hd - SPOT_IN_M, at[1]))]
                plan.setdefault("spots", {})[i] = {"at": [round(at[0], 2), round(at[1], 2)], "facing": [0, -1]}
                did.append(f"spot {i}: the plan gave none; stood at {plan['spots'][i]['at']}")
    for i, sp in (plan.get("spots") or {}).items():
        if isinstance(sp, dict) and isinstance(sp.get("at"), list) and len(sp["at"]) >= 2 and all(_num(v) for v in sp["at"][:2]):
            x, y = sp["at"][:2]
            nx, ny = max(-hw + SPOT_IN_M, min(hw - SPOT_IN_M, x)), max(-hd + SPOT_IN_M, min(hd - SPOT_IN_M, y))
            if (nx, ny) != (x, y):
                sp["at"] = [round(nx, 2), round(ny, 2)] + list(sp["at"][2:])
                did.append(f"spot {i}: stood on the stage")
    for p in plan.get("parts") or []:
        if not (isinstance(p, dict) and p.get("kind") in STANDS_ALONE and isinstance(p.get("at"), list)
                and len(p["at"]) >= 2 and all(_num(v) for v in p["at"][:2])):
            continue

        def in_middle(q):
            try:
                sol = WP.build({"schema": WP.SCHEMA, "parts": [q]})["solids"]
            except Exception:              # noqa: BLE001  (a part that cannot be built is its own fault, said elsewhere)
                return False
            return any(_in_solid([0.0, 0.0], s, cr) for s in sol)
        if not in_middle(p):
            continue
        x, y = p["at"][:2]
        r = math.hypot(x, y)
        ux, uy = (x / r, y / r) if r > 0.05 else (0.0, 1.0)         # (at the very middle: to the back)
        k, q = 0.0, p
        while k < SETTLE_MOST_M:
            k += SETTLE_STEP_M
            q = dict(p, at=[round(x + ux * k, 2), round(y + uy * k, 2)] + list(p["at"][2:]))
            if not in_middle(q):
                break
        if not in_middle(q) and abs(q["at"][0]) <= hw + 0.01 and abs(q["at"][1]) <= hd + 0.01:
            rode = ride_with(plan, p, [x, y], q["at"][:2])
            p["at"] = q["at"]
            did.append(f'{p.get("name")}: moved out of the people\'s middle'
                       + (f" (with what is on it: {', '.join(rode)})" if rode else ""))
    return did


RIDE_M = 0.05              # a thing written this near a part's own point, in plan, is on that part
FLOOR_LEAST_M = 4.0        # a deck narrower than this is no stage's whole floor


def ride_with(plan, part, was, now) -> list:
    """What is written at a part's own point goes with it when the part is moved (settle): the garland wound up a
    mast, the wreath and the lantern hung on it. A deck's mast was moved out of the people's middle and its garland
    stayed, hung on a post of its own where the people stand; asked about, the plan came back worse (12-26).
    Things that stand alone are moved in their own turn. -> the names moved."""
    dx, dy = now[0] - was[0], now[1] - was[1]
    rode = []

    def on(v):
        return (isinstance(v, list) and len(v) >= 2 and all(_num(c) for c in v[:2])
                and math.hypot(v[0] - was[0], v[1] - was[1]) <= RIDE_M)
    for o in plan.get("parts") or []:
        if not isinstance(o, dict) or o is part or o.get("kind") in STANDS_ALONE:
            continue
        hit = False
        for k in ("at", "from", "to"):
            if on(o.get(k)):
                o[k] = [round(o[k][0] + dx, 2), round(o[k][1] + dy, 2)] + list(o[k][2:])
                hit = True
        if hit:
            rode.append(str(o.get("name")))
    return rode


def floor_stage(plan) -> str | None:
    """A place whose only floor is one deck round the origin, smaller than its stage (the open deck of a ship, with
    the sea round it): the stage is that deck, as far as it reaches. Written 13 by 11 m on a 14 m stage, the deck was
    "no floor under the whole stage", and its world was lost (12-26). -> what was done, or None."""
    st = plan.get("stage_m")
    if any(abs(g.get("z_m") or 0) < 0.06 for g in plan.get("ground") or [] if isinstance(g, dict)):
        return None
    decks = [p for p in plan.get("parts") or [] if isinstance(p, dict) and p.get("kind") == "deck"
             and isinstance(p.get("at"), list) and len(p["at"]) >= 2 and all(_num(v) for v in p["at"])
             and isinstance(p.get("size_m"), list) and len(p["size_m"]) >= 2 and all(_num(v) for v in p["size_m"][:2])
             and abs((list(p["at"]) + [0])[2]) < 0.06 and not (p.get("yaw_deg") or 0) % 180
             and abs(p["at"][0]) < 0.01 and abs(p["at"][1]) < 0.01]
    if len(decks) != 1:
        return None
    w, d = [float(v) for v in decks[0]["size_m"][:2]]
    if min(w, d) < FLOOR_LEAST_M or (w >= st[0] - 0.1 and d >= st[1] - 0.1):
        return None
    new = [round(min(float(st[0]), w), 2), round(min(float(st[1]), d), 2)] + list(st[2:])
    plan["stage_m"] = new
    return f'the stage is its one floor, the deck "{decks[0].get("name")}": {new[0]:g} by {new[1]:g} m'


def parse(txt: str):
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except ValueError:
        return None


def parse_cut(txt: str):
    """A plan whose answer ran on until it was cut off, as far as it was written whole: its head (stage, ground)
    and every part that was closed before the cut. None when not even that is there. (A writer that fell to
    listing one small thing a hundred times over was cut off three times running and the place lost its world;
    the plan it had written before the list began was a good one, 11-30.)"""
    i = txt.find('"parts"')
    j = txt.find("[", i) if i >= 0 else -1
    if j < 0:
        return None
    head = re.sub(r",\s*$", "", txt[txt.find("{"):i].rstrip())
    try:
        plan = json.loads(head + "}")
    except ValueError:
        return None
    parts, depth, start = [], 0, None
    for k in range(j + 1, len(txt)):
        c = txt[k]
        if c == "{":
            if depth == 0:
                start = k
            depth += 1
        elif c == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    parts.append(json.loads(txt[start:k + 1]))
                except ValueError:
                    pass
                start = None
        elif c == "]" and depth == 0:
            break
    if not parts:
        return None
    plan["parts"] = parts
    plan.setdefault("spots", {})
    plan["_cut"] = True
    return plan


VARY = {"temperature": 0.5, "frequency_penalty": 0.4, "repeat_penalty": 1.15}   # asked again after a runaway list


def inputs_key(spec: dict, concept: dict | None, time: str, mood: str = "", period: str = "") -> str:
    """What a place's plan is written FROM (its spec, its drawing read, its hour, mood and period), not the words
    it is asked in: a cached answer is kept while these are the same and it passes every check of today
    (12-03 user: "make it smarter so it doesn't remake things unless there's something new"; a reworded prompt
    asked every place's plan again). WORLD_ASK_REV is raised by hand when a change must reach the plans made."""
    s = spec.get("sheet", spec)
    mine = {k: v for k, v in s.items() if not str(k).startswith("_")}
    # (where the sheet shows its surfaces bare is for the finish, cut after the plan: no new plan for it)
    # (nor is its drawing's measure, world_drawn.py: a plan made before is kept and set right by the measure, its
    # parts moved to where the drawing has them and held to its open view; asked for anew, a harbour liked as it
    # stood came back with two small boats for its three ships, whatever the measure said, 12-27)
    # (... but a plan written from a measure holds that measure's numbers, and a way of measuring found wrong is in
    # every plan written from it: a portico's columns, measured 17 m wide with the wall behind them, stayed 17 m
    # blocks in its kept plan when they measured 0.4 m, 12-28. How the drawing was measured is part of what the
    # plan is written from; the measure's own numbers, which differ a little each time, are not)
    how = (concept.get("measured") or {}).get("rev") if isinstance(concept, dict) else None
    concept = {k: v for k, v in concept.items() if k not in ("bare", "measured")} if isinstance(concept, dict) else concept
    return hashlib.sha256(json.dumps([WORLD_ASK_REV, mine, concept, time, mood, period] + ([f"measured {how}"] if how else []),
                                     sort_keys=True, default=str).encode()).hexdigest()[:24]


WORLD_ASK_REV = 1


def ask_key(vary: bool, inputs: str, follow: str = "") -> str:
    """The cache's name for the answer to what a plan is written from (inputs_key) and a re-ask's fault list."""
    return hashlib.sha256(f"world/in/1\n{SEED}\n{inputs}\n{follow}{'|vary' if vary else ''}".encode()).hexdigest()[:24]


def keep_cut(cache: Path | None, txt: str, vary: bool, inputs: str, follow: str = "") -> None:
    """An answer that ran on and was cut off, kept as the place's answer once the plan in it was taken: the place
    built again is given it again, without the minutes its writer took to run on."""
    if cache and inputs:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{ask_key(vary, inputs, follow)}.txt").write_text(txt)


def ask(url: str, text: str, cache: Path | None, vary: bool = False, inputs: str = "", follow: str = "") -> str:
    """The model's answer to *text*, cached. With `inputs` (inputs_key) the cache is by what the plan is written
    from and the fault list a re-ask adds (`follow`), not by the prompt's words: an answer made before still
    answers it (and is checked by today's rules after)."""
    old = hashlib.sha256(f"world/1\n{SEED}\n{text}{'|vary' if vary else ''}".encode()).hexdigest()[:24]
    key = ask_key(vary, inputs, follow) if inputs else old
    fp = cache / f"{key}.txt" if cache else None
    if fp and fp.exists() and (parse(fp.read_text()) is not None or parse_cut(fp.read_text()) is not None):
        # (an answer that was cut off is not kept here: another model may be asked. One is kept by write(), when
        # the plan it holds was taken: keep_cut)
        return fp.read_text()
    op = cache / f"{old}.txt" if cache else None
    if fp and op and op != fp and op.exists() and parse(op.read_text()) is not None:
        fp.write_text(op.read_text())        # (an answer cached by the words before: kept, under its inputs)
        return fp.read_text()
    body = {"model": "default", "messages": [{"role": "user", "content": text}], "temperature": 0.0, "seed": SEED,
            "max_tokens": 9000, "chat_template_kwargs": {"enable_thinking": False}}
    if vary:                                 # (word for word the same way, it ran into the same list again)
        body.update(VARY)
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=1800) as r:
        txt = json.loads(r.read())["choices"][0]["message"]["content"].strip()
    if fp and parse(txt) is not None:
        cache.mkdir(parents=True, exist_ok=True)
        fp.write_text(txt)
    return txt


def drawn_fit(plan: dict, spec: dict, concept: dict, meas: dict, n_lines: int) -> list:
    """`plan` with each measured thing set where the drawing has it (world_drawn.fit), in place, when that leaves a
    plan that can be built: an answer without faults (a move that makes one is undone, fit_kept), or one whose
    faults the measure itself mends. An answer still at fault after it is left word for word as it was written: it
    is sent back so, and a place asked again is given the answers it was given before. -> what was done."""
    base = faults(plan, spec)
    was = json.loads(json.dumps(plan))
    WD.name_lines(plan, concept.get("shows"))
    WD.place_lines(plan, meas, n_lines)
    said = WD.fit(plan, meas, n_lines, RANGES)
    if base:
        if faults(plan, spec):
            plan.clear()
            plan.update(was)
            return []
        return said + [f"set where the drawing has it, the answer's {len(base)} fault(s) are mended"]
    back = WD.fit_kept(was, plan, lambda q: faults(q, spec))
    return said + ([f"left where the writer had them (set by the drawing they were a fault): {back}"] if back else [])


def write(spec: dict, concept: dict | None, time: str, url: str, cache: Path | None, log=print, mood: str = "",
          ask_=None, period: str = ""):
    """(plan or None, faults, asks): the first answer that can be built, else the last one with its faults."""
    text = prompt(spec, concept, time, mood, period)
    ink = inputs_key(spec, concept, time, mood, period)
    plan, fl, said, good = None, ["no answer"], text, None
    best = None                                    # (the answer with the fewest faults, for the last resort below)
    meas, n_lines = measured_of(concept), len((concept or {}).get("shows") or [])
    drawn = land_drawn(concept) or is_inside(spec)     # (indoors nothing is asked for to fill the sides)
    ran_on, cut_best = False, None
    for n in range(MAX_ASKS):
        txt = ask_(url, said, cache) if ask_ else ask(url, said, cache, vary=ran_on, inputs=ink,
                                                      follow=said[len(text):])
        plan = parse(txt)
        if plan is None and len(txt) > 2000:
            plan = parse_cut(txt)
            if plan is not None:
                log(f"world plan: the answer was cut off; the {len(plan['parts'])} part(s) written whole before it are kept")
                # (kept in case no whole answer comes: but a whole one is asked for, written another way)
                cut_best = cut_best or json.loads(json.dumps(plan))
        # (an answer cut off is weighed as any other: its list of one thing is cut to a few by mend, as the writer
        # was told to write it, and what it never reached is set by rule, settle. Where that is a plan that can be
        # built it is the place's plan. Asked for again instead, a temple court's writer, whose first answer held
        # the whole court before it fell to listing far trees one by one, gave two answers of no use, its server was
        # taken to have failed and the box's own model was brought up for a plan that was already there, 12-28)
        cut = bool(isinstance(plan, dict) and plan.get("_cut"))
        was_vary, was_follow = ran_on, said[len(text):]
        ran_on = ran_on or cut
        if isinstance(plan, dict):
            plan["posts"] = True               # (what it hangs in the air is stood on posts: world_parts._posts)
            for d in mend(plan):
                log(f"world plan: material {d}")
            for d in settle(plan, spec):
                log(f"world plan: {d}")
            gone = not_twice(plan, spec)
            if gone:
                log(f"world plan: what someone lies in is the story's own piece, built once: left out {gone}")
            if is_inside(spec) and isinstance(plan.get("parts"), list):
                gone = mend_inside(plan)
                if gone:
                    log(f"world plan: the room's own shell written again, left out: {gone}")
            if drawn and isinstance(plan.get("parts"), list):      # (the land's rises stand for every hill)
                plan["parts"] = [p for p in plan["parts"] if not (isinstance(p, dict) and p.get("kind") == "hill")]
            # each measured thing where the drawing has it: of an answer that can be built as it stands. One with
            # faults is sent back as it was written, word for word, so that the answers a place was given before are
            # the answers it is given again (asked with its parts moved, a harbour's second answer was a new one and
            # its plan another plan, 12-27)
            # (... or of one whose faults the drawing's own measure mends: a writer given the measured sizes wrote
            # them out, a house 1.7 m wide, and was faulted for it; its three answers spent, the plan was built
            # unfitted, nothing made to order and a block across the street its drawing shows open, 12-28)
            if meas and isinstance(plan.get("parts"), list):
                for d in drawn_fit(plan, spec, concept, meas, n_lines):
                    log(f"world plan: {d}")
        fl = faults(plan, spec)
        if meas and isinstance(plan, dict) and isinstance(plan.get("parts"), list) and not fl:
            # (set right by the drawing without being asked for again: world_drawn.clear_view)
            for d in WD.clear_view(plan, meas, n_lines):
                log(f"world plan: {d}")
            was = json.loads(json.dumps(plan.get("spots")))
            moved = WD.spots_out_of_view(plan, meas, [q["id"] for q in spec.get("sheet", spec).get("pieces") or []
                                                      if q.get("id") and _num(q.get("longest_m"))
                                                      and q["longest_m"] >= WD.BIG_PIECE_M])
            if moved and faults(plan, spec):
                plan["spots"] = was                    # (moved, it was a fault: left where the writer had it)
            else:
                for d in moved:
                    log(f"world plan: {d}")
            fl = faults(plan, spec)
        if isinstance(plan, dict) and (best is None or len(fl) < best[0]):
            best = (len(fl), json.loads(json.dumps(plan)), list(fl))
        if plan is None and len(txt) > 2000:
            # (an answer that ran on until it was cut off is no JSON: told only that, the same hundred small
            # blocks came back three times, 11-29)
            fl = [f"the answer was too long and was cut off before its end: write far fewer parts (at most "
                  f"{MAX_DRESSING} dressing parts, the large masses as few big parts), the whole plan complete"]
        if not fl:
            # (a place's animals left out are asked for as what it lacks, never a fault that loses the world)
            bare = thin(plan, drawn) + [f'the place has {k} more {b} than the plan builds: each a "beast" part named '
                                        f'"{b}", standing at the side or back of the place, clear of the spots'
                                        for b, k in beasts_missing(plan, spec)]
            # (a cut answer is the place's plan where it holds every thing its drawing is built of: there is that
            # to hold it to. One of a place not measured, whose writer may have run on before its large things
            # were written, is asked for again, as before)
            whole = bool(cut and meas and not WD.lines_lacking(plan, meas, n_lines))
            if not bare and cut and not whole and n + 1 < MAX_ASKS:
                bare = None
            elif not bare:
                if whole:
                    plan.pop("_cut", None)
                    plan["_ran_on"] = True
                    log(f"world plan: taken as far as it was written whole ({len(plan['parts'])} parts)")
                    if not ask_:
                        keep_cut(cache, txt, was_vary, ink, was_follow)
                return plan, [], n + 1
            if bare:
                good, fl = (plan, bare), bare      # (kept: a later answer may add things and break a rule)
        if cut and n + 1 < MAX_ASKS:
            # (what is left of it cannot be built, or there is no drawing to hold it to: a whole one is asked for,
            # written another way)
            fl = ["the answer ran on in one long list of the same small thing and was cut off before its end: "
                  "write each sort of thing at most a few times, far fewer parts in all (the large things "
                  "first), and end the plan"]
            log(f"world plan: answer {n + 1} has 1 fault(s): {fl}")
            said = text + "\nYour last answer had this fault; write the whole plan again without it:\n- " + fl[0]
            plan = None
            continue
        log(f"world plan: answer {n + 1} has {len(fl)} fault(s): {fl[:4]}")
        said = (text + "\nYour last answer had these faults; write the whole plan again without them:\n- "
                + "\n- ".join(fl[:20]) + ("\nYour last answer:\n" + json.dumps(plan)[:6000] if plan else ""))
    if not isinstance(plan, dict) and cut_best and not good:
        # no whole answer came: the plan as far as it was written before it ran on, mended as any other
        plan = cut_best
        plan["posts"] = True
        mend(plan)
        settle(plan, spec)
        not_twice(plan, spec)
        if drawn and isinstance(plan.get("parts"), list):
            plan["parts"] = [p for p in plan["parts"] if not (isinstance(p, dict) and p.get("kind") == "hill")]
        if meas and isinstance(plan.get("parts"), list):
            drawn_fit(plan, spec, concept, meas, n_lines)
            if not faults(plan, spec):
                WD.clear_view(plan, meas, n_lines)
        fl = faults(plan, spec)
        log(f"world plan: built from the answer that was cut off ({len(plan['parts'])} parts)")
        if not fl:
            return plan, [], MAX_ASKS
    if good:                                       # a bare world is still a world: built as it is, and said
        log(f"world plan: built bare after {MAX_ASKS} ask(s): {good[1]}")
        return good[0], [], MAX_ASKS
    # (the last resort from the best answer, not the last: the sitting room's second answer, mended, built without
    # one part; its third was worse and the room was lost, 12-10)
    if best is not None and (not isinstance(plan, dict) or best[0] < len(fl)):
        plan, fl = best[1], best[2]
    less = without_faulty(plan, fl, spec) if isinstance(plan, dict) else None
    if less:                                       # one wrong part is no reason to lose the world: built without it
        log(f"world plan: built without the part(s) still at fault after {MAX_ASKS} ask(s): {fl[:4]}")
        if meas and isinstance(less.get("parts"), list) and not any(p.get("_measured") for p in less["parts"]
                                                                    if isinstance(p, dict)):
            # (what is left can be built: set where the drawing has it, as any answer that can)
            for d in drawn_fit(less, spec, concept, meas, n_lines):
                log(f"world plan: {d}")
            if not faults(less, spec):
                for d in WD.clear_view(less, meas, n_lines):
                    log(f"world plan: {d}")
        return less, [], MAX_ASKS
    return plan, fl, MAX_ASKS


def main():
    a = sys.argv[1:]
    spec = json.loads(Path(a[0]).read_text())
    out = Path(a[1])
    concept = json.loads(Path(a[a.index("--concept") + 1]).read_text()) if "--concept" in a else None
    if "--shown" in a and isinstance(concept, dict):
        # (the drawing of a place in the open, measured: its world is set down by that, world_drawn.py)
        try:
            concept["measured"] = WD.in_plan(json.loads(Path(a[a.index("--shown") + 1]).read_text()),
                                             concept.get("shows") or [])
        except (OSError, ValueError):
            pass
        if measured_of(concept):
            # which of its things are the place itself, built in full, and which its background: the director's
            # to say for this place (world_drawn.CHOICE_ASK). No answer: every measured thing, the nearest first
            url_ = a[a.index("--url") + 1] if "--url" in a else "http://127.0.0.1:18100/v1/chat/completions"
            cache_ = Path(a[a.index("--cache") + 1]) if "--cache" in a else None
            q = WD.choice_ask(str(spec.get("sheet", spec).get("place") or ""), words_of(spec), concept.get("shows"),
                              measured_of(concept))
            try:
                ch = WD.choice_of(parse_any(ask(url_, q, cache_)), measured_of(concept)) if q else None
            except OSError as e:
                print(f"world plan: the model's server failed: {e}")
                return SERVER_FAILED
            if ch:
                concept["measured"]["choice"] = ch
                print("world plan: built in full, by the director: "
                      + ", ".join(str(concept["shows"][i]).split(";")[0].strip() for i in ch["build"]))
            else:
                print("world plan: the director gave no choice of what is built in full: every measured thing, the nearest first")
    time = a[a.index("--time") + 1] if "--time" in a else ""
    mood = a[a.index("--mood") + 1] if "--mood" in a else ""
    url = a[a.index("--url") + 1] if "--url" in a else "http://127.0.0.1:18100/v1/chat/completions"
    cache = Path(a[a.index("--cache") + 1]) if "--cache" in a else None
    period = a[a.index("--period") + 1] if "--period" in a else ""
    out.with_suffix(".prompt.txt").write_text(prompt(spec, concept, time, mood, period))
    try:
        plan, fl, n = write(spec, concept, time, url, cache, mood=mood, period=period)
    except OSError as e:                      # (the server's failure, not the plan's: said so, to be asked elsewhere)
        print(f"world plan: the model's server failed: {e}")
        return SERVER_FAILED
    if plan is None:
        print("world plan: no answer that is JSON")
        return 1
    if plan.get("_cut") and "--url" in a:
        # every answer of the director's own server ran on and was cut off: its failure, not the plan's. Said so,
        # and the box's own model is asked (story_keys.llm); only its cut answer is built as far as it goes
        print("world plan: no whole answer from this server (each ran on and was cut off)")
        return SERVER_FAILED
    if isinstance(plan, dict) and is_inside(spec):
        plan["inside"] = True
        if not fl and concept and concept.get("sheet"):
            import world_land as WL         # (the room's own surfaces, rough and in the colours its sheet shows)
            try:
                plan = WL.finish_room(plan, concept)
            except Exception as exc:        # noqa: BLE001  (a finish that cannot be taken is no reason to lose the world)
                print(f"world plan: the room's finish was not taken from its sheet ({type(exc).__name__}: {str(exc)[:160]})")
    if isinstance(plan, dict) and concept and concept.get("shows"):
        # how the place is finished, in its drawing's own words: the keys paint the plain solids as that
        plan["finish"] = finish_words(str(concept.get("said") or ""), is_inside(spec))
    if not fl and concept and concept.get("land") and not is_inside(spec):
        import world_land as WL             # (the land its sheet shows: its rolling and what grows, laid by rule)
        try:
            plan = WL.lay(plan, concept, said=" ".join([str(spec.get("room") or "")]
                                                         + [str(x) for x in spec.get("fixtures") or []]))
            print(f"world plan: the land of the sheet laid: {sum(1 for p in plan['parts'] if p.get('_land'))} part(s)")
        except Exception as exc:            # noqa: BLE001  (a land that cannot be laid is no reason to lose the world)
            print(f"world plan: the sheet's land was not laid ({type(exc).__name__}: {str(exc)[:160]})")
    if fl:
        plan["_faults"] = fl
    plan["_asks"] = n
    out.write_text(json.dumps(plan, indent=1))
    print(f"world plan: {len(plan.get('parts') or [])} parts after {n} ask(s)" + (f"; {len(fl)} fault(s) left" if fl else ""))
    return 1 if fl else 0


if __name__ == "__main__":
    sys.exit(main())
