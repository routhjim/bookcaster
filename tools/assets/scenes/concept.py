"""A place's concept picture read into facts the set builder can use (the vision model, on the iGPU).

    python tools/assets/scenes/concept.py CONCEPT.png PLACE_SPEC.json OUT.json

The concept picture is the one wide picture of the place with nobody in it, drawn from the director's words and the
book's art style before anything is built (the shots flow's "hero" picture of the place). It is the place's look:
what kind of space it is, what its walls, floor and ceiling are, where its light comes from, and what stands in
it. Here it is asked closed questions, one fact each:

  view       "whole" (the place seen from far enough back) or "part" (a close view of one part of it);
  space      "room" (a room people walk about in), "cockpit" (a cockpit, cab or carriage: too small to walk about
             in, people only sit) or "outdoors";
  ground     of a place "outdoors" only: "land" (people stand on the land itself) or "built" (on a floor made by
             people with an edge round it, under the sky: read and built as a room with no roof);
  around     of a place "outdoors" only: what lies round where its people stand, out to the horizon: "water",
             "land" or "buildings" (the place's world is drawn as that, sets/place_build.py round_of);
  walls, floor, ceiling, light   each in a few words (material and colour; where the light comes from);
  seen       the separate pieces of furniture, fittings and large objects in the picture, each with its look;
  spec       for each piece of the place spec: is one in the picture (yes / no), and its look there.

OUT.json: {"concept", "space", "surfaces": {"walls", "floor", "ceiling"}, "light", "seen": [{"name", "look"}],
"spec": {piece id: {"in_picture": bool, "look": words}}, "surfaces_words": one sentence for a picture's prompt}.
Nothing is decided here: the builder reads these facts (place_build.py, redraw.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))            # tools/: the pipeline's own vision judge (characters.vl_ask)

SPACE_ASK = ("What kind of place does this picture show? Answer with exactly one word: room (the inside of a room, "
             "hall, bay or living quarters, on land or aboard a ship: people stand and walk about in it), cockpit (a "
             "cockpit, driving cab or carriage: a space too small to walk about in, where people only sit at its "
             "controls or in its seats), or outdoors.")
# (11-26: a place in the open whose ground is itself built, a made floor with an edge under the sky, was read as open
# land: its floor became the land's sandy ground and its edge one smeared "group" piece ten metres wide. Asked only
# of a place read "outdoors", after it: the questions before it stay word for word, their answers are kept by their
# words)
GROUND_ASK = ("What do the people in this place stand on: the land itself (earth, grass, sand, rock, a road, a street "
              "or a yard at ground level), or a floor made by people that has an edge round it and stands over the "
              "land or the water (a deck, a pier, a raft, a rooftop, a balcony, a terrace, a platform, a stage)? "
              "Answer with exactly one word: land or floor.")
# (11-27: nothing said what lies round a place in the open: its world was always drawn as bare land, and a floor
# out on the water stood in sand. Asked beside GROUND_ASK, of a place read "outdoors" only; an answer that is not one
# of the three words is "land", which is how every place was built before the question)
AROUND_ASK = ("What lies all round the place where the people in this picture stand, beyond its own edge and out to "
              "the horizon: open water (the sea, a lake, a wide river), open land (fields, hills, woods, desert, a "
              "shore), or buildings (the streets, houses and roofs of a town)? Answer with exactly one word: water, "
              "land or buildings.")
AROUND = ("water", "land", "buildings")
ASKS = {
    "walls": "In a few words: what are the walls (or the sides of this space) made of, and what colour are they?",
    "floor": "In a few words: what is the floor made of, and what colour is it?",
    "ceiling": "In a few words: what is overhead (the ceiling, or a canopy or sky), and what colour is it?",
    "light": "In a few words: where does the light in this picture come from, and what colour is it?",
    # (a place in the open: what its panorama is drawn as. Drawn from the picture itself, the panorama had the
    # place's buildings in it again, close by, 11-18)
    "far": "In a few words: what is the land like far off behind and around this place, out to the horizon? Leave "
           "out everything built and everything standing near.",
}
# (a place's picture that is a close view of one part of it shows no ground to stand on and nothing of the place:
# the world made from one such was bare land, and every key there had another background, 11-18)
VIEW_ASK = ("Does this picture show a place as a whole, seen from far enough back to take in the ground in front and "
            "what is around it, or a close view of only one part of a place, filling the picture? Answer with exactly "
            "one word: whole or part.")
# (a place in the open: what stands on its ground is built as pieces of the set, each cut from the picture, 11-18)
# (and the smaller things standing about them: with only its buildings made, a yard was two bare blocks on empty
# ground, 11-18)
# (and what stands or lies on open land by nature: told "not plants", a river bank's concept with reeds, a bush,
# stones and a fallen branch listed only two sentences saying there was nothing, and its set had no piece, 11-18)
SEEN_OPEN_ASK = ("List every separate thing standing or lying on the ground in this picture, the largest first: each "
                 "building and structure, then each other solid thing standing by them or on the open ground, then "
                 "each thing of the land itself that stands out on its own: a boulder or large stone, a tree or dead "
                 "tree, a bush, a clump of reeds or tall plants, a fallen log or branch. One per line, as: name; what it "
                 "is made of and its colour. Not the ground itself, grass, water, paths, the sky or the far land. No "
                 "people. At most twelve lines. If there is no such thing, answer none.")
# (a thing made by people, or one of the land itself: what is built in an open place is made as one group piece, and
# the land's own things stand apart from it, each where the picture has it)
MADE_ASK = ("Is the {n} in this picture made by people (a building, a wall, a structure, a made object) or a natural "
            "thing (a rock, a tree, a bush, a plant, fallen wood)? Answer with exactly one word: made or natural.")
OPEN_KIND = " A thing standing on open ground that is none of the other kinds is a landmark."
# (a door, a chimney: listed with the building it is part of, each was made again as a thing of its own)
OWN_ASK = ("Is the {n} in this picture a separate thing standing on the ground by itself, or a part of something "
           "larger, built into it or onto it? Answer with exactly one word: separate or part.")
# (the depth model's metres are near, not exact: a building measured 4 m wide and 3 m high, 11-18)
REAL_ASK = ("About how wide and how tall would the {n} in this picture be in real life, in metres? Answer with two "
            "numbers only: its width, then its height.")
# (a thing of the open made from "stone, grey" was a bare arch: what it is, as its own part of the picture shows it)
WORDS_ASK = ("Describe the main thing in this picture in one sentence of under 40 words, for a builder who must make "
             "it: what it is, its shape, what its sides and its top are made of, and what is built into it and onto "
             "it. Only the thing itself: not the ground, the sky or what stands near it.")
# (a building the picture's edge cuts is cut in its own part of the picture, and made as that part alone)
CUT_ASK = ("Is any building or large structure in this picture cut off by an edge of the picture, so that part of it "
           "is out of view? Answer yes or no.")
# (what is built in a place in the open is made as ONE thing, from the picture: cut up into its buildings, each
# found and named apart, a yard's house and wall were left out and its door was made a thing standing by itself)
GROUP_BOX_ASK = ("Locate everything built that stands on the ground in this picture, taken together as one group: "
                 "every building, wall and structure, with what is built onto them and stands against them, from the "
                 "ground to the highest roof. Not the open ground in front, the sky, plants or the far land. Answer "
                 "only with the group's bounding box as [x1, y1, x2, y2], each number from 0 to 1000: thousandths of "
                 "the picture's width (x) and height (y), x1 y1 the top left corner. If nothing built stands in this "
                 "picture, answer none.")
GROUP_REAL_ASK = ("About how wide and how tall would everything built in this picture, taken together as one group, "
                  "be in real life, in metres? Answer with two numbers only: its width, then its height.")
GROUP_WORDS_ASK = ("Describe everything built in this picture, as one group, in two sentences of under 70 words in "
                   "all, for a builder who must make it: each building, wall and structure from left to right, its "
                   "shape, what its sides and its roof are made of, its doors and openings, and what stands against "
                   "it. Not the open ground, the sky, plants or the far land.")
LAND_BOX_ASK = ("Locate the largest single form of the land that rises from the ground in this picture, whole: a "
                "cliff, a rock face, a crag, a great boulder or a mound, with whatever opens in it or juts from it, "
                "from its foot on the ground to its top (or to the picture's edge where it runs out of it). Not the "
                "open ground in front, the sky, plants or the far land. Answer only with its bounding box as [x1, "
                "y1, x2, y2], each number from 0 to 1000: thousandths of the picture's width (x) and height (y), x1 "
                "y1 the top left corner. If the land in this picture is flat and nothing rises from it, answer none.")
LAND_REAL_ASK = ("About how wide and how tall would that form of the land, the largest one that rises from the ground "
                 "in this picture, be in real life, in metres? Answer with two numbers only: its width, then its height.")
LAND_WORDS_ASK = ("Describe the largest single form of the land that rises from the ground in this picture, in two "
                  "sentences of under 70 words in all, for someone who must model it: its shape, what it is made of, "
                  "its colour, and what opens in it or juts from it and where. Not the open ground, the sky, plants "
                  "or the far land.")
GROUP_AREA = 0.04                # a group smaller than this share of the picture is no building to make
OPEN_PIECE_AREA = 0.003          # in the open the picture is a wide one: a thing standing by a building is small in it
OPEN_SEEN_MOST = 12
# (each kind once, named in the plural when there are several, how many and where asked of each apart: listed
# one per line and capped at ten, a rich room's walls, floor and windows took four lines and its two rows of tables, their
# benches, candle stands and sideboards came back one line each, built once each, 11-20)
SEEN_ASK = ("List every kind of furniture, fitting, machine or large object in this picture, one kind per line, as: "
            "name; what it is made of and its colour. Name a kind in the plural when there are several of it. Not the "
            "walls, floor or ceiling themselves. No people. At most fourteen lines.")
ROOM_SEEN_MOST = 14
COUNT_ASK = ("How many {n} are there in this picture, each one counted, those far off and half hidden too? Answer "
             "with one number.")
SIDES_ASK = ("Where do the {n} in this picture stand: on one side of the room only, or on both sides of it, left and "
             "right? Answer with exactly one word: one or both.")


# (the whole of it: asked plainly, a thing with a part over it, built as one with it, came back as its lower part
# alone, and was made without the upper, 11-18)
BOX_ASK = ("Locate the whole {n} in this picture: every part that belongs to it, from its lowest part to its highest, "
           "whatever is built over it as one with it included. Answer only with its bounding box as [x1, y1, x2, y2], each number from 0 "
           "to 1000: thousandths of the picture's width (x) and height (y), x1 y1 the top left corner.")
KIND_ASK = ("In this picture there is a {n}. Which one of these kinds of thing is it? {kinds}. A part of the room itself "
            "(its walls, floor, ceiling, roof, beams or rafters) is none of them. A thing people work on or at, that "
            "is none of the other kinds, is a work piece.{open} Answer with exactly one of those words, or none when "
            "it is none of them.")


NAME_MOST_WORDS = 7         # a thing's name is a few words: a longer line with no ";" is a sentence about the picture


def thing_name(name: str) -> bool:
    """Whether a line of the judge's list names a thing, not a sentence about the picture ("there are no buildings
    in this picture.": two such lines were taken as things and built, 11-18)."""
    n = re.sub(r"\s+", " ", str(name or "")).strip().lower().rstrip(".")
    if not n or re.match(r"^(none|nothing|no |there |the (picture|image)|this (picture|image)|i |it )", n):
        return False
    return len(n.split()) <= NAME_MOST_WORDS and not re.search(r"\b(picture|image|is|are)\b", n)


def natural(ans) -> bool:
    """The judge's made-or-natural answer says natural."""
    return "natural" in re.sub(r"[^a-z]", "", str(ans or "").lower())


def plain_name(p: dict) -> str:
    """A spec piece as the picture is asked about it: a kind that holds any thing (a work piece, a landmark: its
    look begins with the thing's own name) by that name; else the kind's own words."""
    if p.get("kind") in ("work_piece", "landmark") and str(p.get("look") or "").strip():
        return str(p["look"]).split(",")[0].strip().lower()
    return (p.get("kind") or "").replace("_", " ")
PIECE_AREA = 0.02
ROOM_PIECE_AREA = 0.004          # a thing of a room's picture this much of it or more is built (its own cut-out)
ROOM_OWN = re.compile(r"\b(walls?|floors?|ceilings?|roofs?|beams?|rafters?|trusses|arch(?:es)?|pillars?|columns?|steps?|"
                      r"stairs?|dais|platform)\b", re.I)       # the room's own parts: its shell's, not things in it
STRUCTURE_SPAN = 0.9       # a "thing" this much of the picture's width or more is the room itself (a ceiling, a floor)
CARRY_WIDER = 1.4          # a thing under a piece carries it (a block, a stump, a plinth) when at most this much wider


HOLDS_K = 0.2          # a cut holds another thing when this share of that thing's box lies inside it (half let a
                       # chair seen through a desk's knee-hole and the lamp on it through, 12-04)


BOX_LEAST = 0.012      # a box narrower or lower than this share of the picture is no box
WHOLE_SHARE = 0.85     # a box this share of the picture is the picture, not a thing in it
SHARED_IOU = 0.8       # two things' boxes this alike (overlap over union) are one box the judge gave both


def box_iou(a: list, b: list) -> float:
    """Two boxes' overlap over their union."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def inside_share(a: list, b: list) -> float:
    """How much of box a lies inside box b (of a's own area)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if w > 0 and h > 0 and area > 0 else 0.0


def same_place(a: list, b: list, k: float = 0.6) -> bool:
    """Two boxes that are mostly the same part of the picture (their overlap over the smaller one's area)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w > 0 and h > 0 and w * h >= k * small


def within(a: list, b: list, k: float = 0.7) -> bool:
    """Whether box a lies mostly (k of its own area) inside box b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w > 0 and h > 0 and area > 0 and w * h >= k * area


def carried_by(b: list, sb: list) -> bool:
    """Whether the thing in box `sb` carries the piece in box `b`: it starts under the piece's top and reaches
    below the piece's foot, its middle is under the piece, and it is not much wider than the piece (a stump under an
    anvil; a table under a lamp is not: the lamp stands on a far wider thing, which is a piece of its own)."""
    return (b[1] < sb[1] <= b[3] + 0.03 and sb[3] > b[3] + 0.03 and b[0] <= (sb[0] + sb[2]) / 2 <= b[2]
            and sb[2] - sb[0] <= CARRY_WIDER * (b[2] - b[0]))
WALL_ASK = ("Describe only the surface of the walls in this picture, as a builder would: what it is made of, the size and "
            "shape of its plates, panels, boards or blocks, how they are joined and fastened, its colour and its wear. "
            "One sentence. Do not mention furniture, doors, pipes, lights or anything that stands on or against it.")
CLEAN_ASK = ("Does this picture show anything other than one flat wall surface seen straight on: any furniture, "
             "cabinet, door, floor, ceiling, pipe, cable or other object? Answer yes or no.")
NOBODY_ASK = ("Is there any person anywhere in this picture, however small or far off, or a figure standing or sitting? "
              "Answer yes or no.")
# (a thing drawn alone from its cut: the redraw is told to leave the other things out, and does not always)
ALONE_ASK = ("This picture should show one single {n}, alone. Does it also show another piece of furniture or another "
             "large separate object beside it, behind it, under it or joined to it (a chair, a bench, a table, a "
             "cabinet, a person)? Parts of the {n} itself and small things lying on it do not count. Answer yes or no.")
ALONE_WHAT_ASK = ("This picture should show one single {n}, alone, but another piece of furniture or large separate "
                  "object is with it. Name that other object in one to three plain words (for example: wooden bench).")


def alone_fix(crop: Path, other: str, box: list | None) -> dict:
    """What a cut's thing is drawn without from now on, kept beside the cut ("<cut>.hide.json": names, and boxes in
    the cut's own picture): the other thing the judge found in its drawing. refs/ref_draw.py covers the boxes and
    names the names. The forge's hearth was drawn with the bench before it three times over: the bench, in no list
    of the room's things, was covered by nothing (12-06)."""
    f = Path(crop).with_suffix(".hide.json")
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        d = {"names": [], "boxes": []}
    if other and other not in d["names"]:
        d["names"].append(other)
    if box and box not in d["boxes"] and (box[2] - box[0]) * (box[3] - box[1]) <= HIDE_OWN_MOST:
        d["boxes"].append(box)
    f.write_text(json.dumps(d))
    return d


BARE = {"walls": "bare stretch of wall with nothing on it or in front of it",
        "floor": "bare stretch of floor with nothing standing on it"}


OPEN_NOT = ("door", "window", "fireplace")       # (kinds of opening in a room's wall: in the open, things)
# a made floor in the open (made_floor): its own parts, as a room's walls and floor are a room's (ROOM_OWN). The set
# builds them itself, the floor and the low wall round its edge: listed as things, they would be built a second time
FLOOR_OWN = re.compile(r"\b(deck|decking|planking|paving|railings?|rails?|balustrades?|parapets?|fenc(?:e|es|ing))\b",
                       re.I)


def ground_of(ans) -> str:
    """The judge's land-or-floor answer (GROUND_ASK): "built" for a made floor, else "land"."""
    return "built" if "floor" in re.sub(r"[^a-z]", "", str(ans or "").lower()) else "land"


def around_of(ans) -> str:
    """The judge's answer to AROUND_ASK: "water" or "buildings" when it says that one alone, else "land" (no answer,
    another word, or more than one of them: the place is built as it was before the question)."""
    t = re.sub(r"[^a-z]", "", str(ans or "").lower())
    got = [k for k in AROUND if k.rstrip("s") in t]
    return got[0] if len(got) == 1 else "land"


def made_floor(res: dict) -> bool:
    """A place in the open whose ground is itself built (a made floor with an edge, under the sky): read and built
    as a room with no roof (sets/place_build.py open_floor), not as open land."""
    return res.get("space") == "outdoors" and res.get("ground") == "built"


def real_of(txt) -> list | None:
    """[width, height] in metres from the judge's two numbers, when both are there and sane."""
    m = re.findall(r"\d+(?:\.\d+)?", str(txt or ""))
    v = [float(x) for x in m[:2]]
    return v if len(v) == 2 and all(0.1 <= x <= 200 for x in v) else None


COUNT_MOST = 40


def count_of(txt) -> int | None:
    """The judge's count: one number (a word for a small one), within reason."""
    t = str(txt or "").strip().lower()
    m = re.search(r"\d+", t)
    if m:
        v = int(m.group(0))
    else:
        w = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "twelve": 12}
        v = next((n for k, n in w.items() if re.search(rf"\b{k}\b", t)), 0)
    return v if 1 <= v <= COUNT_MOST else None


def bases_of(spec: dict) -> set:
    """The spec's pieces another floor piece stands on: built as a plain base under it (place_layout.take_bases),
    never looked for in the picture (asked for by its kind, a platform filed as a bench was "found" as the picture's
    benches, 11-20)."""
    try:
        sys.path.insert(0, str(HERE.parent / "sets"))
        import place_layout as L
        return {r.get("b") for r in spec.get("relations") or [] if L.is_base_relation(spec, r)}
    except Exception:                                    # noqa: BLE001 - no layout rules: nothing is a base
        return set()


def _numbers(txt) -> list:
    """The numbers of the judge's answer, the label words' own digits left out: a model that answers in Qwen's
    grounding form ({"bbox_2d": [152, 100, 356, 567]}) had the "2" of "bbox_2d" read as a box's first number, and
    every box after it shifted by one (12-04: the desktop's model found both of the study's bookcases, and neither
    was kept)."""
    return re.findall(r"(?<![A-Za-z_\d])\d+(?![A-Za-z_\d])", str(txt or ""))


def box_of(txt) -> list | None:
    """[x0, y0, x1, y1] in 0..1 from the judge's answer, or None when it gave no box of some size."""
    v = [int(x) for x in _numbers(txt)[:4]]
    if len(v) < 4:
        return None
    x0, y0, x1, y1 = [min(1000, max(0, t)) / 1000.0 for t in v]
    # (BOX_LEAST: a small thing's box is still its box: the quarters' wall lamp, 0.028 of the picture wide, was taken
    # for no box at 0.03, 12-04)
    return [x0, y0, x1, y1] if x1 - x0 > BOX_LEAST and y1 - y0 > BOX_LEAST else None


HIDE_GREY = (128, 128, 128)   # the flat grey a cut's other things are covered with (refs/ref_draw.py cut_prompt)
# (a fifth, not a half: the stable's stool, a third inside its bench's box, was drawn onto the bench and made with it,
# and its rope, a quarter inside its hung cloth's, hung there twice, 12-06)
HIDE_INSIDE = 0.2             # another thing this much inside a cut's own box is covered in the cut
HIDE_OWN_MOST = 0.5           # ... unless that covers more than this much of the thing itself (at 0.3 the study's
#                               desk kept the chair behind it, a third of its box, and was made desk and chair, 12-06)


def others_in(box: list, boxes: list) -> list:
    """The boxes of the other, smaller things that lie in a thing's own box (HIDE_INSIDE of them or more): what
    its cut shows that is not it."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    out = []
    for b in boxes:
        a = (b[2] - b[0]) * (b[3] - b[1])
        w, h = min(box[2], b[2]) - max(box[0], b[0]), min(box[3], b[3]) - max(box[1], b[1])
        if a > 0 and a < area and w > 0 and h > 0 and HIDE_INSIDE * a <= w * h <= HIDE_OWN_MOST * area \
                and box_iou(box, b) < SHARED_IOU:
            out.append(b)
    return out


def beside(box: list, named: list) -> list:
    """The names of the other things that lie in a thing's own box ([(name, box)]; HIDE_INSIDE of each or more,
    covered in its cut or not): what the thing is drawn without."""
    out = []
    for n, b in named:
        a = (b[2] - b[0]) * (b[3] - b[1])
        w, h = min(box[2], b[2]) - max(box[0], b[0]), min(box[3], b[3]) - max(box[1], b[1])
        if n and a > 0 and w > 0 and h > 0 and w * h >= HIDE_INSIDE * a and box_iou(box, b) < SHARED_IOU \
                and n not in out:
            out.append(n)
    return out


def cut(concept: Path, box: list, dest: Path, margin: float = 0.03, hide: list | None = None,
        without: list | None = None, name: str | None = None) -> str:
    """A thing's own picture, cut from its place's drawing by its box. hide: the boxes of other things in it,
    covered with flat grey: the thing is drawn alone from this picture, and with a hangar's fighter standing
    before its window, the window was drawn and shaped with a fighter on it (12-05)."""
    from PIL import Image, ImageDraw
    im = Image.open(concept).convert("RGB")
    w, h = im.size
    if hide:
        dr = ImageDraw.Draw(im)
        for b in hide:
            dr.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], fill=HIDE_GREY)
    x0, y0, x1, y1 = box
    im.crop((int(max(0, x0 - margin) * w), int(max(0, y0 - margin) * h), int(min(1, x1 + margin) * w),
             int(min(1, y1 + margin) * h))).save(dest)
    # (the other things in it, by name, beside the cut: refs/ref_draw.py "cut" draws the thing without them)
    wo = Path(dest).with_suffix(".without.txt")
    if without:
        wo.write_text("\n".join(without))
    elif wo.exists():
        wo.unlink()
    # (and what the drawing's own list calls it: the thing is drawn again by that name, refs/ref_draw.py. By the
    # story's words for it, "a forge fire of burning coals set in a low stone hearth", a forge's hooded stone
    # fireplace was drawn again as an open fire pit, 12-06)
    nm = Path(dest).with_suffix(".name.txt")
    if name:
        nm.write_text(str(name).strip())
    elif nm.exists():
        nm.unlink()
    return str(dest)


CUT_MARGIN = 0.03


OWN_CLOSE = 0.12      # a thing's outline is closed over gaps this share of its box's lesser side


def own_part(m, box: tuple):
    """Where a thing itself lies in its drawing, from its outline: the outline, closed over its narrow gaps, and
    what lies under its own arch (its outline to the left, to the right and above, inside its box: a hearth's coals
    under its hood, a fireplace's firebox, the floor between a desk's legs). All else in its cut is not the thing:
    the wall behind it, and whatever no list named. The forge's bellows, read as a sword and boxed on the wall's
    sword, lay uncovered on the bench in the hearth's cut: the hearth was made with a bench of its own, and that
    bench's outline stood the hearth back to front (the user, 12-07)."""
    import numpy as np
    from PIL import Image, ImageFilter
    a, b, c, e = box
    h, w = m.shape
    r = max(1, int(OWN_CLOSE * min(c - a, e - b)) // 4)          # (closed at a quarter size: quick, and enough)
    sm = Image.fromarray(np.pad(m[::4, ::4], r).astype(np.uint8) * 255)
    for _ in range(r):
        sm = sm.filter(ImageFilter.MaxFilter(3))
    for _ in range(r):
        sm = sm.filter(ImageFilter.MinFilter(3))
    cl = np.asarray(sm)[r:-r, r:-r] > 0
    own = m | np.asarray(Image.fromarray(cl).resize((w, h)))
    bm = m[b:e, a:c]
    if bm.size:
        own[b:e, a:c] |= (np.maximum.accumulate(bm, 1) & np.maximum.accumulate(bm[:, ::-1], 1)[:, ::-1]
                          & np.maximum.accumulate(bm, 0))
    return own


def recut(picture: Path, out_dir: Path) -> int:
    """Each cut of a sheet made again with the other things covered where their own outlines lie
    (out_dir/outlines.npz, img3d/sheet_fit.py --outlines; boxes.json's boxes), never where this thing's own
    outline lies, and with all that is not the thing itself (own_part) covered too. Covered by their boxes, the study's desk lost its left end and its middle to the boxes of the
    two chairs behind it and was made a small square table, and the forge's stump, the anvil's foot in its cut
    under no box, was made with an anvil of its own (12-07). -> how many were cut again."""
    import numpy as np
    from PIL import Image
    z = np.load(out_dir / "outlines.npz")
    h, w = (int(v) for v in z["shape"])
    mk = {str(k): np.unpackbits(z[f"m_{i}"])[:h * w].reshape(h, w).astype(bool) for i, k in enumerate(z["ids"])}
    spec = json.loads((out_dir / "boxes.json").read_text()).get("spec") or {}
    src = np.asarray(Image.open(picture).convert("RGB").resize((w, h)))
    n = 0
    for k, t in spec.items():
        dest, box = out_dir / f"{k}.png", t.get("box")
        if not dest.exists() or not box or k not in mk:
            continue
        im = src.copy()
        for o, m in mk.items():
            if o != k and box_iou(box, spec[o]["box"]) < SHARED_IOU:
                im[m & ~mk[k]] = HIDE_GREY
        x0, y0, x1, y1 = box
        im[~own_part(mk[k], (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))] = HIDE_GREY
        Image.fromarray(im).crop((int(max(0, x0 - CUT_MARGIN) * w), int(max(0, y0 - CUT_MARGIN) * h),
                                  int(min(1, x1 + CUT_MARGIN) * w), int(min(1, y1 + CUT_MARGIN) * h))).save(dest)
        n += 1
    return n


def colour(concept: Path, box: list) -> str:
    """The middle colour of a stretch of the picture (its median, so a rivet or a seam does not tint it)."""
    from PIL import Image
    im = Image.open(concept).convert("RGB")
    w, h = im.size
    px = sorted(im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))).resize((32, 32)).getdata(),
                key=sum)
    return "#%02x%02x%02x" % px[len(px) // 2]


def pieces_from(concept: Path, spec: dict, res: dict, ask, out_dir: Path, tag: str, kinds: list) -> dict:
    """The concept picture as the source of what is built: where each piece of the spec stands in it (its box, and
    that part of the picture cut out, the drawing its 3D shape is made from); the things it shows that the spec does
    not have, each with its kind (a closed list) and its own cut-out; and a bare stretch of wall and of floor, cut
    out, with its colour. Written into `res` ("spec" entries gain "box" and "crop"; "seen" entries gain "kind",
    "box", "crop"; "bare": {"walls"|"floor": {"box", "crop", "colour"}})."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pieces = [p for p in spec.get("pieces") or [] if (res["spec"].get(p["id"]) or {}).get("in_picture")]
    # (a made floor in the open is read as a room is: each thing on it apart, its kind and how many; no group)
    op = res.get("space") == "outdoors" and not made_floor(res)
    own = FLOOR_OWN if made_floor(res) else None
    # (11-27: and how tall each of a made floor's things really is, as open land's are asked: its scale is corrected
    # by them, img3d/concept_depth.py things_scale, which had nothing to go by)
    mf = made_floor(res)
    items = [{"id": f"b:{p['id']}", "image": str(concept), "max_new_tokens": 30,
              "ask": {"box": BOX_ASK.format(n=plain_name(p)), **({"real": REAL_ASK.format(n=plain_name(p)),
                                                                "made": MADE_ASK.format(n=plain_name(p))} if op else
                                                               {"real": REAL_ASK.format(n=plain_name(p))} if mf else {})}}
             for p in pieces]
    for i, sn in enumerate(res.get("seen") or []):
        items.append({"id": f"s:{i}", "image": str(concept), "max_new_tokens": 30, "ask": {
            "box": BOX_ASK.format(n=sn["name"]),
            "kind": KIND_ASK.format(n=sn["name"], kinds=", ".join(k.replace("_", " ") for k in kinds),
                                    open=OPEN_KIND if op else ""),
            **({"own": OWN_ASK.format(n=sn["name"]), "real": REAL_ASK.format(n=sn["name"]),
                 "made": MADE_ASK.format(n=sn["name"])} if op else
               # (a room: how many of it, and on one side or both: the set stands that many, as the picture does)
               {"count": COUNT_ASK.format(n=sn["name"]), "sides": SIDES_ASK.format(n=sn["name"]),
                **({"real": REAL_ASK.format(n=sn["name"])} if mf else {})})}})
    for k, words in BARE.items():
        items.append({"id": f"w:{k}", "image": str(concept), "max_new_tokens": 30, "ask": {"box": BOX_ASK.format(n=words)}})
    items.append({"id": "w:words", "image": str(concept), "max_new_tokens": 70, "ask": {"wall": WALL_ASK}})
    a = ask(items)
    for p in pieces:
        b = box_of((a.get(f"b:{p['id']}") or {}).get("box"))
        if b:
            res["spec"][p["id"]].update(box=b, crop=cut(concept, b, out_dir / f"{tag}_{p['id']}.png"))
            if real_of((a.get(f"b:{p['id']}") or {}).get("real")):
                res["spec"][p["id"]]["real_m"] = real_of(a[f"b:{p['id']}"]["real"])
            if op and natural((a.get(f"b:{p['id']}") or {}).get("made")):
                res["spec"][p["id"]]["natural"] = True
    # two pieces of the spec found in the same part of the picture are one thing seen twice (the forge's sword was
    # "found" on the bench, 11-17): it is the piece whose look the picture gave, else the first; the other is not
    # in the picture
    got = [p for p in pieces if res["spec"][p["id"]].get("box")]
    for i, p in enumerate(got):
        for q in got[i + 1:]:
            bp, bq = res["spec"][p["id"]].get("box"), res["spec"][q["id"]].get("box")
            if bp and bq and same_place(bp, bq):
                lose = p if (res["spec"][q["id"]].get("look") and not res["spec"][p["id"]].get("look")) else q
                res["spec"][lose["id"]] = {"in_picture": False, "look": "", "same_as": (q if lose is p else p)["id"]}
    pieces = [p for p in pieces if res["spec"][p["id"]].get("in_picture")]
    for i, sn in enumerate(res.get("seen") or []):
        r = a.get(f"s:{i}") or {}
        kd = re.sub(r"[^a-z ]", "", str(r.get("kind") or "").lower()).strip().replace(" ", "_")
        b = box_of(r.get("box"))
        # (a thing that takes under a fiftieth of the picture is a fitting on a wall, not a piece to build: asked
        # for a kind, the judge called a switch panel a bureau)
        big = bool(b) and (b[2] - b[0]) * (b[3] - b[1]) >= (OPEN_PIECE_AREA if op else ROOM_PIECE_AREA)
        if own is not None and own.search(sn["name"]):
            kd = ""                              # (the made floor's own floor or edge: the set's, no piece)
        elif not op and kd not in kinds and "work_piece" in kinds and not ROOM_OWN.search(sn["name"]):
            # a room is built from its picture as a place in the open is: a thing it shows that is none of the
            # furniture kinds is still a thing of the room, made from its own part of the picture (only what the
            # judge could file under a kind was built, one of each: a shed drawn full of tools, barrels and buckets
            # was built with a bench and a lantern, 11-19)
            kd = "work_piece"
        if op:                               # (in the open: every thing that stands by itself, of whatever kind)
            part = "part" in re.sub(r"[^a-z]", "", str(r.get("own") or "").lower())
            kd = None if part else (kd if kd in kinds and kd not in OPEN_NOT else "landmark")
            # (a thing of the land itself is a landmark made from its own part of the picture, whatever kind the
            # judge named: a bush called a plant would be drawn as a pot plant on a floor)
            if kd and natural(r.get("made")):
                kd = "landmark"
                sn["natural"] = True
        # (and a thing as wide as the picture is the room's own ceiling, floor or wall: the forge's beams came
        # back a "lantern", 11-17)
        room = bool(b) and b[2] - b[0] >= STRUCTURE_SPAN
        # the block, stump or plinth a spec piece stands on is one piece with it: the piece's cut-out and its foot
        # on the floor take it in (the anvil's box ended at the stump's top, so it measured as a low block standing
        # far back against the wall, 11-17)
        on = None if op else next((p for p in pieces if b and res["spec"][p["id"]].get("box")
                                   and carried_by(res["spec"][p["id"]]["box"], b)), None)
        if on:
            pb = res["spec"][on["id"]]["box"]
            pb = [min(pb[0], b[0]), pb[1], max(pb[2], b[2]), b[3]]
            res["spec"][on["id"]].update(box=pb, crop=cut(concept, pb, out_dir / f"{tag}_{on['id']}.png"))
            sn.update(kind=None, carries=on["id"])
            continue
        sn["kind"] = kd if kd in kinds and big and not room else None
        if b and sn["kind"]:
            sn.update(box=b, crop=cut(concept, b, out_dir / f"{tag}_seen{i}.png"))
            if not op:
                n_ = count_of(r.get("count"))
                if n_:
                    sn["count"] = n_
                sd = re.sub(r"[^a-z]", "", str(r.get("sides") or "").lower())
                if sd in ("one", "both"):
                    sn["sides"] = sd
            if real_of(r.get("real")):
                sn["real_m"] = real_of(r["real"])
    # everything built, as one group: asked only when something of the picture is made by people (on bare land the
    # judge boxed the rocks as "everything built", and they would have been made one block with the rest folded in)
    built = any(not sn.get("natural") for sn in res.get("seen") or [] if sn.get("kind")) or \
        any(not res["spec"][p["id"]].get("natural") for p in pieces if res["spec"][p["id"]].get("box"))
    if op and built:
        g = ask([{"id": "g", "image": str(concept), "max_new_tokens": 160,
                  "ask": {"box": GROUP_BOX_ASK, "real": GROUP_REAL_ASK, "words": GROUP_WORDS_ASK}}]).get("g") or {}
        gb = box_of(g.get("box"))
        if gb and (gb[2] - gb[0]) * (gb[3] - gb[1]) >= GROUP_AREA:
            res["seen"].append({"name": "everything built there", "kind": "landmark", "group": True, "box": gb,
                                "look": "", "crop": cut(concept, gb, out_dir / f"{tag}_group.png"),
                                **({"real_m": real_of(g.get("real"))} if real_of(g.get("real")) else {}),
                                **({"words": re.sub(r"\s+", " ", str(g.get("words") or "")).strip().rstrip(".")}
                                   if str(g.get("words") or "").strip() else {})})
    if op and not built:
        # a place with nothing built has its land's own main form instead: the cliff, crag or rock face that rises
        # there, made as one piece from its part of the picture as a built place's buildings are (asked only for
        # what is built, a summit drawn as a cliff with a wide cave mouth was made a flat plain with one small rock
        # on it, 11-19). A piece of the spec found inside it is that form (the cave is the cliff it opens in)
        g = ask([{"id": "l", "image": str(concept), "max_new_tokens": 160,
                  "ask": {"box": LAND_BOX_ASK, "real": LAND_REAL_ASK, "words": LAND_WORDS_ASK}}]).get("l") or {}
        gb = box_of(g.get("box"))
        if gb and (gb[2] - gb[0]) * (gb[3] - gb[1]) >= GROUP_AREA:
            form = {"box": gb, "crop": cut(concept, gb, out_dir / f"{tag}_land.png"), "natural": True,
                    **({"real_m": real_of(g.get("real"))} if real_of(g.get("real")) else {}),
                    **({"words": re.sub(r"\s+", " ", str(g.get("words") or "")).strip().rstrip(".")}
                       if str(g.get("words") or "").strip() else {})}
            inside = [p for p in pieces if res["spec"][p["id"]].get("box") and within(res["spec"][p["id"]]["box"], gb)]
            if inside:
                res["spec"][inside[0]["id"]].update(form, land_form=True)
            else:
                res["seen"].append(dict(form, name="the land's main form", kind="landmark", group=True, look=""))
    if True:                                 # each such thing said whole, from its own part of the picture
        its = [(res["spec"][p["id"]], f"b:{p['id']}") for p in pieces if res["spec"][p["id"]].get("crop")
               and p.get("kind") == "landmark"] if op else []
        its += [(sn, f"s:{i}") for i, sn in enumerate(res.get("seen") or [])
                if sn.get("kind") == ("landmark" if op else "work_piece") and sn.get("crop") and not sn.get("group")]
        w = ask([{"id": k, "image": t["crop"], "max_new_tokens": 80, "ask": {"words": WORDS_ASK}} for t, k in its]) if its else {}
        for t, k in its:
            ws = re.sub(r"\s+", " ", str((w.get(k) or {}).get("words") or "")).strip().rstrip(".")
            if ws:
                t["words"] = ws
    res["bare"] = {}
    for k in BARE:
        b = box_of((a.get(f"w:{k}") or {}).get("box"))
        if b:
            res["bare"][k] = {"box": b, "crop": cut(concept, b, out_dir / f"{tag}_{k}.png", 0.0), "colour": colour(concept, b)}
    ww = re.sub(r"\s+", " ", str((a.get("w:words") or {}).get("wall") or "")).strip()
    if ww and "walls" in res["bare"]:
        res["bare"]["walls"]["words"] = ww
    return res


def read(concept: Path, spec: dict, ask) -> dict:
    """`ask`: the vision judge's batch call ([{"id", "image", "ask": {k: question}, "max_new_tokens"}] -> {id:
    answers})."""
    base = bases_of(spec)
    pieces = [p for p in spec.get("pieces") or [] if p.get("id") not in base]
    items = [{"id": "space", "image": str(concept), "ask": {"space": SPACE_ASK}, "max_new_tokens": 6},
             {"id": "view", "image": str(concept), "ask": {"view": VIEW_ASK, "cut": CUT_ASK}, "max_new_tokens": 6},
             {"id": "surf", "image": str(concept), "ask": ASKS, "max_new_tokens": 30},
             {"id": "seen", "image": str(concept), "ask": {"seen": SEEN_ASK}, "max_new_tokens": 220},
             {"id": "seen_open", "image": str(concept), "ask": {"seen": SEEN_OPEN_ASK}, "max_new_tokens": 300}]
    for p in pieces:
        name = plain_name(p)          # (asked "is there a work piece", the judge never found the anvil, 11-17)
        items.append({"id": f"p:{p['id']}", "image": str(concept), "max_new_tokens": 30, "ask": {
            "there": f"Is there a {name} in this picture? Answer yes or no.",
            "look": f"If there is a {name} in this picture, say in a few words what it is made of and its colour; "
                    "if there is none, answer none."}})
    items.append({"id": "seats", "image": str(concept), "max_new_tokens": 4, "ask": {
        "abreast": "How many seats for people are side by side in this picture? Answer with one number.",
        # (the count alone came back "2" for every cabin picture, one seat or three, 11-14: a closed question first)
        "single": "Does this cabin have one seat for a single person, or more than one seat? Answer one or more."}})
    a = ask(items)
    sp = re.sub(r"[^a-z]", "", str((a.get("space") or {}).get("space") or "").lower())
    space = next((k for k in ("cockpit", "outdoors", "room") if k in sp), "room")
    surf = {k: re.sub(r"\s+", " ", str((a.get("surf") or {}).get(k) or "")).strip().rstrip(".") for k in ASKS}
    # what people stand on in a place in the open: the land, or a floor made there (asked of such a place only)
    # ... and what lies round it (asked with it, an item of its own: the ground's answer is not touched)
    g = ask([{"id": "ground", "image": str(concept), "ask": {"ground": GROUND_ASK}, "max_new_tokens": 6},
             {"id": "around", "image": str(concept), "ask": {"around": AROUND_ASK}, "max_new_tokens": 6}]) \
        if space == "outdoors" else {}
    ground = ground_of((g.get("ground") or {}).get("ground")) if space == "outdoors" else None
    around = around_of((g.get("around") or {}).get("around")) if space == "outdoors" else None
    open_land = space == "outdoors" and ground != "built"      # (a made floor's things are listed as a room's are)
    seen = []
    for ln in str((a.get("seen_open" if open_land else "seen") or {}).get("seen") or "").splitlines():
        ln = re.sub(r"^[\s\-\*\d\.\)]+", "", ln).strip()
        if not ln:
            continue
        nm, _, lk = ln.partition(";")
        if not thing_name(nm):
            continue
        seen.append({"name": nm.strip().lower(), "look": lk.strip().rstrip(".")})
    sc = {}
    for p in pieces:
        r = a.get(f"p:{p['id']}") or {}
        yes = str(r.get("there") or "").strip().lower().startswith("y")
        lk = re.sub(r"\s+", " ", str(r.get("look") or "")).strip().rstrip(".")
        sc[p["id"]] = {"in_picture": yes, "look": lk if yes and lk.lower() != "none" else ""}
    words = "; ".join(f"the {k}: {v[0].lower() + v[1:]}" for k, v in surf.items() if k not in ("light", "far") and v)
    m_ = re.search(r"\d+", str((a.get("seats") or {}).get("abreast") or ""))
    abreast = max(1, min(4, int(m_.group(0)))) if m_ else 1
    if re.sub(r"[^a-z]", "", str((a.get("seats") or {}).get("single") or "").lower()).startswith("one"):
        abreast = 1
    elif abreast < 2 and (a.get("seats") or {}).get("single"):
        abreast = 2
    view = "part" if "part" in re.sub(r"[^a-z]", "", str((a.get("view") or {}).get("view") or "").lower()) else "whole"
    cut_ = re.sub(r"[^a-z]", "", str((a.get("view") or {}).get("cut") or "").lower()).startswith("y")
    return {"concept": str(concept), "space": space, **({"ground": ground} if ground else {}),
            **({"around": around} if around else {}), "view": view, "cut": cut_, "seats_abreast": abreast, "surfaces": {k: surf[k] for k in ("walls", "floor", "ceiling")},
            "light": surf["light"], "far": surf["far"],
            "seen": seen[:OPEN_SEEN_MOST if open_land else ROOM_SEEN_MOST], "spec": sc,
            "surfaces_words": (words[0].upper() + words[1:] + "." if words else "")
            + (f" The light: {surf['light'][0].lower() + surf['light'][1:]}." if surf["light"] else "")}


# A place's world sheet (the rich drawing a solid world is written from, story_keys.world_sheet): what it shows, in
# the reader's own lines, for the world's writer. Nothing is measured or cut out here.
SHEET_ASK = ("This is a drawing of a film set with nobody in it. List everything that stands, lies or hangs in it, "
             "the nearest and largest first, one per line, at most 24 lines, each line as: what it is; how many; "
             "where it is (near, middle distance or far; left, centre or right); about how large in metres; what it "
             "is made of and its colour. Count lights and lit windows too. No other text.")
SHEET_MOST = 24
# the land of the sheet, part by part: what the land of its world is laid from (world_land.py). Each of the
# picture's nine parts is cut out and asked about alone: asked for all nine in one answer, the model gave "bare
# earth, level" nine times for a field of straw under hills (11-29).
# ("paving": a ground laid by hands, the drawing itself asked. Its only choice for stone was "stones", and whether
# those were a floor or loose rocks was left to the place's words (world_land.PAVED_RX): a temple court of cut
# slabs, its words saying only "stone", was built strewn with boulders, 12-28)
LAND_COVERS = ("bare earth", "short grass", "dry grass", "tall grass", "straw", "grain", "bushes", "paving", "stones",
               "sand", "snow", "water", "trees")
LAND_LIES = ("level", "slope", "low hills", "high hills")
LAND_ALSO = ("bushes", "stones", "trees", "nothing")
LAND_ASKS = {
    "cover": ("This is one part of a drawing of a place. Look at its ground, not at the things standing on it. What "
              "covers most of the ground? (paving: a floor laid by hands of slabs, flags, cobbles, brick or planks; "
              "stones: loose stones or rocks lying on it.) Answer with exactly one of: " + ", ".join(LAND_COVERS) + "."),
    "thick": ("How much of the ground in this picture is covered by what grows or lies on it (grass, straw, grain, "
              "bushes, stones)? Answer with exactly one word: most, some or none."),
    "lies": ("How does the land lie in this picture: is it level ground, a slope, low hills, or high hills? Answer "
             "with exactly one of: " + ", ".join(LAND_LIES) + "."),
    "also": ("Besides what covers the ground in this picture, what stands scattered on it here and there (stones: "
             "loose rocks lying on it, not the stones it is paved with)? Answer "
             "with exactly one of: " + ", ".join(LAND_ALSO) + "."),
}
HORIZON_ASK = ("How far down this picture does the sky end and the land begin, as a percent of the picture's height "
               "from its top? Answer with a number only.")


def _one_of(text, words, dflt):
    low = re.sub(r"\s+", " ", str(text or "").lower())
    return next((k for k in sorted(words, key=len, reverse=True) if k in low), dflt)


def land_of(answers: dict) -> list:
    """The nine parts of a sheet's land from each part's own answers ({(row, col): {"cover", "thick", "lies"}});
    a part with no cover named is left out."""
    out = []
    for (r, c), a in answers.items():
        cover = _one_of(a.get("cover"), LAND_COVERS, None)
        if cover:
            out.append({"row": r, "col": c, "cover": cover,
                        "thick": {"most": "thick", "some": "thin", "none": "none"}[_one_of(a.get("thick"), ("most", "some", "none"), "some")],
                        "lies": _one_of(a.get("lies"), LAND_LIES, "level"),
                        "also": _one_of(a.get("also"), LAND_ALSO, "nothing")})
    return out


CUT_MOST = 0.6             # a cut drawn alone again (ref_draw "cut") may be this much of the sheet
PROP_AREA = (0.004, 0.3)   # a thing's own picture in its place's sheet: at least and at most this share of the sheet
WINDOW_ASKS = {"_win_left": "window in the room's left wall", "_win_right": "window in the room's right wall",
               "_win_back": "window in the room's back wall"}
PROP_SEEN_ASK = ("Is there a {n} in this picture, whole and clear to see? Answer yes or no.")


BOX_SIDE = 1280           # the long side a sheet is shown to the judge at, to find where its things are
FACING_KINDS = ("chair", "armchair", "desk_chair", "sofa", "settee", "bench", "stool", "rocking_chair")
FACING_ASK = ("Which way does this {n} face, as seen in this picture? Answer with one of: front (toward the viewer), "
              "front-left, left, front-right, right, back (away from the viewer).")
# (the way each answer turns a thing, in the room's frame: x to the picture's right, y away from the eye)
FACINGS = {"front-left": [-0.707, -0.707], "front-right": [0.707, -0.707], "front": [0.0, -1.0], "left": [-1.0, 0.0],
           "right": [1.0, 0.0], "back": [0.0, 1.0]}


def facing_of(txt):
    """The judge's word for which way a thing faces as a direction on the floor, or None."""
    t = re.sub(r"[^a-z\- ]", "", str(txt or "").lower()).replace(" ", "-")
    for w in ("front-left", "front-right", "front", "left", "right", "back"):     # (the longer words first)
        if w in t:
            return FACINGS[w]
    return None


GROUP_RETRY_SIDES = (960, 1600)   # the picture's long side for a group's second and third asking

ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth")
ALL_BOX_ASK = ("Locate each {n} in this picture, every one of them. Answer only with their bounding boxes as a list "
               "[[x1, y1, x2, y2], ...], one box for each {n}, each number from 0 to 1000: thousandths of the "
               "picture's width (x) and height (y), x1 y1 the top left corner.")


def groups_of(pieces: list) -> dict:
    out = {}
    for p in pieces:
        out.setdefault(plain_name(p), []).append(p)
    return out


def boxes_of_list(txt) -> list:
    """Every box in the judge's answer (groups of four numbers), each as box_of has it."""
    v = [int(x) for x in _numbers(txt)]
    out = []
    for i in range(0, len(v) - 3, 4):
        b = box_of(" ".join(str(x) for x in v[i:i + 4]))
        if b:
            out.append(b)
    return out


def asked_names(pieces: list) -> dict:
    """{piece id: the words the picture is asked about it by}: its plain name; and where the place has several of
    one name, each by its place among them from the left as the plan stands them ("the bookcase furthest to the
    left"), so each is found and measured where it stands (12-04: asked for "the bookcase" twice, the judge gave
    the study's two bookcases one box, neither was measured, and the second was placed by a rule)."""
    out, groups = {}, {}
    for p in pieces:
        groups.setdefault(plain_name(p), []).append(p)
    for name, ps in groups.items():
        if len(ps) == 1:
            out[ps[0]["id"]] = name
            continue
        ps = sorted(ps, key=lambda q: (float((q.get("at_xy") or [0.0])[0]), q["id"]))
        for k, p in enumerate(ps):
            out[p["id"]] = (f"{name} furthest to the left" if k == 0 else f"{name} furthest to the right"
                            if k == len(ps) - 1 else f"{ORDINALS[min(k, len(ORDINALS) - 1)]} {name} from the left")
    return out


def _door_words(look) -> bool:
    """A look whose head (before its first comma) names a door or a hatch."""
    w = re.findall(r"[a-z]+", re.split(r"[,:;]", str(look or "").lower(), 1)[0])
    return bool(w) and w[-1] in ("door", "hatch")


def _kind_volume(kind) -> float:
    """A kind's usual size, w x d x h (places/kinds.json), 0 when unknown."""
    try:
        sys.path.insert(0, str(HERE.parent / "places"))
        import pieces as PC
        sz = (PC.kinds().get(kind) or {}).get("size_m") or []
        return float(sz[0]) * float(sz[1]) * float(sz[2]) if len(sz) >= 3 else 0.0
    except Exception:                    # noqa: BLE001
        return 0.0


THING_AREA_LEAST = 0.001   # a drawn thing the story's words do not name is made when it is this share of the sheet
SAME_THING_IOU = 0.5       # a piece's own box and a drawn thing's this alike: the piece is that thing
ROOM_WORDS = {"wall", "walls", "floor", "ceiling", "roof", "room", "corner", "left", "right", "back", "front",
              "side", "the", "and", "with", "two", "three", "pair", "one"}
SAID_M = re.compile(r"(\d+(?:\.\d+)?)\s*m(?:et(?:re|er)s?)?\b\s*(tall|high|long|wide|diameter|across|deep)?", re.I)


def _words(txt) -> set:
    return {w for w in re.findall(r"[a-z]+", str(txt or "").lower()) if len(w) > 2} - ROOM_WORDS


def thing_heads(name: str) -> set:
    """A drawn thing's own nouns: the last word of its name, of each of its names ("wall shelf or table" -> shelf,
    table; "bunk bed with two mattresses" -> bed)."""
    out = set()
    for part in re.split(r"\bor\b|/", str(name or "").lower()):
        part = re.sub(r"^\s*(?:a |the )?(?:pair|set|stack|pile|row|group|bundle|heap|couple) of\b", "", part)
        w = re.findall(r"[a-z]+", re.split(r"\b(?:with|of|for|on|in)\b", part, 1)[0])
        if w:
            out.add(w[-1])
    return out


def sheet_inventory(shows: list) -> list:
    """What a sheet was read to show, thing by thing ("Hanging curtain; 1; middle distance, right; about 2 m tall,
    1 m wide; fabric, grey." -> {"name", "n", "where", "said_m", "said_dim", "words"}): the lines of one name are
    one thing, that many times. The room's own parts (a wall, a ceiling) are no things."""
    out = {}
    for ln in shows or []:
        part = [x.strip() for x in str(ln).split(";")]
        name = re.sub(r"\s+", " ", part[0].lower().replace("/", " or ")).strip().rstrip(".")
        name = re.sub(r"^(?:an?|the|one|two|a pair of) ", "", name)
        if not thing_name(name) or len(name) >= 40 or ROOM_OWN.search(name) and not thing_heads(name) - {"wall", "floor", "ceiling", "roof"}:
            continue
        # (the size is the part that says one: a sheet read as "name; 1; middle distance; left; about 5 m; grey
        # metal hull" had its side taken for its size, and a hangar's fifteen things said no size at all, 12-05)
        at = next((i for i in range(2, len(part)) if SAID_M.search(part[i]) and "about" in part[i].lower()),
                  next((i for i in range(3, len(part)) if SAID_M.search(part[i])), None))
        m = SAID_M.search(part[at]) if at is not None else None
        where = ", ".join(x for x in part[2:at if at is not None else 3] if x)
        words = part[at + 1] if at is not None and len(part) > at + 1 else (part[4] if at is None and len(part) > 4 else "")
        # ("about 12", "12 (stacked)": a hangar's wall of lockers, counted so, was one locker, 12-06)
        nm = re.search(r"\d+", part[1]) if len(part) > 1 else None
        n = max(1, min(int(nm.group(0)), N_MOST)) if nm else 1
        if name in out:
            out[name]["n"] += n
            out[name]["wheres"].append(where)
            continue
        out[name] = {"name": name, "n": n, "where": where, "wheres": [where],
                     "said_m": float(m.group(1)) if m else None,
                     "said_dim": ("h" if m and (m.group(2) or "").lower() in ("tall", "high") else "longest") if m else None,
                     "words": words.rstrip(". ")}
    return list(out.values())


def said_anew(things: list, shows: list) -> list:
    """Kept drawn things with their sizes as the sheet's lines say them now (the things' boxes are asked once and
    kept; how a line's size is read may change after, and the boxes need not be asked again for it)."""
    inv = {t["name"]: t for t in sheet_inventory(shows)}
    return [dict(t, said_m=inv[t["name"]]["said_m"], said_dim=inv[t["name"]]["said_dim"])
            if t.get("name") in inv else t for t in things or []]


def piece_words(p: dict, kinds: dict) -> set:
    """The words a piece of the story is known by: its kind's and its look's first words ("lightweight moulded
    plastic stool with no back, grey" -> lightweight, moulded, plastic, stool)."""
    k = kinds.get(p.get("kind")) or {}
    first = re.split(r"\b(?:with|of|that|for)\b", str(p.get("look") or "").split(",")[0].lower(), 1)[0]
    return _words(" ".join([str(p.get("kind") or "").replace("_", " "), first] + list(k.get("synonyms") or [])))


PART_OF_BIGGER = 4.0        # a drawn thing that names another kind this many times the piece's kind's size: a part


def part_of_bigger(p: dict, t: dict, kinds: dict) -> str | None:
    """The kind a drawn thing names when it is not the piece but the bigger thing the piece is part of, or by: the
    sitting room's drawn "ornate fireplace with burning fire" was taken for the plan's fender (its brass rail stands
    in the fireplace's box), the fender was measured 3.2 m wide, and the fireplace was built nowhere (12-10). A thing
    whose noun is among the piece's own words is the piece; one whose noun is a kind of its own, of at least
    PART_OF_BIGGER times the piece's kind's usual size, is not."""
    heads = thing_heads(t.get("name"))
    if not heads or heads & piece_words(p, kinds):
        return None
    own = _kind_volume(p.get("kind"))
    if own <= 0.0:
        return None
    # (the kind the thing's name says: the longest of the kinds' names in it, "small round side table" a side table)
    first = " " + " ".join(re.findall(r"[a-z]+", re.split(r"\b(?:with|of|for|on|in)\b",
                                                         str(t.get("name") or "").lower(), 1)[0])) + " "
    said = max(((len(n), kk) for kk, kv in kinds.items()
                for n in {kk.replace("_", " ")} | {str(x).lower() for x in kv.get("synonyms") or []}
                if f" {n} " in first and set(n.split()) & heads), default=(0, None))[1]
    if said is None or said == p.get("kind"):
        return None
    return said if _kind_volume(said) >= PART_OF_BIGGER * own else None


WHICH_ASK = ("The numbered boxes drawn on this picture mark things in it: {list}. Which numbered box marks the "
             "{name}? Answer with that number only, or 0 if none of the marked things is it.")


# asked of a piece no thing was found to be, among the things no piece is yet: by its use, not its make. Its look's
# words are the plan's and change with every writing of the place ("small cot with thin mattress", then "a
# freestanding bed on short metal legs with a riveted steel frame"); asked by them twice, the quarters' cot, drawn
# a low padded bench, was no bed's, and the bed was made from its words and stood in the middle of the floor: a
# third bed, twice (the user, 12-07 and 12-08)
SERVES_ASK = ("The numbered boxes drawn on this picture mark things in it: {list}. The people of the story use a "
              "{name} in this place, and the drawing was made to show one. Which numbered thing is the one they "
              "would use as the {name}: the same thing under another name or of another make (a cot drawn as a "
              "padded bench, a chair drawn as a stool)? Only the numbered things are free: anything else in the "
              "picture, also another {name}, is a different piece of the story and is not the answer. Answer "
              "with that number only, or 0 if none of the numbered things could serve as it.")
LIE_LEAST_M = 1.5          # a thing people sit or lie on, this long, can be lain on


def served_by(p: dict, free: list, kinds: dict):
    """The free drawn thing a piece people lie or sit on is, when no question found it one: a place whose drawing
    was asked for room for its story has what the story lies and sits on, under whatever name. For a thing to lie
    on, the longest free thing people sit or lie on that is long enough to lie on; for a seat, the free seat
    nearest its kind's size. (The quarters' cot, listed a bench 1.8 m long, was twice judged no single bed.)"""
    need = (kinds.get(p.get("kind")) or {}).get("needs")
    if need not in ("lie", "seat"):
        return None

    def kind_of(t):
        hs = thing_heads(t["name"])
        return next((v for k, v in kinds.items() if k.replace("_", " ") in hs or
                     hs & {w for sy in v.get("synonyms") or [] for w in [sy] if " " not in sy}), None)
    cands = [(t, kind_of(t)) for t in free if not t.get("of")]
    cands = [(t, k) for t, k in cands if k and k.get("needs") in ("lie", "seat")]
    if need == "lie":
        cands = [(t, k) for t, k in cands if float(t.get("said_m") or 0.0) >= LIE_LEAST_M]
        return max(cands, key=lambda c: float(c[0].get("said_m") or 0.0))[0] if cands else None
    want = max((kinds.get(p.get("kind")) or {}).get("size_m") or [0.5])
    cands = [(t, k) for t, k in cands if k.get("needs") == "seat"]
    return min(cands, key=lambda c: abs(float(c[0].get("said_m") or max(c[1].get("size_m") or [0.5])) - want))[0] \
        if cands else None


def marked(picture: Path, things: list, name: str = "_things") -> Path:
    """The drawing with each of its things' boxes drawn on it and numbered (beside the drawing): what the judge is
    shown to say which thing a piece is."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(picture).convert("RGB")
    w, h = im.size
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, h // 34))
    except OSError:
        font = ImageFont.load_default()
    for i, t in enumerate(things, 1):
        x0, y0, x1, y1 = t["box"][0] * w, t["box"][1] * h, t["box"][2] * w, t["box"][3] * h
        dr.rectangle([x0, y0, x1, y1], outline=(255, 255, 0), width=max(2, h // 300))
        tw = dr.textlength(str(i), font=font)
        dr.rectangle([x0, y0, x0 + tw + 8, y0 + font.size + 6], fill=(255, 255, 0))
        dr.text((x0 + 4, y0 + 2), str(i), fill=(0, 0, 0), font=font)
    out = Path(picture).with_name(Path(picture).stem + f"{name}.png")
    im.save(out)
    return out


HELD_REV = 2               # 2: BUILT, a thing built into a wall and reaching the floor
HELD_ASK = ("The picture is a drawing of a place with some of its things in numbered yellow boxes. Box {n} marks "
            "the {name}. What holds it up? Answer with one of these words first, then a few words of why. "
            "BUILT: it is built into a wall and reaches down to the floor, a part of that wall (a fireplace, a "
            "built-in cupboard, a door in its frame). FLOOR: it stands on the floor as a thing of its own (also "
            "when its foot is hidden behind another thing, or it stands on a low step or platform of the floor). "
            "ON: it stands or lies on top of another piece of furniture or thing (say which). WALL: it is fixed to "
            "a wall or set into it and its bottom is clear of the floor, with wall under it (a window, a shelf, a "
            "wall lamp). CEILING: it hangs from the ceiling or from a beam.")
HELD_WORDS = ("built", "floor", "on", "wall", "ceiling")


def held_by(picture, things: list, ask) -> dict:
    """What holds each of a drawing's things up, asked of the drawing with their boxes numbered on it: -> {id:
    {"held": "built" | "floor" | "on" | "wall" | "ceiling" | None, "a": the answer}}. A thing is fitted to the drawing by
    itself and comes out at a height: a bookcase whose foot a desk hides came out 0.7 m up, a throne whose dais
    was made a thin plank 0.6 m up, and the same height is right for a window (12-08). Only the drawing says
    which. An answer that names none of the four says nothing (None), and nothing is moved by it."""
    if not things:
        return {}
    pic = marked(Path(picture), things, "_held")
    a = ask([{"id": "held", "image": str(pic), "max_new_tokens": 40,
              "ask": {t["id"]: HELD_ASK.format(n=i, name=t.get("name") or "thing") for i, t in enumerate(things, 1)}}]
            ).get("held") or {}
    out = {}
    for t in things:
        txt = str(a.get(t["id"]) or "").strip()
        m = re.match(r"\W*(built|floor|on|wall|ceiling)\b", txt, re.I)
        out[t["id"]] = {"held": m.group(1).lower() if m else None, "a": txt[:200]}
    return out


FACE_ASK = ("This is a close view of a 3D figure's face. Look at its two eyes, one at a time. Does EACH eye show a "
            "dark iris or pupil? Answer 'both' when both do, 'one' when one eye is blank, white or missing, 'none' "
            "when neither does, or 'hidden' when the eyes cannot be seen (closed, covered, turned away). End your "
            "reply with the line 'ANSWER: ' and that one word.")
FACE_REV = 2      # 2 (12-09): a model that reasons aloud was cut off at twelve tokens before its answer: no verdict


def face_seen(picture, ask) -> dict:
    """Whether a made figure's face has its eyes, asked of its close view: -> {"eyes": True (both) | False (one or
    none) | None (hidden, or no plain answer), "a": the answer}. The generator that shapes a figure from its
    drawing paints its texture too, and a small girl drawn with two brown eyes came out with one of them blank
    white (the user's figure, 12-09). Nothing checked a made face."""
    a = ask([{"id": "face", "image": str(picture), "max_new_tokens": 400, "ask": {"eyes": FACE_ASK}}]).get("face") or {}
    txt = str(a.get("eyes") or "").strip()
    # the answer line where there is one (the last), else a reply that is the one word itself
    ms = re.findall(r"answer\W{0,6}(both|one|none|hidden)\b", txt, re.I)
    m = re.match(r"\W*(both|one|none|hidden)\W*$", txt, re.I)
    w = ms[-1].lower() if ms else m.group(1).lower() if m else None
    return {"eyes": {"both": True, "one": False, "none": False}.get(w), "a": txt[-160:], "rev": FACE_REV}


def which_things(picture: Path, ask, pieces: list, things: list, serves: bool = False) -> dict:
    """{piece id: the number of the drawn thing it is, 0 for none}, asked of the drawing with its things numbered
    in it; a piece with no plain answer is not in it. (Found by its own name alone, a stable's "cradle" was given
    a box round its gate and its manger together and built a third thing there, its plan's "straw pile" the
    manger's box and its "left manger" the gate's, 12-05.)"""
    if not things or not pieces:
        return {}
    lst = "; ".join(f"{i} {t['name']}" for i, t in enumerate(things, 1))
    pic = marked(Path(picture), things)

    def name(p):
        look = re.sub(r";.*$", "", str(p.get("look") or "")).strip()[:120]
        return look if p.get("kind") in ("work_piece", "landmark") and look else \
            f"{str(p.get('kind') or '').replace('_', ' ')} ({look})" if look else str(p.get("kind") or "").replace("_", " ")
    # (serves: by what it is for, its kind alone; a piece with no kind of its own, a work piece, by its look still)
    use = lambda p: str(p.get("kind") or "").replace("_", " ") \
        if p.get("kind") not in ("work_piece", "landmark", None, "") else name(p)        # noqa: E731
    a = ask([{"id": f"_which_{p['id']}", "image": str(pic), "max_new_tokens": 6, "max_side": BOX_SIDE,
              "ask": {"which": (SERVES_ASK.format(list=lst, name=use(p)) if serves else
                                WHICH_ASK.format(list=lst, name=name(p)))}} for p in pieces])
    out = {}
    for p in pieces:
        m = re.fullmatch(r"\D{0,12}(\d{1,3})\D{0,3}", str((a.get(f"_which_{p['id']}") or {}).get("which") or "").strip())
        if m and int(m.group(1)) <= len(things):
            out[p["id"]] = int(m.group(1))
    return out


# the things of a drawing, listed for building them one by one. (The sheet's first list, SHEET_ASK, was written for
# the plan's writer, read once when the sheet was drawn and kept: the study's, read by the small judge, said "book"
# fourteen times and one bookcase of its two, so shelves of books were made as things and a bookcase was not, 12-06)
THINGS_ASK = ("This is a drawing of a film set with nobody in it. List every separate thing that stands, lies or hangs "
              "in it, the nearest and largest first, one per line, at most 24 lines, each line as: what it is; how "
              "many; where it is (near, middle distance or far; left, centre or right); about how large in metres, "
              "with which side that is (about 2 m tall, about 1.5 m wide, about 3 m long); what it is made of and "
              "its colour. A piece of furniture is one line, whole: do not list what is kept "
              "in it or lies on it (the books in a bookcase, the papers on a desk), unless it is a thing of its own "
              "kind standing out (a lamp, a clock). Name each thing by what it is, never by where it is (a window, "
              "not a far window): the same kind of thing in two places is two lines of one name, each with its own "
              "place. Doors, doorways and windows are things; walls, floors and ceilings are not. No line twice. "
              "No other text.")
THINGS_LACK_ASK = ("This is a drawing of a film set with nobody in it, and a list of the things in it:\n{lines}\n"
                   "Look over the whole drawing again. Which separate things that stand, lie or hang in it does the "
                   "list lack (a piece of furniture, a door or doorway, a window, a curtain, a lamp, a picture; not "
                   "what is kept in or lies on a listed thing, not walls, floors or ceilings, and nothing the list "
                   "has)? One per line, each line as the list's: what it is; how many; where it is; about how large "
                   "in metres; what it is made of and its colour. If it lacks nothing, answer: none.")
THINGS_REV = 1


def things_file(picture) -> Path:
    return Path(picture).with_name(f"{Path(picture).stem}.things{THINGS_REV}.json")


def picture_mark(picture) -> str:
    try:
        return hashlib.sha1(Path(picture).read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def read_of(rec: dict, kept: Path, picture) -> bool:
    """Is a reading kept beside a drawing a reading of that very drawing: it carries the picture's mark, or (kept
    before readings carried one) it is no older than the picture. A drawing drawn again (`--rebuild sheet`) was
    built from the things and boxes read off the one before it: the quarters' new room of two cots stood the old
    drawing's two-tier bunk and round hatch (12-07)."""
    if rec.get("picture"):
        return rec["picture"] == picture_mark(picture)
    try:
        return Path(kept).stat().st_mtime >= Path(picture).stat().st_mtime
    except OSError:
        return False


def things_lines(picture, ask=None) -> list:
    """The lines of what the drawing shows, for its things (THINGS_ASK, asked once of the judge there is now and
    kept beside the sheet); the sheet's first list where that cannot be had."""
    tf = things_file(picture)
    try:
        rec = json.loads(tf.read_text())
        got = (rec.get("shows") or []) if read_of(rec, tf, picture) else []
    except (OSError, ValueError):
        got = []
    if not got and ask is not None:
        a = ask([{"id": "things", "image": str(picture), "ask": {"shows": THINGS_ASK}, "max_new_tokens": 900}])
        lines = [re.sub(r"^[\s\-\*\d\.\)]+", "", ln).strip() for ln in
                 str((a.get("things") or {}).get("shows") or "").splitlines()]
        # (a line said twice over and over is a judge gone round: the lines of one name and one place are one)
        got, seen = [], set()
        for ln in lines:
            key = tuple(x.strip().lower() for x in ln.split(";")[:3])
            if len(ln) > 3 and key not in seen:
                seen.add(key)
                got.append(ln)
        if len(got) >= THINGS_LEAST:
            # (and asked once what the list lacks: one reading of the study listed its bookcases and its curtains
            # and no chair behind its desk, 12-06)
            b = ask([{"id": "lacks", "image": str(picture), "max_new_tokens": 400,
                      "ask": {"shows": THINGS_LACK_ASK.format(lines="\n".join(got))}}])
            for ln in str((b.get("lacks") or {}).get("shows") or "").splitlines():
                ln = re.sub(r"^[\s\-\*\d\.\)]+", "", ln).strip()
                key = tuple(x.strip().lower() for x in ln.split(";")[:3])
                if ln.count(";") >= 3 and key not in seen:
                    seen.add(key)
                    got.append(ln)
        got = got[:SHEET_MOST]
        if len(got) >= THINGS_LEAST:
            tf.write_text(json.dumps({"shows": got, "picture": picture_mark(picture)}, indent=1))
    if len(got) >= THINGS_LEAST:
        return got
    try:
        return json.loads(Path(picture).with_suffix(".json").read_text()).get("shows") or []
    except (OSError, ValueError):
        return []


THINGS_LEAST = 3
N_MOST = 16               # the most of one thing a line's count is taken for


PARTS_INSIDE = 0.7       # a drawn thing this much inside a piece's own box is a part of what that box holds ...
PARTS_COVER = 0.7        # ... and a box such things cover this much of is theirs, not a thing of its own


def box_inside(a: list, b: list) -> float:
    """The share of box a that lies inside box b."""
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


def box_covered(b: list, others: list, n: int = 60) -> float:
    """The share of box b that the other boxes cover together."""
    hit = 0
    for i in range(n):
        x = b[0] + (b[2] - b[0]) * (i + 0.5) / n
        for j in range(n):
            y = b[1] + (b[3] - b[1]) * (j + 0.5) / n
            hit += any(o[0] <= x <= o[2] and o[1] <= y <= o[3] for o in others)
    return hit / (n * n)


BOX_READS = (1280, 1280, 1280, 960, 1600)   # the long sides a sheet is shown at, once each, to box its things
BOX_VOTES = 3             # a box this many of the readings give (the same place: BOX_SAME) is the thing's
BOX_SAME = 0.6            # two readings' boxes this alike (overlap over union) are one place
BOX_OWN = 0.5             # of one thing's places, one overlapping a surer one this much (of the smaller) is that one
BOX_REV = 1


def boxes_file(picture) -> Path:
    return Path(picture).with_name(f"{Path(picture).stem}.boxes{BOX_REV}.json")


def voted_boxes(reads: list, counts: list | None = None) -> list:
    """Each thing's boxes from several readings of the drawing (reads[thing][reading] = that reading's boxes for
    it): a place BOX_VOTES readings agree on, its box the middle one of theirs; of a thing's own places one lying
    over a surer one is dropped; and a place two things both claim goes to the thing with the fewest places of its
    own (a "hanging oil lamp" keeps its seven and the "oil lamp" is the one left on the bench; a "bookcase" and a
    "cabinet" each given both cases get one each: of the places others claim too a thing takes only up to its
    count, counts[thing]), the other things keeping what is left. The list's count does not cap a thing's own
    places: what the readings agree is there, is there (a study's third curtain, a dais's second step)."""
    def over_small(a, b):
        i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return i / max(1e-9, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
    cand = []
    for rs in reads:
        cl = []
        for ri, bs in enumerate(rs):
            for b in bs:
                if (b[2] - b[0]) * (b[3] - b[1]) >= WHOLE_SHARE:
                    continue
                for c in cl:
                    if ri not in c["r"] and box_iou(c["m"], b) >= BOX_SAME:
                        c["b"].append(b)
                        c["r"].add(ri)
                        c["m"] = [sorted(x[k] for x in c["b"])[len(c["b"]) // 2] for k in range(4)]
                        break
                else:
                    cl.append({"b": [b], "r": {ri}, "m": list(b)})
        own = []
        for c in sorted((c for c in cl if len(c["r"]) >= BOX_VOTES),
                        key=lambda c: (-len(c["r"]), -(c["m"][2] - c["m"][0]) * (c["m"][3] - c["m"][1]))):
            if not any(over_small(c["m"], q) >= BOX_OWN for q in own):
                own.append([round(float(v), 3) for v in c["m"]])
        cand.append(own)
    out, taken = [[] for _ in reads], []
    for i in sorted(range(len(reads)), key=lambda i: (len(cand[i]), i)):
        free = [b for b in cand[i] if not any(box_iou(b, q) >= BOX_SAME for q in taken)]
        mine = [b for b in free if not any(box_iou(b, q) >= BOX_SAME for j, c in enumerate(cand) if j != i for q in c)]
        n = max(1, int(counts[i])) if counts else len(free)
        out[i] = mine + [b for b in free if b not in mine][:max(0, n - len(mine))]
        taken += out[i]
    return out


SHOWN_REV = 3             # raised when a place in the open's drawing is boxed another way
# (each line is asked for with its own words for where it stands, at three sizes of the picture: asked by its name
# alone a "left stone building" was boxed as the houses at the picture's middle, and the same size asked twice gives
# the same answer twice, no second voice)
SHOWN_READS = (960, 1280, 1600)
SHOWN_VOTES = 2
SHOWN_PART_AREA = 0.25    # a boxed thing lying inside another's box (PARTS_INSIDE) and under this share of its area
#                           may be a part of that thing (a house's window, a building's doorway)


def remembering(ask, picture):
    """`ask`, with what this very drawing was already asked remembered beside it (<drawing>.answers.json, by the
    picture's mark): a question asked of it before, word for word and at the same size, has its answer again without
    being asked. A place's pieces were looked for in its drawing afresh on every build, three minutes of questions
    each time, though eleven of twelve were the same pieces of the same drawing as the build before (12-27). Only
    one-picture questions of the drawing itself are remembered; an empty answer is not."""
    f = Path(picture).with_name(Path(picture).stem + ".answers.json")
    mark = picture_mark(picture)
    try:
        kept = json.loads(f.read_text())
        mem = dict(kept.get("answers") or {}) if kept.get("picture") == mark else {}
    except (OSError, ValueError):
        mem = {}

    def key(it, q):
        return hashlib.sha1(json.dumps([it.get("max_side"), it.get("max_new_tokens"), it.get("crop"), q]).encode()).hexdigest()[:20]

    def asked(items):
        out, todo, keys = {}, [], {}
        for it in items:
            if it.get("images") or str(it.get("image")) != str(picture) or not isinstance(it.get("ask"), dict):
                todo.append(it)
                continue
            ks = {k: key(it, q) for k, q in it["ask"].items()}
            if all(v in mem for v in ks.values()):
                out[it["id"]] = {k: mem[v] for k, v in ks.items()}
            else:
                todo.append(it)
                keys[it["id"]] = ks
        got = ask(todo) if todo else {}
        new = False
        for id_, ans in (got or {}).items():
            out[id_] = ans
            for k, v in (keys.get(id_) or {}).items():
                if str((ans or {}).get(k) or "").strip():
                    mem[v] = ans[k]
                    new = True
        if new:
            try:
                f.write_text(json.dumps({"picture": mark, "answers": mem}))
            except OSError:
                pass
        return out
    return asked


def shown_file(picture) -> Path:
    return Path(picture).with_name(f"{Path(picture).stem}.shown{SHOWN_REV}.json")


def shown_lines(shows: list) -> list:
    """The lines of a sheet's reading that name a thing which is there: [{"line": its number, "name", "n",
    "where": the line's own words for where it stands}]."""
    out = []
    for i, ln in enumerate(shows or []):
        part = [x.strip() for x in str(ln).split(";")]
        name = re.sub(r"\s+", " ", part[0]).strip().rstrip(".")
        nm = re.search(r"\d+", part[1]) if len(part) > 1 else None
        n = min(int(nm.group(0)), N_MOST) if nm else 1
        where = re.sub(r"\s+", " ", part[2]).strip(" ,.") if len(part) > 2 else ""
        if thing_name(name) and len(name) < 60 and n > 0:
            out.append({"line": i, "name": name, "n": n, "where": where if len(where) <= 40 else ""})
    return out


def agreed_boxes(reads: list, votes: int = SHOWN_VOTES) -> list:
    """The boxes `votes` of a thing's readings agree on (the same place: BOX_SAME), each the middle one of
    theirs, from the left."""
    cl = []
    for ri, bs in enumerate(reads):
        for b in bs:
            if (b[2] - b[0]) * (b[3] - b[1]) >= WHOLE_SHARE:
                continue
            for c in cl:
                if ri not in c["r"] and box_iou(c["m"], b) >= BOX_SAME:
                    c["b"].append(b)
                    c["r"].add(ri)
                    c["m"] = [sorted(x[k] for x in c["b"])[len(c["b"]) // 2] for k in range(4)]
                    break
            else:
                cl.append({"b": [b], "r": {ri}, "m": list(b)})
    return sorted(([round(float(v), 3) for v in c["m"]] for c in cl if len(c["r"]) >= votes), key=lambda b: b[0])


def shown_once(shown: list) -> list:
    """The boxed things, each box once: one box given two lines (SHARED_IOU) is the earlier line's. A thing whose
    box lies inside another line's (PARTS_INSIDE) and is much smaller than it carries "in": that line; whether it is
    a part of that thing (a house's window, flat on its wall) or stands before it (a donkey before a house) is for
    the measure to say, by how far off each is (img3d/concept_depth.py shown_places)."""
    area = lambda b: max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))          # noqa: E731
    things = []
    for t in shown:
        if not any(q["line"] != t["line"] and box_iou(q["box"], t["box"]) >= SHARED_IOU for q in things):
            things.append(dict(t))
    for t in things:
        big = [q for q in things if q["line"] != t["line"] and box_inside(t["box"], q["box"]) >= PARTS_INSIDE
               and area(t["box"]) <= SHOWN_PART_AREA * area(q["box"])]
        if big:
            t["in"] = min(big, key=lambda q: area(q["box"]))["line"]
    return things


def shown_boxes(picture: Path, shows: list, ask, also: list | tuple = ()) -> dict:
    """Where a place in the open's drawing has each thing its reading lists: every line boxed at SHOWN_READS sizes
    of the picture, a box kept that SHOWN_VOTES of them agree on (agreed_boxes). -> {"picture", "key", "shown": [{"line", "name",
    "box"[, "in"]}]}, kept beside the drawing (shown_file) while it is that drawing's and those lines'."""
    lines = shown_lines(shows)
    # (`also`: the story's own fixed things of the place, by name, boxed as lines after the reading's last: the
    # measure says of each whether it is a part of a thing the drawing shows, flat on it, and such a one is in that
    # thing's model when it is made to order. A temple's doors were no line of their own, "a temple front with
    # columns and a wooden door" was; the temple was made whole and the story's doors stood before it again, 12-28)
    have = {t["name"].lower() for t in lines}
    lines += [{"line": len(shows or []) + k, "name": nm, "n": 1, "where": ""}
              for k, nm in enumerate(dict.fromkeys(re.sub(r"\s+", " ", str(x)).strip() for x in also))
              if nm and nm.lower() not in have and len(nm) < 60]
    vf = shown_file(picture)
    key = hashlib.sha1(json.dumps([[t["name"], t["n"], t["where"]] for t in lines]).encode()).hexdigest()[:12]
    try:
        kept = json.loads(vf.read_text())
        if kept.get("key") == key and read_of(kept, vf, picture):
            return kept
    except (OSError, ValueError):
        pass
    named = lambda t: f"{t['name'].lower()} ({t['where']})" if t["where"] else t["name"].lower()   # noqa: E731
    a = ask([{"id": f"_shown{i}@{r}", "image": str(picture), "max_new_tokens": 60 + 30 * t["n"], "max_side": sd,
              "ask": {"boxes": ALL_BOX_ASK.format(n=named(t))}}
             for r, sd in enumerate(SHOWN_READS) for i, t in enumerate(lines)]) if lines else {}
    reads = [[boxes_of_list((a.get(f"_shown{i}@{r}") or {}).get("boxes")) for r in range(len(SHOWN_READS))]
             for i in range(len(lines))]
    shown = [{"line": t["line"], "name": t["name"], "box": b, **({"where": t["where"]} if t["where"] else {})}
             for i, t in enumerate(lines) for b in agreed_boxes(reads[i])]
    # a line left with no box of its own (none agreed on, or each one another line's: shown_once) is asked for
    # once more by its name alone, and takes what no other line has. Its words for where can point at another
    # thing like it: a "columned portico building (near, right)" was boxed, all three times, as the columned temple
    # front at the left, a line before it; by its name alone both were boxed, and the right one was its own. Lost,
    # the place's second biggest thing was left to the writer's guess, set across the street (12-28)
    got = {t["line"] for t in shown_once(shown)}
    lost = [(i, t) for i, t in enumerate(lines) if t["line"] not in got and t["where"]]
    if lost:
        a2 = ask([{"id": f"_shownb{i}@{r}", "image": str(picture), "max_new_tokens": 60 + 30 * (t["n"] + 1),
                   "max_side": sd, "ask": {"boxes": ALL_BOX_ASK.format(n=t["name"].lower())}}
                  for r, sd in enumerate(SHOWN_READS) for i, t in lost])
        for i, t in lost:
            rd = [boxes_of_list((a2.get(f"_shownb{i}@{r}") or {}).get("boxes")) for r in range(len(SHOWN_READS))]
            shown += [{"line": t["line"], "name": t["name"], "box": b, "where": t["where"]} for b in agreed_boxes(rd)]
            reads[i] = [x + y for x, y in zip(reads[i], rd)]
    res = {"picture": picture_mark(picture), "key": key,
           "shown": sorted(shown_once(shown), key=lambda t: t["line"])}
    if sum(1 for r in range(len(SHOWN_READS)) if any(reads[i][r] for i in range(len(lines)))) >= SHOWN_VOTES:
        vf.write_text(json.dumps(res, indent=1))
    return res


def drawn_things(picture: Path, ask, pieces: list, boxes: dict) -> list:
    """Everything the place's drawing shows, each with its box in it (the drawing as the list of what the place
    holds; the story's pieces were the list before, and of the quarters' twelve drawn things two were built, its
    stool, curtain, vent and boots among the rest, 12-05): [{"id" "s<n>", "name", "box", "where", "words",
    "said_m", "said_dim", "of": the story's piece it is, "on": the drawn thing it lies on}]. A piece of the story
    that is a drawn thing by its name takes that thing's box (boxes is filled with it)."""
    inv = sheet_inventory(things_lines(picture, ask))
    if not inv:
        return []
    def named(t) -> str:
        # (one thing with its place said: asked for "the wooden bench" alone, a forge's near, right bench was boxed
        # as the table at its back wall, and the bench never made, 12-06)
        w = re.sub(r"\s*\(.*?\)", "", str(t.get("where") or "")).strip(" ,;")
        return f"{t['name']} ({w})" if t["n"] == 1 and w and len(w) <= 40 else t["name"]
    # every thing boxed BOX_READS times and its boxes voted on (voted_boxes): one reading alone is not the same
    # twice (of 59 things in six rooms 7 came out the same three times running, 12-06), and one in five is plainly
    # off: a study's fireplace boxed as its grate only, its rear bookcase lost, and the room built that way
    vf = boxes_file(picture)
    key = hashlib.sha1(json.dumps([[named(t), t["n"]] for t in inv]).encode()).hexdigest()[:12]
    try:
        kept = json.loads(vf.read_text())
        voted = kept["boxes"] if kept.get("key") == key and read_of(kept, vf, picture) else None
    except (OSError, ValueError, KeyError):
        voted = None
    if voted is None:
        a = ask([{"id": f"_thing{i}@{r}", "image": str(picture), "max_new_tokens": 60 + 30 * t["n"], "max_side": sd,
                  "ask": {"boxes": ALL_BOX_ASK.format(n=named(t))}}
                 for r, sd in enumerate(BOX_READS) for i, t in enumerate(inv)])
        reads = [[boxes_of_list((a.get(f"_thing{i}@{r}") or {}).get("boxes")) for r in range(len(BOX_READS))]
                 for i in range(len(inv))]
        voted = voted_boxes(reads, [t["n"] for t in inv])
        if sum(1 for r in range(len(BOX_READS)) if any(reads[i][r] for i in range(len(inv)))) >= BOX_VOTES:
            vf.write_text(json.dumps({"key": key, "picture": picture_mark(picture), "boxes": voted, "reads": reads}, indent=1))
    things = []
    for i, t in enumerate(inv):
        if not voted[i]:
            print(f"{t['name']}: listed in the drawing, found nowhere in it", file=sys.stderr)
        for k, b in enumerate(sorted(voted[i], key=lambda b: b[0])):
            things.append({"id": f"s{len(things) + 1}", "name": t["name"], "box": b,
                           "where": t["wheres"][min(k, len(t["wheres"]) - 1)], "words": t["words"],
                           "said_m": t["said_m"], "said_dim": t["said_dim"]})
    # the story's piece each is: asked of the drawing itself, its things numbered in it
    asked = which_things(picture, ask, pieces, things)
    try:
        kinds = json.loads((HERE.parent / "places" / "piece_kinds.json").read_text())["kinds"]
    except (OSError, ValueError, KeyError):
        kinds = {}
    for p in pieces:
        n = asked.get(p["id"])
        if n is None:
            continue
        big = part_of_bigger(p, things[n - 1], kinds) if n else None
        if big:
            print(f"{p['id']} ({p.get('kind')}): the drawn {things[n - 1]['name']} was given as it, a {big}: "
                  "the bigger thing it is part of, kept for itself", file=sys.stderr)
            asked[p["id"]], n = 0, 0
        if n and not things[n - 1].get("of"):
            things[n - 1]["of"] = p["id"]
            boxes[p["id"]] = things[n - 1]["box"]
        else:
            # (none of the drawing's things, or one that an earlier piece is: the drawing does not show it for
            # itself. Its own box, found by its name alone, was another thing's or several things' together)
            boxes.pop(p["id"], None)
    # a piece left without a thing is asked for once more, among the things no piece is yet: with every thing
    # listed, the quarters' "small cot" got no plain answer beside its "bed"; the drawing's list called the cot a
    # bench, which was built from the drawing at the left wall while the cot, unseen, was made from its words and
    # stood in front of the bed (the user, 12-07). Asked of six rooms' unseen pieces, only that one found a thing
    left = [p for p in pieces if not any(t.get("of") == p["id"] for t in things)]
    free = [t for t in things if not t.get("of")]
    again = which_things(picture, ask, left, free, serves=True) if left and free else {}
    for p in left:
        n = again.get(p["id"])
        if n and not free[n - 1].get("of") and not part_of_bigger(p, free[n - 1], kinds):
            free[n - 1]["of"] = p["id"]
            boxes[p["id"]] = free[n - 1]["box"]
            asked[p["id"]] = n
    # (a piece the drawing was not asked about: the one whose own box is a thing's box; then, for a piece no box
    # was found for, the drawn thing whose noun is among the piece's words)
    for t in things:
        if t.get("of"):
            continue
        mine = {p["id"] for p in pieces}
        best = max(((box_iou(t["box"], b), pid) for pid, b in boxes.items()
                    if b and asked.get(pid) is None and pid in mine), default=(0.0, None))
        if best[0] >= SAME_THING_IOU and not any(q.get("of") == best[1] for q in things) \
                and not part_of_bigger(next(p for p in pieces if p["id"] == best[1]), t, kinds):
            t["of"] = best[1]
    for p in pieces:
        if asked.get(p["id"]) is not None or any(t.get("of") == p["id"] for t in things):
            continue
        # (a piece whose own box is no drawn thing's is where the drawn thing of its name is too: the list of the
        # drawing's things, read from the drawing, is found in it surer than the story's words for them)
        t = next((t for t in things if not t.get("of") and thing_heads(t["name"]) & piece_words(p, kinds)), None)
        if t:
            t["of"] = p["id"]
            boxes[p["id"]] = t["box"]
    for p in pieces:                             # (and what people lie or sit on, by its use and size: served_by)
        if any(t.get("of") == p["id"] for t in things):
            continue
        t = served_by(p, things, kinds)
        if t:
            print(f"{p['id']} ({p.get('kind')}): no drawn thing was found to be it; the drawn {t['name']} serves as it",
                  file=sys.stderr)
            t["of"] = p["id"]
            boxes[p["id"]] = t["box"]
    # a piece no drawn thing is, whose own box (found by its name alone) is made of drawn things' boxes, is those
    # things and no other: a forge's "stone anvil block" kept the box of its anvil and its stump together, was made
    # from that as one block the size of both, and the anvil and the stump, in its way, were left out (12-06)
    for p in pieces:
        b = boxes.get(p["id"])
        if not b or any(t.get("of") == p["id"] for t in things):
            continue
        inside = [t["box"] for t in things if box_inside(t["box"], b) >= PARTS_INSIDE]
        if inside and box_covered(b, inside) >= PARTS_COVER:
            boxes.pop(p["id"], None)
    # a thing drawn lying on another ("left on lower bunk", "on shelf") is in that one's own picture
    for t in things:
        m = re.search(r"\bon\b(.*)$", str(t.get("where") or "").lower())
        if not m:
            continue
        host = next((q for q in things if q is not t and _words(q["name"]) & _words(m.group(1))), None)
        if host:
            t["on"] = host["id"]
    return things


def unseen_in(bj: dict) -> list:
    """The pieces a sheet's boxes (boxes.json) do not show: the ones it says, and every piece asked for that has no
    box of its own to be measured by and no drawn thing that is it (a sheet read before 12-07 said only the first)."""
    spec, of = bj.get("spec") or {}, {t.get("of") for t in bj.get("things") or []}
    return sorted(set(bj.get("unseen") or []) | {k for k in bj.get("_spec_kinds") or {} if k not in spec and k not in of})


def fewer_of(ps: list, found: list) -> list:
    """Of the plan's pieces of one name, the one each found box is (as many as there are boxes): by where each stands
    across the plan, left to right, against where each box stands across the picture."""
    xs = [float((q.get("at_xy") or [0.0])[0]) for q in ps]
    lo, hi = min(xs), max(xs)
    pos = {q["id"]: (x - lo) / (hi - lo) if hi > lo else 0.5 for q, x in zip(ps, xs)}
    left, out = list(ps), []
    for b in found:
        c = (b[0] + b[2]) / 2
        q = min(left, key=lambda q: abs(pos[q["id"]] - c))
        out.append(q)
        left.remove(q)
    return out


def sheet_props(picture: Path, spec: dict, ask, out_dir: Path) -> dict:
    """{piece id: file}: each piece of a place cut out of the place's own drawn sheet, where the sheet shows it:
    the picture its shape is made from (drawn anew from its words alone, a thing was some such thing, not the one
    the place was drawn with). A piece the sheet does not show, or shows as most of the picture, has none."""
    # (a thing taken from the drawing itself before, "_drawn", is looked for again with the drawing's things, below)
    pieces = [p for p in spec.get("pieces") or [] if isinstance(p, dict) and p.get("id") and plain_name(p)
              and p.get("kind") not in ("bystander", "terrain") and not p.get("_drawn")]
    if not Path(picture).exists() or not pieces:
        return {}
    names = asked_names(pieces)
    # (a piece that comes with its box, "_box": a thing of a place in the open found in the drawing when the drawing
    # was measured, shown_boxes. It is not looked for a second time by its name)
    given = {p["id"]: [float(v) for v in p["_box"]] for p in pieces
             if isinstance(p.get("_box"), list) and len(p["_box"]) == 4}
    # (at BOX_SIDE: shrunk to 640 its long side for the judge, a sheet's small things and its doubles ran together)
    a = ask([{"id": p["id"], "image": str(picture), "max_new_tokens": 30, "max_side": BOX_SIDE,
              "ask": {"seen": PROP_SEEN_ASK.format(n=names[p["id"]]), "box": BOX_ASK.format(n=names[p["id"]])}}
             for p in pieces if p["id"] not in given]
            # (and the room's windows, each wall's: measured into the room where the drawing has them, 12-04: the
            # study's were put by the plan's guess in the middle of its side walls, out of the drawing's view)
            + [{"id": k, "image": str(picture), "max_new_tokens": 30, "max_side": BOX_SIDE,
                "ask": {"seen": PROP_SEEN_ASK.format(n=w), "box": BOX_ASK.format(n=w)}} for k, w in WINDOW_ASKS.items()]
            # (and several of one name all at once, one box each: asked one by one by their places, the judge found one
            # of the study's two bookcases and not the other, 12-04)
            + [{"id": f"_all_{nm}", "image": str(picture), "max_new_tokens": 160, "max_side": BOX_SIDE,
                "ask": {"boxes": ALL_BOX_ASK.format(n=nm)}}
               for nm, ps in groups_of(pieces).items() if len(ps) > 1])
    out_dir.mkdir(parents=True, exist_ok=True)
    out, taken = {}, []
    boxes = {p["id"]: box_of((a.get(p["id"]) or {}).get("box"))
             for p in pieces if str((a.get(p["id"]) or {}).get("seen") or "").strip().lower().startswith("y")}
    boxes.update(given)
    for p in pieces:                    # (what was said of each thing not found, for the log: why it was not cut)
        if p["id"] not in boxes:
            print(f"{p['id']} ({names[p['id']]}): seen {str((a.get(p['id']) or {}).get('seen') or '-')[:30]!r}",
                  file=sys.stderr)
    # (one answer that found fewer than the place has is asked again at other sizes, the fullest answer kept: one
    # reading of the study's sheet gave one bookcase of its two, and the other was measured nowhere, 12-04)
    short = [nm for nm, ps in groups_of(pieces).items()
             if len(ps) > 1 and len(boxes_of_list((a.get(f"_all_{nm}") or {}).get("boxes"))) < len(ps)]
    more = ask([{"id": f"_all_{nm}@{sd}", "image": str(picture), "max_new_tokens": 160, "max_side": sd,
                 "ask": {"boxes": ALL_BOX_ASK.format(n=nm)}} for nm in short for sd in GROUP_RETRY_SIDES]) if short else {}
    for nm, ps in groups_of(pieces).items():
        if len(ps) < 2:
            continue
        tries = [boxes_of_list((a.get(f"_all_{nm}") or {}).get("boxes"))] + \
                [boxes_of_list((more.get(f"_all_{nm}@{sd}") or {}).get("boxes")) for sd in GROUP_RETRY_SIDES]
        best = max(tries, key=lambda t: (min(len(t), len(ps)), -len(t)))
        found = sorted(best, key=lambda b: (b[0] + b[2]) / 2)
        if len(found) >= len(ps):
            # each its own, left to right as the plan stands them (all of them found: the one answer is kept)
            for p, b in zip(sorted(ps, key=lambda q: (float((q.get("at_xy") or [0.0])[0]), q["id"])), found):
                boxes[p["id"]] = b
        elif found and not any(boxes.get(p["id"]) for p in ps):
            # fewer drawn than the plan has: each drawn one is the plan's nearest to it, left to right, and the rest
            # have none (12-13: a field's plan had two stone huts, its drawing one, and neither was given it: the
            # huts stood plain boxes)
            for p, b in zip(fewer_of(ps, found), found):
                boxes[p["id"]] = b
    # every box found, used for a cut or not: where each thing stands in the sheet, for the sheet to be measured
    # into the room (img3d/concept_depth.py; story_keys sheet_depth)
    # (one box the judge gave two things is neither's to be measured by: the study's desk chair was given its
    # armchair's box and both curtains the right one's, and each pair was measured onto one spot, 12-04. Of things of
    # one kind, the first keeps it)
    kind_of = {p["id"]: p.get("kind") for p in pieces}
    # (a box of nearly the whole picture is no thing's: asked for "the picture" on the study's mantel, the desktop's
    # model boxed the drawing itself, 12-04)
    boxes = {k: b for k, b in boxes.items() if not b or (b[2] - b[0]) * (b[3] - b[1]) < WHOLE_SHARE}
    # (a piece that came with its box is no thing to be found among the drawing's listed things: that list is of
    # its small things, and a building asked for there was "none of them" and lost its box, 12-27)
    # (... nor is its box one a listed thing may be taken for: left among the boxes, a made building's box was the
    # best match of a drawn thing, a piece the list was never given, and the step fell over; the set was then built
    # with none of its drawing's things, 12-28)
    for k in given:
        boxes.pop(k, None)
    things = drawn_things(Path(picture), ask, [p for p in pieces if p["id"] not in given], boxes)
    boxes.update(given)
    # (a drawn thing that is no piece of the story's, and lies on no other drawn thing, is a thing of the place)
    # (... but one whose box is a given piece's own is that piece: cut for itself first, the drawing's "temple
    # building" took the box, the plan's temple, to be made to order from it, was left no cut and stood a plain
    # block, 12-28)
    own = [t for t in things if not t.get("of") and not t.get("on")
           and (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]) >= THING_AREA_LEAST
           and not any(box_iou(t["box"], g) >= SHARED_IOU for g in given.values())]
    # ("the same box": nearly one box, by their overlap over their union; by the overlap over the smaller one a
    # lamp's box inside its desk's, the desk's inside the rug's, was "the same", and one reading of the study's
    # sheet kept no box at all, 12-04)
    shared = {k for k, b in boxes.items() for q, c in boxes.items()
              if b and c and q != k and box_iou(b, c) >= SHARED_IOU
              and (kind_of.get(q) != kind_of.get(k) or list(boxes).index(q) < list(boxes).index(k))}
    # (of two kinds in one box, the bigger kind keeps it: the other stands by it as the plan has it. Both dropped, the
    # king's hall's long table and its bench, boxed as one, were measured nowhere, and the table stood behind the
    # camera at the plan's spot, 12-05)
    vol = {k: _kind_volume(kind_of.get(k)) for k in boxes}
    def partners(k):
        return [q for q, c in boxes.items() if c and q != k and boxes.get(k) and box_iou(boxes[k], c) >= SHARED_IOU]
    shared = {k for k in shared if not (partners(k) and all(
        kind_of.get(q) != kind_of.get(k) and vol[k] > vol.get(q, 0.0) for q in partners(k)))}
    twins = {k for k in shared if any(q != k and boxes.get(q) and kind_of.get(q) == kind_of.get(k)
                                      and box_iou(boxes[k], boxes[q]) >= SHARED_IOU
                                      and list(boxes).index(q) < list(boxes).index(k) for q in boxes)}
    # which way each seat faces, asked of its own cut (a chair turned toward the fire was built square to the eye,
    # 12-04): front, front-left, left, front-right, right or back, as the picture shows it
    seats = [p for p in pieces if boxes.get(p["id"]) and p.get("kind") in FACING_KINDS]
    fa = ask([{"id": p["id"], "image": str(picture), "max_new_tokens": 6, "max_side": 640,
               "crop": [max(0.0, boxes[p["id"]][0] - 0.03), max(0.0, boxes[p["id"]][1] - 0.03),
                        min(1.0, boxes[p["id"]][2] + 0.03), min(1.0, boxes[p["id"]][3] + 0.03)],
               "ask": {"facing": FACING_ASK.format(n=plain_name(p))}} for p in seats]) if seats else {}
    facing = {p["id"]: facing_of((fa.get(p["id"]) or {}).get("facing")) for p in seats}
    facing = {k: v for k, v in facing.items() if v}
    wins = []
    for k in WINDOW_ASKS:
        g = a.get(k) or {}
        b = box_of(g.get("box")) if str(g.get("seen") or "").strip().lower().startswith("y") else None
        if b and not any(same_place(b, w["box"], 0.6) for w in wins):
            wins.append({"kind": "window", "box": b})
    (out_dir / "boxes.json").write_text(json.dumps(
        {"space": "room", "seen": wins, "facing": facing,
         # (the pieces no box was found for in the sheet: the set built from the
         # drawing leaves an unnamed one of them out, sets/place_build.py; 12-04: the forge's drawing has no cabinet
         # and its set stood one before the hearth by the plan's guess)
         # (no box found for it in the sheet, at any size, alone or with its kind: the judge's yes and no to "is
         # there one" changed from one reading to the next, a cabinet the drawing has none of was a yes once)
         # (and one given the box of an earlier thing of its kind: drawn once, as that one. 12-05: the forge's plan
         # "stone hearth" had its forge fire's box, was neither measured nor unseen, and stood a second hearth
         # before the camera)
         # (and one whose box went to a thing of another kind, with no drawn thing its own: the stable's "barrel" was
         # given its amphora's box, was neither measured nor unseen, and stood a barrel before the bench by the
         # plan's guess, 12-07)
         "unseen": unseen_in({"unseen": [p["id"] for p in pieces if not boxes.get(p["id"]) or p["id"] in twins],
                              "spec": {k: 1 for k, b in boxes.items() if b and k not in shared},
                              "things": things, "_spec_kinds": {p["id"]: 1 for p in pieces}}),
         "spec": {**{k: {"box": b} for k, b in boxes.items() if b and k not in shared},
                  **{t["id"]: {"box": t["box"]} for t in own}},
         "things": things,
         # (a work piece the words call a door or a hatch is a door to the measure: it sets the scale. The quarters'
         # hatch was not, the scale came from its beds and curtain, and the cabin measured 10 m deep, 3.9 m high, 12-05)
         "_spec_kinds": {**{p["id"]: ("door" if p.get("kind") == "work_piece" and _door_words(p.get("look")) else p.get("kind"))
                            for p in pieces}, **{t["id"]: "work_piece" for t in own}}}, indent=1))
    every = [t["box"] for t in things] + [b for b in boxes.values() if b]     # (every thing's box, for the cuts)
    lk = {p["id"]: str(p.get("look") or p.get("kind") or "").split(",")[0].split(";")[0].strip() for p in pieces}
    named = [(t.get("name"), t["box"]) for t in things] + [(lk.get(k), b) for k, b in boxes.items() if b]

    def others(box, me):                     # (the names of what else lies in a thing's box, its own left out)
        return [n for n in beside(box, named) if n.lower() != str(me or "").lower()]
    for t in own:                            # (each cut out for itself: what it is made from)
        if not any(box_iou(t["box"], q) >= SHARED_IOU for q in taken):
            taken.append(t["box"])
            out[t["id"]] = cut(Path(picture), t["box"], out_dir / f"{t['id']}.png", hide=others_in(t["box"], every),
                               without=others(t["box"], t.get("name")))
    for p in pieces:
        box = boxes.get(p["id"])
        if not box:
            continue
        # a cut with another of the place's things inside it is no picture of this one alone: shaped from it, the
        # study's desk came out with its chair, candlestick and books built in, its top at a chair seat's height
        # (12-04). It is drawn from its words instead
        # (12-05: it is cut all the same. The cut is no longer shaped as it stands: the thing is drawn alone from
        # it first, refs/ref_draw.py "cut", which leaves the other things out. Left to its words, each such piece
        # was some other thing of its kind)
        area = (box[2] - box[0]) * (box[3] - box[1])
        if not PROP_AREA[0] <= area <= CUT_MOST or any(box_iou(box, t) >= SHARED_IOU for t in taken):
            continue                         # (two pieces are never made from one part of the picture)
        taken.append(box)
        dn = next((t.get("name") for t in things if t.get("of") == p["id"] and t.get("name")), None)
        out[p["id"]] = cut(Path(picture), box, out_dir / f"{p['id']}.png", hide=others_in(box, every),
                           without=[n for n in others(box, lk.get(p["id"])) if n.lower() != str(dn or "").lower()],
                           name=dn)
    return out


_BOX_ONLY = (" Answer only with its bounding box as [x1, y1, x2, y2], each number from 0 to 1000: thousandths of the "
             "picture's width (x) and height (y), x1 y1 the top left corner.")
BARE_ASKS = {
    "wall": ("Locate a stretch of the room's own wall surface, in its upper half, with nothing in front of it and "
             "nothing hung on it: bare wall only, not a fireplace or chimney breast, bookcase, cupboard, door, window, "
             "curtain, picture or lamp." + _BOX_ONLY),
    "low": ("Locate a stretch of the lower part of the room's own wall, just above the floor, with nothing standing "
            "in front of it: bare wall only, not a fireplace, bookcase, cupboard, door, curtain or chair." + _BOX_ONLY),
    "floor": ("Locate a stretch of the room's bare floor with nothing on it: not a rug or carpet, not furniture, "
              "not a shadow under something." + _BOX_ONLY),
}
BARE_TRIES = 3    # the evenest patches tried beside the judge's own for each surface
BARE_WHERE = {"wall": (0.0, 1.0, 0.08, 0.5), "low": (0.0, 1.0, 0.5, 0.72), "floor": (0.0, 1.0, 0.72, 1.0)}
BARE_REV = 3      # 3: several patches tried; 2: a patterned paper is a wall (rooms read before are read again)
# (a patterned paper is a wall's own surface: asked whether it was "a plain surface", the judge refused the study's
# green damask, and its walls were a flat colour, 12-04)
PLAIN_ASK = ("Is this picture all one surface of a wall or a floor: wallpaper (plain or patterned), plaster, wood "
             "panelling, stone, brick or floorboards, with no object in front of it or hung on it (no curtain, furniture, "
             "window, door, picture frame, rug or lamp)? Answer yes or no.")
TWO_FINISH_ASK = ("Is the lower part of this room's walls finished differently from the upper part (for example wooden "
                  "panelling below and wallpaper or plaster above)? Answer yes or no.")


def read_bare(picture: Path, ask) -> dict:
    """{"wall" | "low" | "floor": [x0, y0, x1, y1] (shares) or None, "two": bool}: where a room's sheet shows its
    own wall, its wall's lower band and its floor bare, the patches its surfaces are cut from (12-04: cut from
    fixed parts of the picture, the study's walls were its stone chimney breast and its floor its rug)."""
    a = ask([{"id": "bare", "image": str(picture), "max_new_tokens": 30, "ask": dict(BARE_ASKS)},
             {"id": "two", "image": str(picture), "max_new_tokens": 4, "ask": {"two": TWO_FINISH_ASK}}])
    g = a.get("bare") or {}
    out = {k: box_of(g.get(k)) for k in BARE_ASKS}
    out["two"] = str((a.get("two") or {}).get("two") or "").strip().lower().startswith("y")
    # each patch as it would be cut, looked at itself: a plain surface, or something standing there (12-04: the
    # study's "bare wall" was its curtains, and its walls were hung with them)
    import world_land as WL
    tmp = Path(picture).with_name(Path(picture).stem + "_bare")
    # each surface's candidates: the judge's box, then the evenest patches of where that surface is in a room's
    # sheet; the first seen plain is kept (one box held a candlestick, and the study's papered walls were never cut)
    cands = {}
    for k in BARE_ASKS:
        if k == "low" and not out["two"]:
            continue
        cands[k] = ([out[k]] if out[k] else []) + WL.even_patches(picture, BARE_WHERE[k], BARE_TRIES)
    cuts = {}
    for k, bs in cands.items():
        for j, b in enumerate(bs):
            got = WL.swatch(picture, (b[0], b[2], b[1], b[3]), tmp / f"{k}_{j}.png")
            if got:
                cuts[f"{k}|{j}"] = (got[0], b)
    seen = ask([{"id": c, "image": str(f), "max_new_tokens": 4, "ask": {"plain": PLAIN_ASK}}
                for c, (f, _) in cuts.items()]) if cuts else {}
    for k in BARE_ASKS:
        ok = [c for c in sorted(cuts, key=lambda c: int(c.split("|")[1])) if c.split("|")[0] == k
              and str((seen.get(c) or {}).get("plain") or "").strip().lower().startswith("y")]
        out[k] = cuts[ok[0]][1] if ok else None
    out["checked"] = BARE_REV
    return out


SET_SEEN_ASK = "Is there a {n} in this picture? Answer yes or no."


def sheet_things(shows: list) -> list:
    """The things a sheet was read to show ("desk; 1; centre; 1.5; wood" -> "desk"), each once, in order."""
    out = []
    for ln in shows or []:
        n = re.sub(r"\s+", " ", str(ln).split(";")[0]).strip().lower()
        if n and n not in out and len(n) < 40:
            out.append(n)
    return out


def set_seen(pictures: list, things: list, ask) -> dict:
    """{"missing": [thing], "seen": {thing: how many of the pictures show it}}: the things a place's drawing shows
    looked for in its built set's wide pictures; a thing none of them shows is missing (12-04: the study was built
    with its rug 3 cm across and nothing said so; the user saw it before any check did)."""
    asks = [{"id": f"{i}|{j}", "image": str(p), "max_new_tokens": 4, "ask": {"seen": SET_SEEN_ASK.format(n=t)}}
            for i, t in enumerate(things) for j, p in enumerate(pictures)]
    a = ask(asks) if asks else {}
    seen = {t: sum(1 for j in range(len(pictures))
                   if str((a.get(f"{i}|{j}") or {}).get("seen") or "").strip().lower().startswith("y"))
            for i, t in enumerate(things)}
    return {"missing": [t for t in things if not seen[t]], "seen": seen}


LIKE_ASK = ("The first picture is a drawing of a room cropped to one {n}; the second is the 3D model made to stand in "
            "for it, shown alone. Is the model the same kind of {n}, built and standing the same way? Answer no only if it "
            "is clearly a different kind of thing, or it clearly stands or is fixed in a different way (for example a "
            "shelf fixed to the wall on a bracket against a table on legs, a stool against a chair, glass doors against "
            "open shelves). Ignore colour, lighting, size, wear and small details. Answer yes or no, then a few words "
            "saying what differs.")
SHAPE_ASK = ("Describe the {n} in this drawing for a 3D modeller in one short phrase: its overall shape, how it stands or "
             "is fixed (on legs, on a wall bracket, built in), its main parts and its material. Name only the {n}, "
             "nothing round it, and no light or colour of light.")
WHOLE_ASK = ("These two pictures show one 3D model of a {n}, alone: the first from its front, the second from its back. "
             "Is it one whole {n} that makes sense from both sides? Answer no only if something is clearly wrong with "
             "it as an object: its back is missing, open or hollow, it is flat like a cut-out board, a large part of "
             "it is absent, loose pieces float beside it, or it does not stand on the ground the right way up as a {n} "
             "would (it lies tipped over, on its side or upside down). Ignore colour, lighting, wear and small details. Answer "
             "yes or no, then a few words saying what is wrong.")
LIKE_LEAST = 0.002       # a piece's box this small a share of the picture is too small to judge


def like_name(name: str) -> str:
    """A set piece's name ("table_p6", "bed_2") as the thing it is ("table", "bed")."""
    return re.sub(r"(_[pw]\d+|_\d+)$", "", str(name or "")).replace("_", " ").strip()


def crop_to(picture: Path, box: list, out: Path, pad: float = 0.03, side: int = 512) -> Path:
    from PIL import Image
    im = Image.open(picture).convert("RGB")
    W, H = im.size
    x0, y0, x1, y1 = max(0.0, box[0] - pad), max(0.0, box[1] - pad), min(1.0, box[2] + pad), min(1.0, box[3] + pad)
    c = im.crop((int(x0 * W), int(y0 * H), max(int(x1 * W), int(x0 * W) + 2), max(int(y1 * H), int(y0 * H) + 2)))
    k = side / max(c.size)
    c.resize((max(28, int(c.width * k)), max(28, int(c.height * k)))).save(out)
    return out


def set_like(sheet: Path, blocks: dict, stills: dict, ask, out_dir: Path) -> dict:
    """{piece id: {"name", "like": bool, "why", "look"}}: each piece the drawing boxes, its crop of the drawing set
    beside a still of the model made for it, alone (its library check still: the set's own picture, seen from an eye
    near the drawing's but not its, put the neighbours of each piece in its crop), and the judge asked whether it is
    the same kind of thing built the same way; for one that is not, the drawing's own words for its shape ("look"),
    for it to be made again from them (12-04: the quarters' fold-down table on a wall bracket was built as a
    trestle table on crossed legs, and only the user saw it). A model that is like its drawing is then looked at
    from behind too ("whole": False when it is not a whole thing there; made again as an unlike one is)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items, names = [], {}
    for pid, b in (blocks or {}).items():
        box, still = b.get("box"), stills.get(pid)
        n = like_name(b.get("name"))
        if not box or not still or not Path(still).exists() or not n or n.startswith("work piece") or \
                (box[2] - box[0]) * (box[3] - box[1]) < LIKE_LEAST:
            continue
        a = crop_to(sheet, box, out_dir / f"{pid}_drawn.png")
        names[pid] = n
        items.append({"id": pid, "images": [str(a), str(still)], "max_new_tokens": 40, "max_side": 768,
                      "ask": {"like": LIKE_ASK.format(n=n)}})
    got = ask(items) if items else {}
    res = {}
    for pid, n in names.items():
        t = str((got.get(pid) or {}).get("like") or "").strip()
        res[pid] = {"name": n, "like": not t.lower().startswith("no"), "why": t[:200]}
    # ... and whether the model is a whole thing from behind too (WHOLE_ASK): its library stills from the front and
    # from the back, side by side. A thing is made from the one side its drawing shows, the rest filled in: only its
    # front was ever looked at, and one open or flat at the back passed (user, 12-27)
    backs = {pid: Path(str(stills[pid]).replace("_medium.png", "_back.png")) for pid in names if res[pid]["like"]}
    backs = {pid: f for pid, f in backs.items() if str(f) != str(stills[pid]) and f.exists()}
    got3 = ask([{"id": pid, "images": [str(stills[pid]), str(f)], "max_new_tokens": 40, "max_side": 768,
                 "ask": {"whole": WHOLE_ASK.format(n=names[pid])}} for pid, f in backs.items()]) if backs else {}
    for pid in backs:
        t = str((got3.get(pid) or {}).get("whole") or "").strip()
        res[pid]["whole"] = not t.lower().startswith("no")
        if not res[pid]["whole"]:
            res[pid].update(like=False, why=("not whole from behind: " + t)[:200])
    unlike = [pid for pid, r in res.items() if not r["like"]]
    if unlike:
        got2 = ask([{"id": pid, "image": str(out_dir / f"{pid}_drawn.png"), "max_new_tokens": 60, "max_side": 768,
                     "ask": {"look": SHAPE_ASK.format(n=res[pid]["name"])}} for pid in unlike])
        for pid in unlike:
            lk = str((got2.get(pid) or {}).get("look") or "").strip().strip('"').rstrip(".")
            res[pid]["look"] = lk[:240] if len(lk) > 8 else None
    return res


def model_stills(set_spec: dict, blocks: dict, library: Path) -> dict:
    """{piece id: its model's library check still, alone ("<asset>_medium.png")}, by the set's piece names."""
    asset = {it.get("name"): it.get("asset") for it in (set_spec.get("fixtures") or []) + (set_spec.get("props") or [])}
    out = {}
    for pid, b in (blocks or {}).items():
        a_ = asset.get(b.get("set_name") or b.get("name"))
        if not a_:
            continue
        nm = Path(str(a_)).name
        hit = next(iter(sorted(Path(library).glob(f"*/{nm}/ue/{nm}_medium.png"))), None)
        if hit:
            out[pid] = str(hit)
    return out


def read_land(picture: Path, ask, horizon: float) -> list:
    import world_land as WL
    if not Path(picture).exists():           # (no picture to cut: no land read, and the world is planned without)
        return []
    cut = WL.crops(picture, horizon, Path(picture).with_suffix("").with_name(Path(picture).stem + "_land"))
    a = ask([{"id": f"{r}_{c}", "image": str(f), "ask": dict(LAND_ASKS), "max_new_tokens": 8}
             for (r, c), f in cut.items()])
    return land_of({k: a.get(f"{k[0]}_{k[1]}") or {} for k in cut})


FRONTAL_ASK = ("Is this room seen straight on: its back wall facing the viewer squarely, parallel to the picture's "
               "frame, with both side walls showing to the left and the right? Answer yes or no.")


def read_sheet(picture: Path, ask, inside: bool = False) -> dict:
    a = ask([{"id": "shows", "image": str(picture), "ask": {"shows": SHEET_ASK}, "max_new_tokens": 700},
             {"id": "surf", "image": str(picture), "ask": {k: ASKS[k] for k in ("light", "far", "floor")},
              "max_new_tokens": 30},
             {"id": "around", "image": str(picture), "ask": {"around": AROUND_ASK}, "max_new_tokens": 6},
             {"id": "horizon", "image": str(picture), "ask": {"horizon": HORIZON_ASK}, "max_new_tokens": 6}]
            + ([{"id": "frontal", "image": str(picture), "ask": {"frontal": FRONTAL_ASK}, "max_new_tokens": 4}]
               if inside else []))
    hz = re.search(r"\d+(?:\.\d+)?", str((a.get("horizon") or {}).get("horizon") or ""))
    lines = [re.sub(r"^[\s\-\*\d\.\)]+", "", ln).strip() for ln in
             str((a.get("shows") or {}).get("shows") or "").splitlines()]
    surf = {k: re.sub(r"\s+", " ", str((a.get("surf") or {}).get(k) or "")).strip().rstrip(".")
            for k in ("light", "far", "floor")}
    return {"sheet": str(picture), "shows": [ln for ln in lines if len(ln) > 3][:SHEET_MOST],
            "around": around_of((a.get("around") or {}).get("around")), "light": surf["light"], "far": surf["far"],
            "ground": surf["floor"], "horizon": (hor := round(min(max(float(hz.group(0)) / 100, 0.05), 0.8), 3)
                                                 if hz else 0.35),
            # (a place indoors has no land: its walls are not read as hills)
            "land": [] if inside else read_land(picture, ask, hor), "land_read": 3,
            **({"frontal": not str((a.get("frontal") or {}).get("frontal") or "yes").strip().lower().startswith("n")}
               if inside else {})}


# --- is there room in the drawing for what the story does there ---------------------------------------------------
ROOM_REV = 1
ROOM_AT_MOST = 14      # the story's places asked about, the most used first
ROOM_FLOOR_FROM = 3    # open floor is asked about from this many people at once (or a crowd)
ROOM_STAND_FROM = 2    # a place a person only stands at is asked about when this many shots use it
ROOM_HEAD = ("This is the drawing of a film set, drawn empty: nobody is in it and nobody is expected in it. ")
ROOM_TAIL = (" Answer 'yes' or 'no' first, then in a few words what in the drawing it is, or what is missing.")
ROOM_OPEN = ("a bed, cot, bench or bedding that is open above for its whole length (a tier of a bunk bed, one bed "
             "over another, does not count)")
ROOM_ASK = {
    "lying": ("In the story a person lies down {at}. Does the drawing show the thing those words name to lie on or "
              "in, or failing a name " + ROOM_OPEN + "? Whatever it is, it must be open above for its whole length: "
              "a tier of a bunk bed does not count."),
    "sitting": ("In the story a person sits {at}. Does the drawing show a seat for that, or the thing named to sit "
                "on, free to sit on?"),
    "standing": ("In the story a person stands {at}. Does the drawing show the thing or the part of the place those "
                 "words name? Words that only give a direction to look or move in, or a spot on the open floor, "
                 "need nothing: answer yes."),
}
ROOM_ASK_LYING = ("At one moment of the story {n} people lie down in this place. Does the drawing show {n} separate "
                  "places to lie, each " + ROOM_OPEN + "?")
ROOM_ASK_SITTING = ("At one moment of the story {n} people sit in this place. Does the drawing show seats for {n} "
                    "people? The edge of a bed, a bench or a chest seats people as a chair does.")
ROOM_ASK_FLOOR = ("At one moment of the story {n} people{crowd} are in this place, most of them standing. Is there "
                  "open floor in the drawing for them all to stand, clear of the furniture?")
ROOM_WANT = {"lying": "a single bed or cot, open above and no bunk bed, for a person lying {at}",
             "sitting": "a seat for a person sitting {at}", "standing": "what a person standing {at} stands at"}


# the story's own fixed things of a place (its landmarks, and the pieces its people are put at): the drawing is what
# the place is built from, so it must show them. A temple gate's drawing was a village street with a plain doorway:
# its "tall paired bronze temple doors" were found nowhere in it, made from their words 6 m high and stood in the
# middle of the street (user, 12-27: "you're correct on the drawing")
ROOM_ASK_THING = ("The story has this in the place: {thing}. Does the drawing show it, whole and clear to see, as "
                  "one of the main things of the place?")
ROOM_THINGS_MOST = 4


def fixed_things(spec: dict) -> list:
    """The looks of a place's own fixed things the story needs shown: its landmarks, and the pieces people are put at
    (those with the plan's phrases), the first ROOM_THINGS_MOST of them."""
    s = spec.get("sheet", spec) if isinstance(spec, dict) else {}
    out = []
    for p in s.get("pieces") or []:
        look = re.sub(r"\s+", " ", str(p.get("look") or "")).strip().rstrip(".")
        if look and (p.get("kind") == "landmark" or p.get("phrases")) and p.get("kind") not in ("bystander", "terrain"):
            out.append(look[:160])
    return list(dict.fromkeys(out))[:ROOM_THINGS_MOST]


def fixed_names(spec: dict) -> list:
    """The names of those same fixed things (fixed_things), for finding each in the place's drawing."""
    s = spec.get("sheet", spec) if isinstance(spec, dict) else {}
    out = []
    for p in s.get("pieces") or []:
        if (p.get("kind") == "landmark" or p.get("phrases")) and p.get("kind") not in ("bystander", "terrain"):
            look = re.sub(r"\s+", " ", str(p.get("look") or "")).strip()
            # (a look is written "Temple doors: tall paired bronze doors, ...": what it is, then how it looks)
            nm = str(p.get("name") or "").strip() or (look.split(":")[0].strip() if ":" in look else "")
            if nm and len(nm) <= 40:
                out.append(nm)
    return list(dict.fromkeys(out))[:ROOM_THINGS_MOST]


def pose_kind(pose) -> str:
    """lying, sitting or standing: what a plan's pose words ask of the place."""
    w = str(pose or "").lower()
    return ("lying" if re.search(r"\b(lying|lies|lie|laid|lay)\b", w) else
            "sitting" if re.search(r"\b(sitting|sits|sit|seated)\b", w) else "standing")


def room_needs(shots: list, crowd: str = "") -> dict:
    """What a story asks of a place, from its plan's shots there (each the list of its people, {"name", "pose",
    "at"}): each place a person is put with how they are there, the most used first; the most people lying, sitting
    and there at all in one shot; its crowd's words."""
    at, peak = {}, {"lying": 0, "sitting": 0, "people": 0}
    # (a place said by another person, "behind Hulda", "in Mary's arms", asks nothing of the room)
    # (by their names as names are written: "the king's throne" is a throne, "behind the King" a person)
    names = {w for people in shots for p in people or () for w in [str(p.get("name") or "").strip()] if w}
    names |= {w for n in list(names) for w in n.split() if len(w) > 2 and w[0].isupper() and w != "The"}
    for people in shots:
        n = {"lying": 0, "sitting": 0}
        for p in people or ():
            k = pose_kind(p.get("pose"))
            if k in n:
                n[k] += 1
            ph = str(p.get("at") or "").strip()
            if ph and not any(re.search(rf"\b{re.escape(w)}\b", ph) for w in names):
                e = at.setdefault((k, ph.lower()), {"pose": k, "at": ph, "who": [], "shots": 0})
                e["shots"] += 1
                if p.get("name") and p["name"] not in e["who"]:
                    e["who"].append(p["name"])
        peak = {"lying": max(peak["lying"], n["lying"]), "sitting": max(peak["sitting"], n["sitting"]),
                "people": max(peak["people"], len(people or ()))}
    crowd = str(crowd or "").strip()
    # (one answer in a dozen is wrong: a place one standing shot names is not worth a drawing made again. The
    # forge's "before the forge door", one shot, was answered yes and then no of the same drawing, 12-07)
    at = {k: e for k, e in at.items() if e["pose"] != "standing" or e["shots"] >= ROOM_STAND_FROM}
    return {"at": sorted(at.values(), key=lambda e: -e["shots"])[:ROOM_AT_MOST], **peak,
            "crowd": "" if crowd.lower() in ("", "none", "no") else crowd}


def room_asks(needs: dict) -> dict:
    """The questions a place's needs make of its drawing, by key, each with the words that ask a drawing for it."""
    q = {}
    for i, e in enumerate(needs.get("at") or ()):
        q[f"at{i}"] = (ROOM_ASK[e["pose"]].format(at=repr(e["at"])), ROOM_WANT[e["pose"]].format(at=repr(e["at"])))
    if needs.get("lying", 0) >= 2:
        q["lying"] = (ROOM_ASK_LYING.format(n=needs["lying"]),
                      f"{needs['lying']} separate single beds or cots, each open above, no bunk bed")
    if needs.get("sitting", 0) >= 2:
        q["sitting"] = (ROOM_ASK_SITTING.format(n=needs["sitting"]), f"seats for {needs['sitting']} people")
    for i, t in enumerate(needs.get("things") or ()):
        q[f"thing{i}"] = (ROOM_ASK_THING.format(thing=t), f"{t}, whole and clear to see, a main thing of the place")
    if needs.get("open"):                   # (in the open there is floor enough: only what must be there is asked)
        return {k: v for k, v in q.items() if k.startswith(("thing", "at"))}
    if needs.get("people", 0) >= ROOM_FLOOR_FROM or needs.get("crowd"):
        c = f" and a crowd ({needs['crowd']})" if needs.get("crowd") else ""
        q["floor"] = (ROOM_ASK_FLOOR.format(n=max(needs.get("people", 0), 1), crowd=c),
                      f"open floor for {max(needs.get('people', 0), 1)} people{c} to stand")
    return q


def room_for(picture, needs: dict, ask) -> dict:
    """Whether a place's drawing has room for what its story does there (room_needs), asked of the drawing before
    anything is built from it: -> {"lacks": [the words that ask a drawing for each thing it lacks], "asked": {key:
    {"q", "a", "ok"}}}. An answer that is no answer counts as there (a check that cannot tell stops nothing). The
    quarters' first drawing had one two-tier bunk for three people who lie down there: seven of its ten scenes used
    the bed, two stood a man inside it and three stopped after 25 minutes of staging each (12-07)."""
    q = room_asks(needs)
    if not q:
        return {"lacks": [], "asked": {}}
    a = ask([{"id": "room", "image": str(picture), "ask": {k: ROOM_HEAD + v[0] + ROOM_TAIL for k, v in q.items()},
              "max_new_tokens": 120}]).get("room") or {}
    asked = {k: {"q": v[0], "a": str(a.get(k) or "").strip(),
                 "ok": not re.match(r"\W*no\b", str(a.get(k) or "").strip(), re.I)} for k, v in q.items()}
    return {"lacks": [q[k][1] for k, r in asked.items() if not r["ok"]], "asked": asked}


def main():
    import characters as CH
    if sys.argv[1] == "--sheet":             # concept.py --sheet PICTURE OUT.json: what a place's world sheet shows
        try:
            res = read_sheet(Path(sys.argv[2]), CH.vl_ask, inside="--inside" in sys.argv)
        finally:
            CH.vl_close()
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1))
        print(json.dumps({"shows": len(res["shows"])}))
        sys.exit(0 if res["shows"] else 1)
    if sys.argv[1] == "--shown":             # concept.py --shown SHEET.png SHEET.json OUT.json: where a place in
        try:                                 # the open's drawing has each thing it was read to show
            res = shown_boxes(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()).get("shows") or [], CH.vl_ask,
                              fixed_names(json.loads(Path(sys.argv[5]).read_text())) if len(sys.argv) > 5 else ())
        finally:
            CH.vl_close()
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
        print(json.dumps({"shown": len(res["shown"])}))
        sys.exit(0 if res["shown"] else 1)
    if sys.argv[1] == "--held":              # concept.py --held SHEET THINGS.json OUT.json: what holds each up
        try:
            res = held_by(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), CH.vl_ask)
        finally:
            CH.vl_close()
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
        print(json.dumps({"held": {k: v["held"] for k, v in res.items()}}))
        sys.exit(0)
    if sys.argv[1] == "--face":              # concept.py --face CLOSE.png OUT.json: a made figure's eyes
        try:
            res = face_seen(Path(sys.argv[2]), CH.vl_ask)
        finally:
            CH.vl_close()
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        sys.exit(0)
    if sys.argv[1] == "--room-for":          # concept.py --room-for SHEET NEEDS.json OUT.json: room for its story
        try:
            res = room_for(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), CH.vl_ask)
        finally:
            CH.vl_close()
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
        print(json.dumps({"lacks": res["lacks"]}))
        sys.exit(0)
    if sys.argv[1] == "--set-seen":          # concept.py --set-seen SET_UE_DIR SHEET.json OUT.json: the drawing's
        pics = sorted(Path(sys.argv[2]).glob("*_wide_*.png"))   # things looked for in the built set
        things = sheet_things(json.loads(Path(sys.argv[3]).read_text()).get("shows"))
        try:
            res = set_seen(pics, things, CH.vl_ask)
        finally:
            CH.vl_close()
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        sys.exit(0)
    if sys.argv[1] == "--set-like":          # concept.py --set-like SHEET.png SET_DIR LIBRARY OUT_DIR OUT.json
        sd = Path(sys.argv[3])
        rep = json.loads((sd / "place_build_report.json").read_text())
        # (a world in the open has no measured blocks: the boxes its things were cut from, place_build cut_blocks)
        bl = rep.get("blocks") or rep.get("cut_blocks") or {}
        st = model_stills(json.loads((sd / "spec.json").read_text()), bl, Path(sys.argv[4]))
        try:
            res = set_like(Path(sys.argv[2]), bl, st, CH.vl_ask, Path(sys.argv[5]))
        finally:
            CH.vl_close()
        Path(sys.argv[6]).write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        sys.exit(0)
    if sys.argv[1] == "--bare":              # concept.py --bare SHEET SHEET.json: where a room's sheet shows its surfaces bare
        try:
            res = read_bare(Path(sys.argv[2]), CH.vl_ask)
        finally:
            CH.vl_close()
        js = Path(sys.argv[3])
        js.write_text(json.dumps(dict(json.loads(js.read_text()), bare=res), indent=1))
        print(json.dumps(res))
        sys.exit(0)
    if sys.argv[1] == "--props":             # concept.py --props SHEET SPEC OUT.json: each piece's own picture in it
        spec = json.loads(Path(sys.argv[3]).read_text())
        try:
            res = sheet_props(Path(sys.argv[2]), spec.get("sheet", spec), remembering(CH.vl_ask, Path(sys.argv[2])),
                              Path(sys.argv[4]).with_suffix(""))
        finally:
            CH.vl_close()
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
        print(json.dumps({"cut": len(res)}))
        sys.exit(0)
    if sys.argv[1] == "--recut":             # concept.py --recut SHEET CUTS_DIR: the cuts covered by outlines
        print(json.dumps({"recut": recut(Path(sys.argv[2]), Path(sys.argv[3]))}))
        sys.exit(0)
    if sys.argv[1] == "--clean":             # concept.py --clean PICTURE: exit 0 when it shows one bare wall only
        try:
            r = CH.vl_ask([{"id": "c", "image": sys.argv[2], "max_new_tokens": 4, "ask": {"other": CLEAN_ASK}}])
        finally:
            CH.vl_close()
        ans = str((r.get("c") or {}).get("other") or "").strip().lower()
        print(json.dumps({"picture": sys.argv[2], "other_things": ans}))
        sys.exit(0 if ans.startswith("n") else 1)
    if sys.argv[1] == "--nobody":            # concept.py --nobody PICTURE: exit 0 when it shows nobody
        try:
            r = CH.vl_ask([{"id": "c", "image": sys.argv[2], "max_new_tokens": 4, "ask": {"who": NOBODY_ASK}}])
        finally:
            CH.vl_close()
        ans = str((r.get("c") or {}).get("who") or "").strip().lower()
        print(json.dumps({"picture": sys.argv[2], "someone": ans}))
        sys.exit(0 if ans.startswith("n") else 1)
    if sys.argv[1] == "--alone":             # concept.py --alone PICTURE NAME: exit 0 when it shows that thing alone
        try:
            r = CH.vl_ask([{"id": "c", "image": sys.argv[2], "max_new_tokens": 4,
                            "ask": {"more": ALONE_ASK.format(n=sys.argv[3])}}])
        finally:
            CH.vl_close()
        ans = str((r.get("c") or {}).get("more") or "").strip().lower()
        fix = None
        if ans.startswith("y") and len(sys.argv) > 4 and Path(sys.argv[4]).exists():
            # (what came with it, and where that is in the cut it was drawn from: covered there for the next drawing)
            try:
                w = CH.vl_ask([{"id": "w", "image": sys.argv[2], "max_new_tokens": 12,
                                "ask": {"what": ALONE_WHAT_ASK.format(n=sys.argv[3])}}])
                other = re.sub(r"[^a-z \-]", "", str((w.get("w") or {}).get("what") or "").strip().lower()).strip()[:40]
                if other:
                    b_ = CH.vl_ask([{"id": "b", "image": sys.argv[4], "max_new_tokens": 30,
                                     "ask": {"box": BOX_ASK.format(n=other)}}])
                    fix = alone_fix(Path(sys.argv[4]), other, box_of((b_.get("b") or {}).get("box")))
            except Exception as e:               # (not found: the next drawing is from the cut as it was)
                fix = {"error": f"{type(e).__name__}: {e}"}
            finally:
                CH.vl_close()
        print(json.dumps({"picture": sys.argv[2], "name": sys.argv[3], "more": ans, "fix": fix}))
        sys.exit(1 if ans.startswith("y") else 0)
    if sys.argv[1] == "--map":               # concept.py --map MAP.png PLACES.json OUT.json [KEY.png]: a ground map read
        sys.path.insert(0, str(HERE.parent / "places"))
        import numpy as np
        from PIL import Image
        import ground_map as GM
        places = json.loads(Path(sys.argv[3]).read_text()).get("land_places") or {}
        try:
            # (KEY.png: the map with its water painted the key colour by the edit model; without it the judge's outline)
            key = sys.argv[5] if len(sys.argv) > 5 and Path(sys.argv[5]).exists() else None
            got = GM.read_map(sys.argv[2], places, CH.vl_ask, rgb=np.asarray(Image.open(sys.argv[2]).convert("RGB")),
                              key_rgb=np.asarray(Image.open(key).convert("RGB")) if key else None)
        finally:
            CH.vl_close()
        Path(sys.argv[4]).write_text(json.dumps(got, indent=1))
        print(json.dumps({"water_share": (got["water"] or {}).get("share", 0.0), "water_from": got["water_from"],
                          "places": len(got["places"]),
                          "of": len(places)}))
        sys.exit(0)
    concept, spec_p, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    try:
        spec = json.loads(spec_p.read_text())
        res = read(concept, spec, CH.vl_ask)
        if res["space"] in ("room", "outdoors"):   # (a cockpit is one piece made from the whole picture)
            kinds = sorted(json.loads((HERE.parent / "places" / "piece_kinds.json").read_text())["kinds"])
            tag = re.sub(r"[^a-z0-9]+", "_", str(spec.get("place") or out.stem).lower()).strip("_")[:24]
            pieces_from(concept, spec, res, CH.vl_ask, out.parent / "concept_crops", tag, kinds)
    finally:
        CH.vl_close()
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"space": res["space"], "seen": len(res["seen"]),
                      "in_picture": sum(v["in_picture"] for v in res["spec"].values()), "of": len(res["spec"])}))


if __name__ == "__main__":
    main()
