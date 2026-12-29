"""A place in the open built where its drawing has it (12-27).

The world of a place in the open was laid out by the directing model from the lines its drawing was read into
("Left stone building; 1; near left; about 12 m wide"): where "near left" is, how far "middle distance" lies and
what stands between were its guess. A street drawn open to far hills, a building on each side, had a wall built
straight across it, its houses hidden behind that wall and its flanking buildings behind the eye. A room has been
laid out by its drawing's measure since 12-04; this is the same for the open.

The measure (img3d/concept_depth.py shown_places, of the boxes scenes/concept.py shown_boxes finds) is in the eye's
own frame: x to its right, y ahead of it, on the ground. The world's frame is the plan's: the drawing seen from the
south looking north, the stage's middle at 0, 0, and the eye EYE_BACK_M south of it (sets/place_build.py
OPEN_EYE_BACK_M, which stands the place's measured things by the same rule).

- lines():   the drawing's lines for the plan's writer, each with where it stands in metres
- sight():   how far the drawing's view is open, way by way, in words
- fit():     each part written for a measured line set where that line was measured
- faults():  a part the drawing does not show standing in the drawing's open view
"""
from __future__ import annotations

import math
import re

# how the measure is used, for the record (a plan made before is not asked for anew by it: world_plan.inputs_key). 2: steps and an arcade are kinds of their own; 3: the far land's lines are named as such; 4: a footprint clear of the open view, steps climbing as drawn; 5: what is built in full is the director's choice; 6: a measure is believed by its line's own size
DRAWN_REV = 6
EYE_BACK_M = 3.0             # the drawing's eye stands this far south of the stage's middle
TALL_M = 1.6                 # a part at least this high closes a view
SIGHT_KEEP = 0.75            # ... when it stands nearer the eye than this share of how far the view is open there
SIGHT_FREE_M = 60.0          # a view open to the horizon is kept open this far
SIZED = ("building", "block", "tent", "steps", "arcade")     # the kinds a measure gives a footprint and a height
PLACED = ("tree", "pole", "bench", "table", "barrel", "jars", "beast", "stack", "sheaf", "cart", "rocks")
LEAST_M = 0.4
TWICE_SHARE = 0.3            # a part this much of whose footprint lies on a measured thing's is that thing again
MIDDLE_M = 2.0               # nothing is set down this near the stage's middle: the people's own room (the plan's
#                              rule, world_plan.faults: a part moved into it was a fault no answer could mend)


SAID_OFF = 3.0               # a thing measured this many times bigger or smaller than its own line says it is was
#                              not measured: its box held something else, or its drawing's ground is no plane


def said_size(line) -> float | None:
    """The largest size in metres a drawing's line gives its thing ("about 12 m wide x 8 m high" -> 12; "0.5-0.8 m
    high" -> 0.8), None when it gives none."""
    part = [x for x in str(line).split(";")][2:]
    got = []
    for x in part:
        if re.search(r"\d\s*m\b", x):
            got += [float(v) for v in re.findall(r"\d+(?:\.\d+)?", x)]
    return max(got) if got else None


def trusted(t: dict, said) -> bool:
    """Is a thing's measure to be believed: within SAID_OFF of the size its own line says. One whose line says no
    size cannot be checked and is not believed: a night field's posts measured 31 m wide and its hut 17 by 36 m,
    on a drawing whose rough ground fitted no plane (12-27)."""
    if not said or said <= 0:
        return False
    big = max(float(t["x"][1]) - float(t["x"][0]), float(t["top_m"]))
    return said / SAID_OFF <= big <= said * SAID_OFF


def in_plan(measured: dict | None, shows: list | None = None) -> dict:
    """The measure in the plan's frame (y from the stage's middle, not from the eye), of the things whose measure is
    to be believed (trusted; every thing when no lines are given). A thing reaches no farther back than it is wide
    or its line says it is big: its box's far points are what stands behind it (a campfire measured 12 m deep, a
    crate 7), and how deep a thing seen from the front is cannot be seen."""
    if not isinstance(measured, dict):
        return {}
    out = dict(measured, drawn_rev=DRAWN_REV)
    things, left = [], []
    for t in measured.get("things") or []:
        if len(t.get("x") or []) != 2 or len(t.get("y") or []) != 2:
            continue
        said = said_size(shows[t["line"]]) if shows is not None and 0 <= int(t["line"]) < len(shows) else None
        if shows is not None and not trusted(t, said):
            left.append(int(t["line"]))
            continue
        y0, y1 = float(t["y"][0]) - EYE_BACK_M, float(t["y"][1]) - EYE_BACK_M
        deep = max(float(t["x"][1]) - float(t["x"][0]), said or 0.0, LEAST_M)
        things.append(dict(t, y=[round(y0, 2), round(min(y1, y0 + deep), 2)]))
    out["things"] = things
    if left:
        out["unsure"] = sorted(set(left) - {int(t["line"]) for t in things})
    return out


def by_line(measured: dict) -> dict:
    """{line: its measured things, from west to east}."""
    out = {}
    for t in measured.get("things") or []:
        out.setdefault(int(t["line"]), []).append(t)
    return {k: sorted(v, key=lambda t: t["x"][0]) for k, v in out.items()}


def _where(t: dict) -> str:
    cut = str(t.get("cut") or "")
    w = (f"from x {t['x'][0]:+.1f} to x {t['x'][1]:+.1f}, its near side at y {t['y'][0]:+.1f}, "
         f"reaching back to y {t['y'][1]:+.1f}, {max(LEAST_M, float(t['top_m'])):.1f} m high")
    more = [x for x in (f"climbing toward the {t['rise']}" if t.get("rise") else "",
                        "taller than that: the drawing's top edge cuts it" if "T" in cut else "",
                        "running on west past the drawing's edge" if "L" in cut else "",
                        "running on east past the drawing's edge" if "R" in cut else "") if x]
    return w + (" (" + "; ".join(more) + ")" if more else "")


def lines(shows: list, measured: dict) -> list:
    """The drawing's lines, numbered, each with where it was measured: one measure for each of the thing the line
    counts. A line that is a part of another's thing says so; one whose box shows only ground, water or sky, or
    that the drawing was not found to hold, stands as it was read."""
    m = by_line(measured)
    part = {int(p["line"]): int(p["of"]) for p in measured.get("parts") or []}
    far = {int(v) for v in measured.get("far") or []}
    out = []
    for i, ln in enumerate(shows or []):
        s = f"{i + 1}. {ln}"
        if i in part and i not in m:
            s += f" | a part of line {part[i] + 1}'s thing: build no part of its own for it"
        elif i in m:
            s += " | MEASURED: " + " | and: ".join(_where(t) for t in m[i])
        elif i in far:
            s += (" | FAR OFF, part of the far land, which is laid for you from the drawing: build no part for it "
                  "(only a far village or town is yours, as a \"town\")")
        out.append(s)
    return out


def sight(measured: dict) -> str:
    """How far the drawing's view is open at a standing person's height, way by way from its eye, in words."""
    rows = []
    for s in measured.get("sight") or []:
        a, b = s["deg"]
        side = lambda v: f"{abs(v):g} degrees {'west' if v < 0 else 'east'} of north" if v else "due north"   # noqa: E731
        rows.append(f"between {side(a)} and {side(b)}: " + (f"open for {s['open_m']:g} m" if s.get("open_m")
                                                              else "open to the horizon"))
    if not rows:
        return ""
    return (f"The drawing's eye stands at x 0, y {-EYE_BACK_M:g}, looking north. Its view at a standing person's "
            "height, way by way: " + "; ".join(rows) + ". Nothing but what the drawing shows there stands in that "
            "view nearer than that: what the story has and the drawing does not show stands beside the view, west "
            "or east of all of it, or south of the eye.\n")


# What of a place is built in full and what is only its background is the director's to say, place by place (user,
# 12-27: "make that photo/place specific/dynamic and maybe lean on the director"): one street's main building stood
# 9 m off and a harbour's quay 40; a reach fixed in metres, and "the six nearest new things", made a street's pots
# and shrubs and left out the building its scene is played before.
CHOICE_ASK = """You are directing a film scene set in the place "{place}".
What the story says of the place: {words}
The place has been drawn and its drawing measured. It shows these things. For each: how far it stands from where the
people stand, how wide and how high it is, and how much of the picture it fills.
{rows}
Decide, for THIS place and what happens in it, how each is to be built:
- "build": the things that are the place itself: what the people act at, on, in or beside, and what a camera turning
  about among them would plainly see as a thing of its own. Each is built in full as its own model, whole from every
  side. The most important first, at most {most}.
- "background": the things only seen behind the place: never reached, never acted at, right as plain masses.
Every number goes in exactly one of the two lists.
Answer with one JSON object and nothing else: {{"build": [numbers], "background": [numbers]}}"""
BUILD_MOST = 8               # how many things of one place are built in full (each is drawn and shaped: minutes)


def choice_rows(shows: list, measured: dict) -> dict:
    """{line: its row for the director}: each measured line, all the line's things together."""
    out = {}
    for ln, ts in sorted(by_line(measured).items()):
        if ln >= len(shows or []):
            continue
        near = min(math.hypot((t["x"][0] + t["x"][1]) / 2, max(0.0, t["y"][0])) for t in ts)
        wide = max(t["x"][1] - t["x"][0] for t in ts)
        high = max(float(t["top_m"]) for t in ts)
        share = sum((t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]) for t in ts if len(t.get("box") or []) == 4)
        out[ln] = (f"{ln + 1}. {str(shows[ln]).split(';')[0].strip()}" + (f" ({len(ts)} of them)" if len(ts) > 1 else "")
                   + f": {near:.0f} m off, {max(wide, LEAST_M):.1f} m wide, {max(high, LEAST_M):.1f} m high, "
                     f"{max(1, round(100 * share))}% of the picture")
    return out


def choice_ask(place: str, words: str, shows: list, measured: dict) -> str:
    rows = choice_rows(shows, measured)
    return CHOICE_ASK.format(place=place, words=words, rows="\n".join(rows.values()), most=BUILD_MOST) if rows else ""


def choice_of(answer, measured: dict):
    """{"build": [lines, the most important first], "background": [lines]} from the director's answer (a dict), kept
    to the measured lines, each once, at most BUILD_MOST built; None when it is no such answer. A line it left out
    is background."""
    if not isinstance(answer, dict) or not isinstance(answer.get("build"), list):
        return None
    have = set(by_line(measured))
    build = []
    for v in answer["build"]:
        if _num(v) and int(v) - 1 in have and int(v) - 1 not in build:
            build.append(int(v) - 1)
    build = build[:BUILD_MOST]
    return {"build": build, "background": sorted(have - set(build))}


def lines_lacking(plan: dict, measured: dict, n_lines: int) -> list:
    """The lines built in full (built_lines) that no part of the plan is "of": what a plan lacks of its drawing.
    None lacking, the plan holds the place whole, however its answer ended."""
    have = {_of(p, n_lines) for p in plan.get("parts") or [] if isinstance(p, dict)}
    return [ln for ln in built_lines(measured) if ln not in have]


def built_lines(measured: dict):
    """The lines built in full, the most important first: the director's choice, or (no choice made) every measured
    line, the nearest first."""
    ch = measured.get("choice")
    if isinstance(ch, dict) and isinstance(ch.get("build"), list):
        return [int(v) for v in ch["build"]]
    m = by_line(measured)
    return sorted(m, key=lambda ln: min(math.hypot((t["x"][0] + t["x"][1]) / 2, max(0.0, t["y"][0])) for t in m[ln]))[:BUILD_MOST]


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _of(p: dict, n_lines: int):
    v = p.get("of")
    return int(v) - 1 if _num(v) and 1 <= int(v) <= n_lines else None


def _open_far(sg: list, x: float, y: float):
    """(how far off the point is from the eye, how far the drawing's view is open that way), or None for a point
    behind the eye or outside the drawing's view."""
    ye = y + EYE_BACK_M
    if ye <= 0.2:
        return None
    b, r = math.degrees(math.atan2(x, ye)), math.hypot(x, ye)
    for s_ in sg:
        if s_["deg"][0] <= b < s_["deg"][1]:
            return r, (float(s_["open_m"]) if s_.get("open_m") else SIGHT_FREE_M)
    return None


def _in_view(rect, sg: list) -> int:
    """How many of a footprint's points stand in the drawing's open view (nearer than SIGHT_KEEP of how far it is
    open there)."""
    x0, x1, y0, y1 = rect
    n = 0
    for i in range(5):
        for j in range(5):
            got = _open_far(sg, x0 + (x1 - x0) * i / 4, y0 + (y1 - y0) * j / 4)
            n += bool(got and got[0] < SIGHT_KEEP * got[1])
    return n


TRIM_STEP_M = 0.25
TRIM_LEAST_M = 1.0           # a footprint is not cut narrower or shallower than this to clear a view


def clear_of_view(rect, sg: list, again: int = 2, least: tuple = (TRIM_LEAST_M, TRIM_LEAST_M)):
    """A measured footprint (x0, x1, y0, y1) drawn back out of the drawing's open view: one of its west side, its
    east side or its near side moved in until none of it stands in the view, the one that leaves most of it; where
    no one side clears it, the best of them and then another. Never narrower or shallower than `least` (its kind's
    own least size, where it has one). The
    view is read off the drawing way by way and is the surer measure of the two."""
    sg = [s_ for s_ in sg if len(s_.get("deg") or []) == 2]
    rect = tuple(float(v) for v in rect)
    if not sg or not _in_view(rect, sg):
        return rect
    tried = []
    for side in range(3):
        cur = rect
        while _in_view(cur, sg):
            x0, x1, y0, y1 = cur
            nxt = ((x0 + TRIM_STEP_M, x1, y0, y1), (x0, x1 - TRIM_STEP_M, y0, y1), (x0, x1, y0 + TRIM_STEP_M, y1))[side]
            if nxt[1] - nxt[0] < least[0] or nxt[3] - nxt[2] < least[1]:
                break
            cur = nxt
        tried.append((_in_view(cur, sg), -(cur[1] - cur[0]) * (cur[3] - cur[2]), cur))
    left, _, best = min(tried)
    if left and again and best != rect:
        best = clear_of_view(best, sg, again - 1, least)
    return tuple(round(v, 2) for v in best)


def _near_middle(x0: float, x1: float, y0: float, y1: float) -> bool:
    """Does a footprint come within MIDDLE_M of the stage's middle?"""
    return math.hypot(max(x0, min(0.0, x1)), max(y0, min(0.0, y1))) < MIDDLE_M


def _plain(name) -> str:
    w = [x[:-1] if x.endswith("s") and len(x) > 3 else x for x in "".join(
        c if c.isalnum() else " " for c in str(name or "").lower()).split()]
    return " ".join(w)


def name_lines(plan: dict, shows: list) -> int:
    """A part written with no "of" that is named as a line of the drawing is (its name the line's own, word for
    word, but for a plural) is that line's: "of" is set. The writer left "of" off every part of one answer, and each
    measured thing was then a thing "the drawing does not show" (12-27). -> how many were set."""
    by = {}
    for i, ln in enumerate(shows or []):
        by.setdefault(_plain(str(ln).split(";")[0]), i)
    by.pop("", None)
    n = 0
    for p in plan.get("parts") or []:
        if isinstance(p, dict) and p.get("of") is None and not p.get("_land") and _plain(p.get("name")) in by:
            p["of"] = by[_plain(p.get("name"))] + 1
            n += 1
    return n


PLACE_SLACK_M = 0.5          # a part's middle this near a measure's footprint stands in it
PLACE_TALL = 2.5             # ... and is that thing when neither is this many times as high as the other


def place_lines(plan: dict, measured: dict, n_lines: int) -> int:
    """A part written with no "of" whose middle stands in a measured thing's own footprint, and about as high, is
    that thing: "of" is set to its line. Each measure takes one part, the one most like it on the ground; a part in two
    footprints (a donkey before a temple) is the smaller one's. A writer given every measure wrote each thing at
    its measured place and left "of" off all of them, under names of its own ("temple front" for the drawing's
    "Temple-front building with columns and wooden door"): nothing was fitted or made to order, and the temple was
    then "a thing the drawing does not show" in its own view (12-28). -> how many were set."""
    ms = [t for t in measured.get("things") or [] if isinstance(t, dict) and len(t.get("x") or []) == 2
          and len(t.get("y") or []) == 2 and _num(t.get("line")) and 0 <= int(t["line"]) < n_lines]
    taken = {}                                   # (line -> how many of its measures are spoken for already)
    for p in plan.get("parts") or []:
        if isinstance(p, dict) and _of(p, n_lines) is not None:
            taken[_of(p, n_lines)] = taken.get(_of(p, n_lines), 0) + 1
    free = []
    for ln in sorted({int(t["line"]) for t in ms}):
        mine = sorted((t for t in ms if int(t["line"]) == ln), key=lambda t: t["x"][0])
        free += mine[taken.get(ln, 0):]
    area = lambda t: (t["x"][1] - t["x"][0]) * (t["y"][1] - t["y"][0])          # noqa: E731
    want = {}                                    # (measure -> [(how far from its middle, part)])
    for p in plan.get("parts") or []:
        if not isinstance(p, dict) or p.get("_land") or p.get("of") is not None or p.get("kind") not in SIZED + PLACED:
            continue
        sp = _span(p)
        if not sp:
            continue
        cx, cy, top = (sp[0] + sp[1]) / 2, (sp[2] + sp[3]) / 2, sp[4]
        inn = [t for t in free if t["x"][0] - PLACE_SLACK_M <= cx <= t["x"][1] + PLACE_SLACK_M
               and t["y"][0] - PLACE_SLACK_M <= cy <= t["y"][1] + PLACE_SLACK_M
               and _num(t.get("top_m")) and t["top_m"] > 0 and top > 0
               and max(top / t["top_m"], t["top_m"] / top) < PLACE_TALL]
        if inn:
            t = min(inn, key=area)
            # (the part most like it on the ground first, then the nearest its middle: a tree standing in a
            # colonnade's footprint, nearer its middle than the colonnade the writer wrote, was taken for it)
            ov = max(0.0, min(sp[1], t["x"][1]) - max(sp[0], t["x"][0])) * max(0.0, min(sp[3], t["y"][1]) - max(sp[2], t["y"][0]))
            like = ov / max(1e-9, (sp[1] - sp[0]) * (sp[3] - sp[2]) + area(t) - ov)
            want.setdefault(id(t), []).append(
                (-round(like, 3), math.hypot(cx - (t["x"][0] + t["x"][1]) / 2, cy - (t["y"][0] + t["y"][1]) / 2), id(p), p, t))
    n = 0
    for got in want.values():
        _, _, _, p, t = min(got, key=lambda g: g[:3])
        p["of"] = int(t["line"]) + 1
        n += 1
    return n


def fit(plan: dict, measured: dict, n_lines: int, ranges: dict | None = None) -> list:
    """Each part written for a measured line ("of": the line's number) is set where the line was measured: the
    k-th such part from the west on the k-th measure from the west. A footprint and a height for the kinds that
    have them (SIZED); the place alone for a single standing thing (PLACED). What the drawing's edge cuts keeps the
    side it shows and its written size beyond it; what its top cuts is no lower than written. A thing measured in
    the stage's own middle is left where the writer put it. -> what was moved."""
    m = by_line(measured)
    build = built_lines(measured)
    said, parts = [], [p for p in plan.get("parts") or [] if isinstance(p, dict)]
    for ln, ms in m.items():
        mine = sorted((p for p in parts if _of(p, n_lines) == ln and isinstance(p.get("at"), list)
                       and len(p["at"]) >= 2 and all(_num(v) for v in p["at"][:2])), key=lambda p: p["at"][0])
        for p, t in zip(mine, ms):
            was = [round(float(v), 1) for v in p["at"][:2]]
            x0, x1, y0, y1 = float(t["x"][0]), float(t["x"][1]), float(t["y"][0]), float(t["y"][1])
            cut, top = str(t.get("cut") or ""), float(t["top_m"])
            z = float(p["at"][2]) if len(p["at"]) > 2 and _num(p["at"][2]) else 0.0
            sz = p.get("size_m")
            if p.get("kind") in SIZED and isinstance(sz, list) and len(sz) == 3 and all(_num(v) and v > 0 for v in sz):
                w = max(LEAST_M, x1 - x0, float(sz[0]) if ("L" in cut) != ("R" in cut) else 0.0)
                cx = x1 - w / 2 if "L" in cut and "R" not in cut else x0 + w / 2 if "R" in cut and "L" not in cut \
                    else (x0 + x1) / 2
                # (a face seen straight on shows no depth: its own as written, but no deeper than it is seen to be
                # wide, where the picture shows all its width. A column measured 0.4 m wide kept a written depth
                # of 16.8 m and stood a wall along a portico, 12-28)
                own = float(sz[1]) if ("L" in cut or "R" in cut) else min(float(sz[1]), max(LEAST_M, x1 - x0))
                dp = max(LEAST_M, y1 - y0, own)
                h = max(top, float(sz[2])) if "T" in cut else max(LEAST_M, top)
                # (within its kind's own sizes: a house measured 2.48 m wide, under a building's least, was a
                # fault no answer could mend, the measure setting it again each time)
                rg = (ranges or {}).get(p.get("kind")) or {}
                w, dp, h = (min(max(v, rg[k][0]), rg[k][1]) if k in rg else v for k, v in (("w", w), ("d", dp), ("h", h)))
                if "L" in cut and "R" not in cut:
                    cx = x1 - w / 2
                elif "R" in cut and "L" not in cut:
                    cx = x0 + w / 2
                cy = y0 + dp / 2
                if h >= TALL_M and not t.get("rise"):      # (what climbs is low at its near side: it closes no view)
                    # (kept out of the drawing's own open view: its box held a bush before it or the road beside
                    # it, and a building measured so stood across the street its drawing shows open)
                    r0 = (cx - w / 2, cx + w / 2, cy - dp / 2, cy + dp / 2)
                    r1 = clear_of_view(r0, measured.get("sight") or [], least=(
                        max(TRIM_LEAST_M, rg["w"][0] if "w" in rg else 0.0), max(TRIM_LEAST_M, rg["d"][0] if "d" in rg else 0.0)))
                    if r1 != r0:
                        cx, w, cy, dp = (r1[0] + r1[1]) / 2, r1[1] - r1[0], (r1[2] + r1[3]) / 2, r1[3] - r1[2]
                if _near_middle(cx - w / 2, cx + w / 2, cy - dp / 2, cy + dp / 2):
                    continue
                # (what hangs in the air ends at its measured top: hung at or over that top, it is as thick as it
                # was written and hangs under it. Roof beams written 4.2 m up and measured 4.23 m high were given
                # all 4.23 m from there, a block as big as a house in the sky over a temple court, 12-28)
                if z > 0 and h - z <= LEAST_M:
                    thick = min(float(sz[2]), h)
                    z = round(max(0.0, h - thick), 2)
                    h = z + thick
                p["size_m"] = [round(w, 2), round(dp, 2), round(h - z, 2)]
                p["at"] = [round(cx, 2), round(cy, 2), z]
                if p.get("kind") == "steps" and t.get("rise"):
                    p["up"] = t["rise"]                 # (climbing the way the drawing has it climb)
            elif p.get("kind") in PLACED:
                # (its place alone: how high such a thing may be is its kind's own rule, kept as written)
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                if _near_middle(cx, cx, cy, cy):
                    continue
                p["at"] = [round(cx, 2), round(cy, 2)] + list(p["at"][2:])
            else:
                continue
            p["_measured"] = True
            if ln in build:
                # (its own cut of the drawing: what it is made from, whatever its kind, sets/place_build.py
                # world_props; and how much the director made of it, for which is made first)
                p["_box"] = [round(float(v), 4) for v in t["box"]]
                p["_build"] = build.index(ln) + 1
                # (and the cuts of what the measure found to be parts of it, flat on it: a doorway, a window. A piece
                # of the story drawn there is in its model already: sets/place_build.py parts_of_made)
                mine = [q["box"] for q in measured.get("parts") or [] if int(q.get("of", -1)) == ln and len(q.get("box") or []) == 4]
                if mine:
                    p["_parts"] = mine
            now = [round(float(v), 1) for v in p["at"][:2]]
            if math.hypot(now[0] - was[0], now[1] - was[1]) >= 1.0:
                said.append(f'"{p.get("name") or p.get("kind")}" set where the drawing has it: {was} -> {now}')
    return said + spots_clear(plan)


HOLDS_LEAST = 2              # a part with this many measured things standing in it is their structure
SPOT_OFF_M = 0.6             # a spot moved out of a measured part stands this far from its side


def spots_clear(plan: dict) -> list:
    """A spot (where one of the place's own things stands) that a measured part now stands on is moved to that
    part's nearest side that is on the stage, SPOT_OFF_M off it. The part is where the drawing has it; the spot was
    the writer's guess, and left inside the part it was a fault that cost the part: a building and its steps were
    left out of their set for it. -> what was moved."""
    st = plan.get("stage_m") or [14, 14]
    hw, hd = float(st[0]) / 2, float(st[1]) / 2
    said = []
    for sid, sp in (plan.get("spots") or {}).items():
        at = sp.get("at") if isinstance(sp, dict) else None
        if not (isinstance(at, list) and len(at) >= 2 and all(_num(v) for v in at[:2])):
            continue
        for p in plan.get("parts") or []:
            fp = _span(p) if isinstance(p, dict) and p.get("_measured") and p.get("kind") in SIZED else None
            if not fp or not (fp[0] - 0.2 <= at[0] <= fp[1] + 0.2 and fp[2] - 0.2 <= at[1] <= fp[3] + 0.2):
                continue
            outs = [(fp[0] - SPOT_OFF_M, at[1]), (fp[1] + SPOT_OFF_M, at[1]), (at[0], fp[2] - SPOT_OFF_M), (at[0], fp[3] + SPOT_OFF_M)]
            outs = [q for q in outs if abs(q[0]) <= hw and abs(q[1]) <= hd and math.hypot(*q) >= MIDDLE_M]
            if outs:
                to = min(outs, key=lambda q: math.hypot(q[0] - at[0], q[1] - at[1]))
                said.append(f'spot "{sid}" moved from {[round(float(v), 1) for v in at[:2]]} to '
                            f'{[round(to[0], 1), round(to[1], 1)]}: "{p.get("name")}" stands there in the drawing')
                sp["at"] = [round(to[0], 2), round(to[1], 2)] + list(at[2:])
                at = sp["at"]
    return said


def _span(p: dict):
    """(x0, x1, y0, y1, top) of a part that stands at one place, or None."""
    at = p.get("at")
    if not (isinstance(at, list) and len(at) >= 2 and all(_num(v) for v in at[:2])):
        return None
    z = float(at[2]) if len(at) > 2 and _num(at[2]) else 0.0
    sz = p.get("size_m")
    if isinstance(sz, list) and len(sz) == 3 and all(_num(v) and v > 0 for v in sz):
        return (at[0] - sz[0] / 2, at[0] + sz[0] / 2, at[1] - sz[1] / 2, at[1] + sz[1] / 2, z + sz[2])
    h = p.get("height_m")
    if p.get("kind") == "pole" and isinstance(p.get("to"), list) and len(p["to"]) > 2 and _num(p["to"][2]):
        h = float(p["to"][2]) - z
    if _num(h):
        r = max(0.2, float(p.get("diameter_m") or 0.0) / 2, float(h) / 4 if p.get("kind") == "tree" else 0.0)
        return (at[0] - r, at[0] + r, at[1] - r, at[1] + r, z + float(h))
    return None


def view_faults(plan: dict, measured: dict, n_lines: int) -> list:
    """A part the drawing does not show (none of its measured lines') that stands at least TALL_M high in the
    drawing's own view, nearer the eye than the view is open there (SIGHT_KEEP of it): the drawing shows nothing
    there. Also an "of" that names no line. Each fault begins with its part's name (world_plan.without_faulty
    builds the plan without a part still at fault after the last ask, known by that)."""
    f = []
    sg = [s for s in measured.get("sight") or [] if len(s.get("deg") or []) == 2]
    m = by_line(measured)
    far_lines = {int(v) for v in measured.get("far") or []}
    held = [r for r in (_span(q) for q in plan.get("parts") or [] if isinstance(q, dict) and q.get("_measured")) if r]
    for i_, p in enumerate(plan.get("parts") or []):
        if not isinstance(p, dict) or p.get("_land"):
            continue
        name = p.get("name") or p.get("kind")
        if p.get("of") is not None and _of(p, n_lines) is None:
            f.append((i_, f'{name}: "of" is {p.get("of")!r}, no line of the drawing (1 to {n_lines})'))
            continue
        if _of(p, n_lines) in far_lines and p.get("kind") in SIZED:
            # (a block 80 m wide and 30 m high named for the drawing's far hills stood behind a street, a tan wall
            # across its sky, where the land's own rises already were)
            f.append((i_, f"{name}: is written for line {p['of']}, which is far off: the far land is laid from the "
                          f'drawing already, leave this part out (a far village or town is a "town")'))
            continue
        if p.get("_measured") or (_of(p, n_lines) in m and p.get("kind") not in SIZED + PLACED):
            continue
        sp = _span(p)
        # (what is low closes no view, but a structure the drawing does not show is not in its view at any height:
        # a flight of steps 6 m wide, written for the story's "temple steps", lay across the open street before the
        # eye, where the drawing has the steps at its temple, 12-28)
        if not sp or (sp[4] < TALL_M and p.get("kind") not in SIZED) or not sg:
            continue
        x0, x1, y0, y1, _ = sp
        # (what holds things the drawing was measured to show is their own structure, not a thing it does not show:
        # a colonnade's roof written over its measured columns, a pen round its measured animals. Left out, a
        # portico stood as two rows of bare columns under the sky, 12-28)
        if sum(1 for r in held if x0 <= (r[0] + r[1]) / 2 <= x1 and y0 <= (r[2] + r[3]) / 2 <= y1) >= HOLDS_LEAST:
            continue
        pts = [(x, y + EYE_BACK_M) for x in (x0, (x0 + x1) / 2, x1) for y in (y0, (y0 + y1) / 2, y1)]
        pts = [(x, y) for x, y in pts if y > 0.2]
        hit = None
        for x, y in pts:
            b, r = math.degrees(math.atan2(x, y)), math.hypot(x, y)
            for s in sg:
                if s["deg"][0] <= b < s["deg"][1]:
                    far = float(s["open_m"]) if s.get("open_m") else SIGHT_FREE_M
                    if r < SIGHT_KEEP * far and (hit is None or far - r > hit[1] - hit[0]):
                        hit = (r, far)
        if hit and _of(p, n_lines) is not None:
            # (a thing of the drawing the measure found no place for: left where it was written. Faulted, every part
            # of its name went with it when no answer mended it, the measured ones too)
            continue
        elif hit:
            f.append((i_, f"{name}: stands {hit[0]:.0f} m before the drawing's eye, where the drawing's view is open for "
                          f'{hit[1]:.0f} m and shows no such thing: if it is a thing of the drawing give it "of" (its '
                          f"line's number); if not, move it out of the view (west or east of all of it, or south of "
                          f"y {-EYE_BACK_M:g}) or leave it out"))
    return f


def faults(plan: dict, measured: dict, n_lines: int) -> list:
    """view_faults, in words alone."""
    return [t for _, t in view_faults(plan, measured, n_lines)]


def clear_view(plan: dict, measured: dict, n_lines: int) -> list:
    """The plan set right by the drawing without being asked for again: a part the drawing does not show standing in
    its open view, or written for its far land, is left out; an "of" that names no line is dropped. -> what was done.
    (Asked to mend one such part, the writer wrote the whole place anew: a harbour liked as it stood, its dock post
    3 m into the view, came back with other ships, 12-27.)"""
    got = view_faults(plan, measured, n_lines)
    parts = plan.get("parts") or []
    # a part the drawing does not show standing where a measured thing of the drawing stands is that thing written a
    # second time, from the story's words for it: left out (a roofed walkway was a line of the drawing, measured and
    # made from its cut; the writer built "roofed walkway east" too, a tiled block 12 m long through the same place)
    there = [_span(p) for p in parts if isinstance(p, dict) and p.get("_measured") and p.get("kind") in SIZED]
    there = [r for r in there if r]
    twice = []
    for i_, p in enumerate(parts):
        if not isinstance(p, dict) or p.get("_land") or p.get("_measured") or _of(p, n_lines) is not None \
                or any(i_ == k for k, _ in got):
            continue
        if p.get("kind") in PLACED:
            # (and a single thing the drawing does not show, written into the ground a measured building stands
            # on: two trees stood inside a colonnade, 12-28)
            r = _span(p)
            if r and any(q[0] <= (r[0] + r[1]) / 2 <= q[1] and q[2] <= (r[2] + r[3]) / 2 <= q[3] for q in there):
                twice.append((i_, f"{p.get('name') or p.get('kind')}: stands inside a thing the drawing shows, where it was "
                                  f"measured to stand: that thing written a second time"))
            continue
        if p.get("kind") not in SIZED:
            continue
        r = _span(p)
        if not r or r[4] < TALL_M:
            continue
        mine = max(1e-9, (r[1] - r[0]) * (r[3] - r[2]))
        over = max((max(0.0, min(r[1], q[1]) - max(r[0], q[0])) * max(0.0, min(r[3], q[3]) - max(r[2], q[2])) for q in there),
                   default=0.0)
        if over >= TWICE_SHARE * mine:
            twice.append((i_, f"{p.get('name') or p.get('kind')}: stands where a thing the drawing shows was measured to stand: "
                              f"that thing written a second time"))
    got = got + twice
    if not got:
        return []
    out, drop = [], set()
    for i_, text in got:
        if '"of" is' in text:
            parts[i_].pop("of", None)
        else:
            drop.add(i_)
            out.append(text.split(": if it is a thing")[0].split(": the far land")[0].split(": that thing")[0] + ": left out")
    plan["parts"] = [p for k, p in enumerate(parts) if k not in drop]
    return out


BIG_PIECE_M = 3.0            # a piece of the place this long or longer closes a view where it stands


def spots_out_of_view(plan: dict, measured: dict, big: list) -> list:
    """The spot of a big piece of the place (`big`: their ids) that stands in the drawing's open view is slid along
    the stage, west or east, whichever is nearer, to the first place out of that view: beside what the drawing
    shows closing it. A temple's doors, 6 m high, were given a spot by the writer in the middle of a street its
    drawing shows open to the hills (12-27). Where the drawing shows the piece itself, the builder stands it there
    after (sets/place_build.py measured_in_the_open). -> what was moved."""
    sg = [s_ for s_ in measured.get("sight") or [] if len(s_.get("deg") or []) == 2]
    st = plan.get("stage_m") or [14, 14]
    hw = float(st[0]) / 2 - 0.3
    said = []
    for sid in big:
        sp = (plan.get("spots") or {}).get(sid)
        at = sp.get("at") if isinstance(sp, dict) else None
        if not sg or not (isinstance(at, list) and len(at) >= 2 and all(_num(v) for v in at[:2])):
            continue
        seen = lambda x: (lambda g: bool(g and g[0] < SIGHT_KEEP * g[1]))(_open_far(sg, x, float(at[1])))   # noqa: E731
        if not seen(float(at[0])):
            continue
        for k in range(1, int(2 * hw / TRIM_STEP_M) + 2):
            to = next((x for x in (float(at[0]) - k * TRIM_STEP_M, float(at[0]) + k * TRIM_STEP_M)
                       if abs(x) <= hw and not seen(x) and math.hypot(x, float(at[1])) >= MIDDLE_M), None)
            if to is not None:
                said.append(f'spot "{sid}" moved from {[round(float(v), 1) for v in at[:2]]} to {[round(to, 1), round(float(at[1]), 1)]}: '
                            f"out of the drawing's open view")
                sp["at"] = [round(to, 2), float(at[1])] + list(at[2:])
                break
    return said


def fit_kept(before: dict, plan: dict, faults_of) -> list:
    """`plan` is `before` with its parts set where the drawing has them (fit). Where that made a fault the plan did not
    have (faults_of(plan) -> its faults: a part moved into the people's middle, a spot now inside a part), the moves
    are undone one at a time, the nearest the stage's middle first, the spots first of all, until it has none.
    -> the names put back. The parts are the same ones in the same order."""
    if faults_of(before) or not faults_of(plan):
        return []
    back = []
    if plan.get("spots") != before.get("spots"):
        plan["spots"] = before.get("spots")
        if not faults_of(plan):
            return ["the spots"]
        back.append("the spots")
    a, b = plan.get("parts") or [], before.get("parts") or []
    moved = [k for k in range(min(len(a), len(b))) if a[k] != b[k]]
    near = lambda k: math.hypot(*(a[k].get("at") or [9e9, 9e9])[:2]) if isinstance(a[k].get("at"), list) else 9e9  # noqa: E731
    for k in sorted(moved, key=near):
        a[k] = b[k]
        back.append(str(b[k].get("name") or b[k].get("kind")))
        if not faults_of(plan):
            break
    return back
