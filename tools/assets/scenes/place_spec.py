"""A place's spec written by the chapter's directing model (stdlib): what kind of room, its openings, the pieces every
plan phrase needs, their looks and stated relations, in the fixed schema place_spec/1; validated by code and re-asked
with the faults stated (never patched by hand); cached by the prompt.

    python tools/assets/scenes/place_spec.py PLAN SHOTS TIMELINE PLACE OUT.json [--cache DIR] [--url URL]

PLAN: the director's plan; SHOTS: the shot ids (one per line) of the stretch; TIMELINE: the chapter's timeline
(lines with times); PLACE: the plan's place name. Writes OUT.json (the validated spec, or the last answer with its
faults under "_faults") and OUT.prompt.txt.

Schema place_spec/1 (lists in place_kinds.json):
 {"schema", "place", "kind", "period", "size",
  "openings": [{"id", "kind": window|door|fireplace, "wall": north|south|east|west|not stated, "words"}],
  "pieces": [{"id", "kind", "look", "phrases": [plan phrases verbatim], "against": wall|opening:<id>|free|not stated,
              "gives_light"?: true (it burns or glows), "longest_m"?: m (a landmark, a work_piece)}],
  "relations": [{"a", "rel", "b", "c"?}],
  "named_places": {plan phrase: piece or opening id}}
The model only judges what the text gives; sizes, positions and facings are code's (the layout), defaults of the
room kind are data.

An EXTENSION of the director's set sheet (tools/shot_flow.py SET_ASK / place_sheets on main: {"room", "fixtures",
"crowd"} in shots/scenes/set_<place>.json, read by the keyframe prompts and the hero picture): the same one call
answers those three fields as before plus the place_spec/1 fields, so the sheet's readers see no change; the sheet
written is {"k": <prompt key>, "sheet": {room, fixtures, crowd, ...place_spec/1}}.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
KINDS = json.loads((HERE / "place_kinds.json").read_text())
SEED = 7
MAX_ASKS = 3                                 # the first answer and two re-asks with its faults
NOT = "not stated"


def place_shots(plan: dict, ids: list, place: str) -> list:
    return [s for s in ids if (plan.get(s) or [{}])[0].get("place") == place]


def phrases(plan: dict, ids: list, names: set) -> list:
    """Every place and facing phrase the shots use for a thing (not a person, not the camera), verbatim, in order."""
    out = []
    for s in ids:
        for p in plan[s][0].get("people") or []:
            for ph in (p.get("at"), p.get("facing")):
                if not ph or ph.strip().lower() in ("the camera", "camera"):
                    continue
                words = set(re.findall(r"[a-z]+", ph.lower()))
                if words & {w for n in names for w in re.findall(r"[a-z]+", n.lower()) if len(w) > 3}:
                    continue                     # a person's name: a relation to someone, not a place
                if ph not in out:
                    out.append(ph)
    return out


def passage(timeline: list, plan: dict, ids: list, all_ids: list) -> str:
    """The chapter's lines spanning the place's shots (from the first shot's time to the next shot after the last)."""
    sys.path.insert(0, str(HERE))
    import staging_pass as SP
    es = {e["id"]: e for e in plan.get("_es", [])}
    at = SP.audio_times(timeline, es, all_ids)
    t0 = min(at[s] for s in ids)
    nxt = [at[s] for s in all_ids if at[s] > max(at[x] for x in ids)]
    t1 = min(nxt) if nxt else max(at[s] for s in ids) + 10.0
    return SP.span(timeline, t0 - 2.0, t1)


# A place's period is the story's own, in plain words ("period_words": the book's, else what the place's writer
# read from the passage). The set builder's kits and the library's records know a few named periods only (KINDS
# "PERIODS": the kits' own names): which of them a period is nearest to is worked out here, never asked. (Asked to
# choose its period from that list, the writer of a stable of 4 BC could say nothing older than "medieval", 11-30.)
KIT_WORDS = (("far_future", r"future|space|starship|spacecraft|interstellar|galact|sci-?fi"),
             ("rural_traditional", r"ancient|antiquity|biblical|roman|greek|egypt|bronze age|iron age|stone age|"
                                   r"prehistor|classical|judea|mesopotam|persia"),
             ("medieval", r"medieval|middle ages|viking|saxon|norman|feudal|crusade|gothic"),
             ("early_modern", r"tudor|elizabethan|jacobean|stuart|renaissance|early modern|restoration"),
             ("georgian", r"georgian|regency|napoleonic|colonial"),
             ("victorian", r"victorian|gaslight|dickensian"),
             ("edwardian", r"edwardian|belle epoque|great war|first world war"),
             ("modern", r"modern|contemporary|present day|today|world war|cold war|jazz age"))
KIT_YEARS = ((500, "rural_traditional"), (1500, "medieval"), (1714, "early_modern"), (1837, "georgian"),
             (1901, "victorian"), (1919, "edwardian"), (2100, "modern"))


def kit_period(words: str) -> str:
    """The kit's period a time and country in plain words is nearest to: by the year it names, else by its words;
    "not stated" when it tells neither."""
    t = str(words or "").lower().replace("_", " ")
    if t.strip() in KINDS["PERIODS"] or t.strip().replace(" ", "_") in KINDS["PERIODS"]:
        return t.strip().replace(" ", "_")
    year = None
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)[ -]century(?:\s*(bc|bce|b\.c\.))?", t)
    if m:
        year = (int(m.group(1)) - 1) * 100 + 50
        year = -year if m.group(2) else year
    else:
        m = re.search(r"(?<![\d.])(\d{1,4})\s*(bce|bc|b\.c\.|ad|ce|a\.d\.)", t) or re.search(r"(bce|bc|ad|ce)\s*(\d{1,4})", t) \
            or re.search(r"(?<![\d.])(\d{3,4})(?![\d.])", t)
        if m:
            g = [x for x in m.groups() if x]
            n = int(next(x for x in g if x.isdigit()))
            era = next((x for x in g if not x.isdigit()), "")
            year = -n if era.startswith("b") else n
    if year is not None:
        return next((k for top, k in KIT_YEARS if year < top), "far_future")
    return next((k for k, pat in KIT_WORDS if re.search(pat, t)), NOT)


THEN_ASK = """A film is set in this time and country: {period}.
Below are things of one of its sets, each with the words it is to be built from. For each one: could exactly such a
thing, made that way, have stood there then? A thing made with a craft, a material or a design that came later, or
that belongs to another country, could not, however old-fashioned it sounds today.
{things}
Reply with JSON only, one entry for every id:
{{"<id>": {{"then": true | false, "instead": "<only when false: what people there and then used for the same purpose:
its plain name first, then its shape, what it is made of and its colour, in one line>"}}}}"""


def things_of_then(spec: dict, period: str, url: str, cache: Path, log=print) -> int:
    """Each piece asked about on its own terms: could such a thing have stood there then? One that could not takes
    the look of what that time and country used for the same purpose (its old look kept as "_was"). Told only as
    a rule beside everything else, the place's writer kept the shot lines' coopered barrel and glass lantern in a
    stable of 4 BC (11-30). -> how many looks were changed."""
    ps = [p for p in spec.get("pieces") or [] if isinstance(p, dict) and p.get("id") and p.get("look")]
    if not period.strip() or not ps:
        return 0
    txt = ask(url, THEN_ASK.format(period=period.strip(), things="\n".join(f'- {p["id"]}: {p["look"]}' for p in ps)), cache)
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        got = json.loads(m.group(0)) if m else {}
    except ValueError:
        got = {}
    n = 0
    for p in ps:
        g = got.get(p["id"]) if isinstance(got, dict) else None
        new = str((g or {}).get("instead") or "").strip() if isinstance(g, dict) and g.get("then") is False else ""
        if len(new.split()) >= 3:
            log(f'of its time: {p["id"]}: "{p["look"][:60]}" -> "{new[:80]}"')
            p["_was"], p["look"] = p["look"], new
            n += 1
    return n


def of_its_time(spec: dict, book_period: str = "") -> dict:
    """The spec with its period settled: "period_words" the book's own time and country, else the writer's; "period"
    the kit's period nearest to it."""
    words = " ".join(str(book_period or "").split()) or str(spec.get("period") or "").strip()
    words = "" if words.lower() == NOT else words
    return dict(spec, period_words=words, period=kit_period(words))


def period_words(spec: dict) -> str:
    """A place's time and country in words, for whoever draws or describes it ("" when not stated). A spec written
    before the kits' names stopped being asked for has only the kit's name: that, in words."""
    s = spec.get("sheet", spec)
    w = str(s.get("period_words") or s.get("period") or "").replace("_", " ").strip()
    return "" if w.lower() == NOT else w


OF_ITS_TIME = (
    "The story's time and country: {period}. Every thing of the place is of that time and country. Where the "
    "passage, a shot line or a place phrase names a thing that time and country did not have (a slip of whoever "
    "wrote the shots), the piece is what that time and country had in its place for the same use, its look "
    "beginning with that thing's own name and saying what it is made of; its kind is the nearest of PIECE_KINDS, "
    "and the phrase still answers to it.\n")


def prompt(place: str, phr: list, actions: list, psg: str, period: str = "") -> str:
    k = KINDS
    return (
        (OF_ITS_TIME.format(period=period.strip()) if period.strip() else "") +
        "You describe one place of a story so that it can be built as a film set. Answer from the passage and the "
        "shot lines only; where they do not say, write \"not stated\" (never invent story facts).\n"
        f"Place name: {place}\n"
        "Passage set in this place:\n<<<\n" + psg + "\n>>>\n"
        "The film's shot lines in this place:\n" + "\n".join(f"- {a}" for a in actions) + "\n"
        "Place phrases the shots use (each must be answered by one piece or opening in named_places, verbatim):\n"
        + "\n".join(f"- {p}" for p in phr) + "\n"
        "Write only a JSON object of this shape:\n"
        '{"room": <two sentences: the FIXED things of this place and where each stands; never a person, nothing the '
        'story\'s people carry; no weather or sky; nothing seen outside it>, '
        '"fixtures": [<2 to 5 short names of things built into this place a viewer must see in every wide picture>], '
        '"crowd": <the unnamed people always there, or "" when none>, '
        '"beasts": [<the animals that stand in this place: each one the passage or a shot line puts here, and those '
        'such a place keeps in that time and country (a stable its donkey and its sheep or ox, a byre its cows, a '
        'stable yard its horses); one plain name per animal, as many times as there are of it (e.g. "donkey", '
        '"sheep", "sheep"); never one of the story\'s named people or creatures; [] for a place that keeps none>], '
        '"outside": <one phrase: what is seen outside this place, through its windows or canopy, as the text and the '
        'shot lines tell it; "" when they say nothing of it>, '
        '"schema": "place_spec/1", "place": <the place name>, "kind": <one of ROOM_KINDS>, '
        '"period": <the story\'s time and country in a few plain words, as the passage shows it, or "not stated">, '
        '"size": <one of SIZES>, '
        '"openings": [{"id": "o1", "kind": <window|door|fireplace>, "wall": <north|south|east|west|not stated>, '
        '"words": <the text\'s words for it or "">}], '
        '"pieces": [{"id": "p1", "kind": <one of PIECE_KINDS>, "look": <one line: material, colour, condition, style>, '
        '"phrases": [<the place phrases this piece answers to, verbatim>], "against": <wall|opening:<id>|free|not stated>, '
        '"gives_light"?: true, "longest_m"?: <metres>, "hangs_m"?: <metres>}], '
        '"relations": [{"a": <id>, "rel": <one of RELATIONS>, "b": <id>}], '
        '"named_places": {<each place phrase verbatim>: <a piece or opening id, or "floor">}}\n'
        f"ROOM_KINDS: {', '.join(k['ROOM_KINDS'])}\nSIZES: {', '.join(k['SIZES'])}\n"
        f"PIECE_KINDS: {', '.join(k['PIECE_KINDS'])}\nRELATIONS: {', '.join(k['RELATIONS'])}\n"
        "Include every piece a place phrase or shot line names, and the usual furnishing of such a room. A piece is "
        "the very thing the words name, never a piece made for another use standing in for it: a thing of the place "
        "that the shot lines have people work on, at or with (what the work the shots show is done on, at or in), "
        "when no kind of PIECE_KINDS is that thing itself, has the kind \"work_piece\", with \"longest_m\": its "
        "longest side in metres, and its look begins with the thing's own plain name (the word the shot lines use "
        "for it), then what it is and what it is used for in a few plain words, then the shape it truly has in that "
        "period, told as one who has worked with such a thing would tell someone who must build it having never seen "
        "one (its real outline, its working parts and how they join, how it stands or hangs where it is used; never "
        "a plain box unless it is one), then its material, colour and condition. The loose thing that work is done on (the stuff or object the work changes: held, struck, heated, "
        "cut or carried, whatever the text calls it) is "
        "never a piece: a phrase that names it has the named_places value of the piece it lies on. What a baby is laid "
        "in (a cradle, a crib, a basket, a manger) has the kind \"cradle\", its look saying which it is. A fire that work "
        "is done at (where things are heated, cooked or made) is a piece of kind \"work_piece\" standing where it is "
        "used, never an opening: the opening \"fireplace\" is only a room's own fire for warmth, built into its wall. A piece or opening with a fire or a flame burning in it, or a "
        "lamp, has \"gives_light\": true; a thing that only shines, gleams or reflects light does not. A thing fixed up on a wall or "
        "over an opening, that does not stand on the floor, has \"hangs_m\": the height of its lowest point above "
        "the floor in metres, and \"against\": the wall or the opening it is on or over. Relations "
        "only where the text states them. A phrase that names the open floor itself and no thing (the middle of "
        "the room, the centre of the floor) has the named_places value \"floor\": no piece is ever made up to stand "
        "for a part of the floor. Otherwise a named_places value is always a piece or opening id, never \"not stated\": "
        "when a phrase names a thing whose position the text does not give, list that thing as an opening or piece "
        "anyway and write \"not stated\" only in its wall or against field. "
        "A place in the open air (no walls round it, the sky overhead) has the kind \"outdoors\"; then: \"openings\" "
        "is []; \"outside\" is \"\"; \"room\" tells the ground and the land round it; every piece's against is "
        "\"free\"; the pieces are only the separate solid things standing on the ground near the people that a place "
        "phrase or shot line names (the kind landmark, with \"longest_m\": its longest side in metres, for a thing "
        "nobody sits or lies on), never furnishing; the ground itself, water, slopes, paths, fields, the sky and "
        "anything far off are the land, not pieces, and a phrase that names one of them has the named_places value "
        "\"floor\", as has a phrase that only gives a direction or a side of the picture; when such a phrase names a particular part of the land (not the open ground in general, not a "
        "direction), add it to \"land_places\": {<the phrase verbatim>: <a few plain words for that part of the land "
        "as it would be seen in a picture>}. Write the JSON only, nothing else.")


# relations an answer may hold beyond the prompt's RELATIONS (kept out of the prompt's list: a change to it would
# ask every place of every story again): "on" between two floor pieces, the first standing on the second, its base
BASE_RELATIONS = ("on",)


def _is_base(spec: dict, r: dict) -> bool:
    sys.path.insert(0, str(HERE.parent / "sets"))
    try:
        import place_layout as L
        return L.is_base_relation(spec, r)
    except (KeyError, ImportError, OSError, ValueError):
        return False


def validate(spec, phr: list) -> list:
    """The faults of an answer, in plain words (empty: valid)."""
    if not isinstance(spec, dict):
        return ["the answer is not a JSON object"]
    f = []
    # the set sheet's own fields (shot_flow.place_sheets: room, fixtures, crowd), which the keyframes read as now
    if not str(spec.get("room") or "").strip():
        f.append('"room" (two sentences on the fixed things and where each stands) is missing')
    fx = spec.get("fixtures")
    if not (isinstance(fx, list) and 2 <= len(fx) <= 5 and all(isinstance(x, str) for x in fx)):
        f.append('"fixtures" must be a list of 2 to 5 short names')
    if not isinstance(spec.get("crowd", ""), str):
        f.append('"crowd" must be a string ("" when none)')
    for key, lst in (("kind", KINDS["ROOM_KINDS"]), ("size", KINDS["SIZES"])):
        if spec.get(key) not in lst:
            f.append(f'"{key}" must be one of: {", ".join(lst)}')
    if not isinstance(spec.get("period"), str) or not spec["period"].strip():
        f.append('"period" must be the story\'s time and country in a few words, or "not stated"')
    ids = {}
    for o in spec.get("openings") or []:
        if not isinstance(o, dict) or o.get("kind") not in KINDS["OPENINGS"]:
            f.append(f"opening {o!r}: kind must be window, door or fireplace")
            continue
        if o.get("wall", NOT) not in KINDS["WALLS"]:
            f.append(f'opening {o.get("id")}: wall must be one of {", ".join(KINDS["WALLS"])}')
        ids[o.get("id")] = "opening"
    for p in spec.get("pieces") or []:
        if not isinstance(p, dict) or p.get("kind") not in KINDS["PIECE_KINDS"]:
            f.append(f"piece {p.get('id') if isinstance(p, dict) else p!r}: kind {p.get('kind') if isinstance(p, dict) else ''!r} "
                     "is not in PIECE_KINDS")
            continue
        if not (p.get("look") or "").strip():
            f.append(f"piece {p.get('id')}: no look line")
        a = p.get("against", NOT)
        if not (a in KINDS["AGAINST"] or (isinstance(a, str) and a.startswith("opening:"))):
            f.append(f"piece {p.get('id')}: against must be wall, opening:<id>, free or not stated")
        if p.get("id") in ids:
            f.append(f"id {p.get('id')} is used twice")
        ids[p.get("id")] = "piece"
    for r in spec.get("relations") or []:
        if isinstance(r, dict) and r.get("rel") in BASE_RELATIONS and _is_base(spec, r):
            continue                     # a floor piece standing on another: its base (place_layout.take_bases)
        if not isinstance(r, dict) or r.get("rel") not in KINDS["RELATIONS"]:
            f.append(f"relation {r!r}: rel must be one of RELATIONS")
            continue
        for x in ("a", "b") + (("c",) if r.get("rel") == "between" else ()):
            if r.get(x) not in ids:
                f.append(f"relation {r!r}: {x} is not a known piece or opening id")
    if spec.get("kind") == "outdoors":              # a place in the open: no walls, nothing against one
        if spec.get("openings"):
            f.append('a place of the kind "outdoors" has no openings: "openings" must be []')
        for p in spec.get("pieces") or []:
            if isinstance(p, dict) and p.get("against") not in ("free", NOT):
                f.append(f'piece {p.get("id")}: a place of the kind "outdoors" has no walls: against must be "free"')
    bs = spec.get("beasts", [])
    if not (isinstance(bs, list) and all(isinstance(b, str) and 0 < len(b.split()) <= 3 for b in bs)) or len(bs) > 8:
        f.append('"beasts" must be a list of at most 8 plain animal names, one per animal ([] when none)')
    lp = spec.get("land_places", {})
    if not isinstance(lp, dict) or not all(isinstance(v, str) and v.strip() for v in lp.values()):
        f.append('"land_places" must be an object {phrase: a few words for that part of the land}')
    else:
        for ph in lp:
            if (spec.get("named_places") or {}).get(ph) != "floor":
                f.append(f'land_places["{ph}"]: only a phrase whose named_places value is "floor" is a part of the land')
    for p in spec.get("pieces") or []:
        if isinstance(p, dict) and p.get("kind") in ("landmark", "work_piece"):
            lm = p.get("longest_m")
            if not (isinstance(lm, (int, float)) and 0.3 <= lm <= 80):
                f.append(f'piece {p.get("id")}: a {p["kind"]} needs "longest_m", its longest side in metres (0.3 to 80)')
    for p in spec.get("pieces") or []:
        if isinstance(p, dict) and "hangs_m" in p and not (isinstance(p["hangs_m"], (int, float)) and 0 <= p["hangs_m"] <= 12):
            f.append(f'piece {p.get("id")}: "hangs_m" is a height in metres (0 to 12), or left out')
    for x in (spec.get("pieces") or []) + (spec.get("openings") or []):
        if isinstance(x, dict) and "gives_light" in x and not isinstance(x["gives_light"], bool):
            f.append(f'{x.get("id")}: "gives_light" is true or left out')
    np = spec.get("named_places") or {}
    for ph in phr:
        if ph not in np:
            f.append(f'the place phrase "{ph}" is missing from named_places')
        elif np[ph] not in ids and np[ph] != "floor":
            f.append(f'named_places["{ph}"] is {np[ph]!r}, not a known piece or opening id: list the thing this '
                     'phrase names as an opening or piece (its position may be "not stated") and map the phrase to its id')
    return f


def usual_missing(spec: dict) -> list:
    """The usual pieces of the spec's room kind that it does not have (the layout helper's dressing list)."""
    sys.path.insert(0, str(HERE.parent / "sets"))
    try:
        import place_layout as L
        return L.missing_dressing(spec)
    except (KeyError, ImportError, OSError, ValueError):
        return []


def _kept(text: str, cache: Path) -> Path:
    return cache / f"{hashlib.sha256(f'place_spec/1\n{SEED}\n{text}'.encode()).hexdigest()[:24]}.txt"


def ask_read(url: str, text: str, cache: Path):
    """The model's answer to `text` as its object, None when it does not read. A kept answer that does not read
    (one cut off midway, kept by an earlier run) is asked again, once, not handed out for ever."""
    got = parse(ask(url, text, cache))
    if got is None and _kept(text, cache).exists():
        _kept(text, cache).unlink()
        got = parse(ask(url, text, cache))
    return got


def ask(url: str, text: str, cache: Path) -> str:
    fp = _kept(text, cache)
    if fp.exists():
        return fp.read_text()
    body = {"model": "default", "messages": [{"role": "user", "content": text}], "temperature": 0.0, "seed": SEED,
            "max_tokens": 2500, "chat_template_kwargs": {"enable_thinking": False}}
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=900) as r:
        got = json.loads(r.read())["choices"][0]
        txt = got["message"]["content"].strip()
        # (an answer cut off at its limit is not kept: kept, every later run was handed the cut one again)
        whole = got.get("finish_reason") != "length"
    if whole:
        cache.mkdir(parents=True, exist_ok=True)
        fp.write_text(txt)
    return txt


VIEWS_ASK = """A story has these shots, in order, in the place "{place}". What is seen outside this place, through its
windows or canopy, is in general: {outside}.

For each shot write what is seen outside AT THAT MOMENT of the story, as the director's words for the shots tell it.
Each description is given, alone, to a painter who knows nothing else of the story and paints one picture from it,
so it must be whole in itself: first what surrounds the place there (the kind of surroundings it is in, and what
fills the rest of the view: its sky or its dark, its ground or the lack of any), then what is in view, how near it
has come and how large it stands, and the light and its colour. Where the place is not on a ground (in the air, on
open water, in space) say so in plain words: nothing lies under the things in view and there is no horizon. Say every thing by what it is and looks like, never
by a name the story gave it or by a likeness to something else that the painter would paint instead. 20 to 40 words
each, nothing about the people or the inside of the place or its windows. When nothing outside has changed since the
shot before, repeat that shot's words exactly, letter for letter. Use at most {most} different descriptions in all.

The shots:
{shots}

Answer with one JSON object and nothing else: {{"<shot id>": "<what is seen outside>", ...}} with every shot id."""
VIEWS_MOST = 8


def views(plan: dict, ids: list, place: str, outside: str, url: str, cache: Path) -> dict:
    """{shot id: what is seen outside in that shot}: the director's own account of how the view changes over the
    story (a ship's canopy showed one fixed picture from the first shot to the last, 11-14). Asked once more with
    its faults when a shot is missing or the descriptions are too many; {} when it still is not usable."""
    lines = "\n".join(f"{i}: {(plan[i][0].get('setting') or plan[i][0].get('action') or '').strip() or '(no words)'}"
                      for i in ids)
    base = VIEWS_ASK.format(place=place, outside=outside, most=VIEWS_MOST, shots=lines)
    text = base
    for n in range(2):
        got = ask_read(url, text, cache)
        bad, many = [], False
        if not isinstance(got, dict):
            bad.append("the answer was not one JSON object")
        else:
            miss = [i for i in ids if not str(got.get(i) or "").strip()]
            if miss:
                bad.append("these shot ids have no description: " + ", ".join(miss[:8]))
            many = len({str(v).strip() for v in got.values()}) > VIEWS_MOST
        # (too many descriptions is asked about once, then taken as it is: a whole answer one view over the count
        # was thrown away twice and the canopy kept its single picture, 11-14)
        if not bad and (not many or n):
            return {i: str(got[i]).strip().rstrip(".") for i in ids}
        if many:
            bad.append(f"more than {VIEWS_MOST} different descriptions")
        text = base + "\n\nYour previous answer:\n" + json.dumps(got) + "\nIt had these faults; answer again:\n" + \
            "\n".join(f"- {b}" for b in bad)
    return {}


THINGS_ASK = """A story is told below, whole. Then come its shots in the place "{place}", in order, each with the
people in it, what happens, and what the shot's plan has each person holding.

For each shot and each person in it, list what that person has ON or CARRIES at that moment beyond their everyday
clothes: anything worn on the head or face, on the hands or feet, or put on over the clothes for what they are
doing, anything they hold in a hand and could carry away with them, and the loose thing their work in the shot is
done on (lying in front of them on what they work at, or gripped in a tool), as the story has it at that moment. A
part of the place itself that they grip or work (a lever, a wheel, a rail, a panel) is not listed. Take it from what the story tells and from what follows
from it: a thing the story has someone take off was on them until then, a thing it has them put on is on them from
then. For each thing give:
  "what": one short plain description of the thing, in the same words every time it is the same thing;
  "on": exactly one of head, face, hands, feet, body (where it is worn), held (carried in a hand) or worked (the
  thing being worked on, lying on what they work at or gripped in a tool);
  "goes_on": for a thing made to be worn, where it is worn when it is on (head, face, hands, feet or body), even
  while it is only being carried; none for a thing that is never worn;
  "size_cm": its longest side in centimetres, a number.
An empty list when the person has nothing on or in hand beyond their everyday clothes.

The story:
<<<
{story}
>>>

The shots:
{shots}

Answer with one JSON object and nothing else:
{{"<shot id>": {{"<person>": [{{"what": "...", "on": "...", "goes_on": "...", "size_cm": 0}}, ...]}}, ...}} with every
shot id."""
THING_ON = ("head", "face", "hands", "feet", "body", "held", "worked")
PART_ASK = ("In a scene this happens: {act}\nA prop list for it names this as a thing in a person's hand: {what}\n"
            "Is it a whole thing of its own that a person can pick up and carry away; or is it a part of something "
            "bigger that stays in its place? Answer with exactly one word: whole or part.")
LOOK_WHERE_ASK = ("A prop maker is given this sentence to make one object from: {look}\nDoes the sentence say anything "
                  "but how the object itself looks: where it is, what it hangs, lies, rests or stands on or over, who "
                  "has it, or what is done with it? Answer with exactly one word: yes or no.")
LOOK_ALONE_ASK = ("A prop maker is given this sentence to make one object from: {look}\nWrite the sentence again with "
                  "every word left out that says where the object is, what it hangs, lies, rests or stands on or "
                  "over, who has it, or what is done with it: only how the object itself looks stays. Answer with "
                  "the sentence and nothing else.")
GLOW_ASK = ("In a scene this happens: {act}\nA thing in it: {what}\nAt that moment, is this thing glowing, burning or "
            "shining with its own heat or light: because the words say so, or because what is being done to it "
            "can only be done to it hot from a fire? Answer with exactly one word: yes or no.")
GLOW_ANY_ASK = ("In a scene these things happen, one after another:\n{acts}\nA thing in them: {what}\nAt any of these "
                "moments, is this thing glowing, burning or shining with its own heat or light: because the words say "
                "so, or because what is being done to it can only be done to it hot from a fire? Answer with exactly "
                "one word: yes or no.")
GLOW_COLOUR_ASK = ("In a scene these things happen, in order:\n{acts}\nA thing in it glows with its own heat or light: "
                   "{what}\nWhat colour is its glow while it glows, as these words have it; and where they do not "
                   "say, the colour such a thing glows when it is as hot as that? Answer with one or two plain "
                   "words for the one colour and nothing else.")
LOOK_ASK = """A story is told below, whole.

The story:
<<<
{story}
>>>

A prop maker must make this one thing from the story as an object on its own: {what}
Describe in one sentence how it looks as the story has it in the place "{place}": its shape and build, what it is
made of, its colours and its marks. Describe the thing alone: never what it lies, rests, stands or hangs on, never
who holds it or what is done with it, never the place around it. Use plain words for what is to be seen (a name
the story itself gives a material or a thing says nothing to a prop maker). Answer with the sentence and nothing else."""


LOOK_IS_ASK = ("A prop maker asked how an object looks and was given this sentence: {look}\nDoes the sentence say "
               "how an object looks (its shape, what it is made of, its colours)? Answer with exactly one word: "
               "yes or no.")
LOOK_PLAIN_ASK = ("In a scene one person holds these things: {things}\nA prop maker must make this one of them as an "
                  "object on its own: {what}\nThe story does not say how it looks. Describe in one sentence how such a "
                  "thing ordinarily looks, as the one that goes with the other things this person holds: its shape "
                  "and build, what it is made of, its colours. The thing alone: never who holds it or what is done "
                  "with it. Answer with the sentence and nothing else.")
THINGS_SHOTS = 8                 # shots in one ask of what is worn and carried


def is_person(what: str, names) -> bool:
    """A "thing" that is one of the story's people (carried, held or led by another): a person is staged as their
    own figure, never made as an object (a woman a creature carried was listed as its held thing and modelled as a
    prop 1.6 m long, 11-19)."""
    w = re.sub(r"[^a-z ]", "", str(what or "").lower()).strip()
    low = {re.sub(r"[^a-z ]", "", str(n).lower()).strip() for n in names}
    return bool(w) and (w in low or any(w == re.sub(r"^(the|a|an) ", "", n) for n in low))


NAME_DROP = {"a", "an", "the", "some", "of", "his", "her", "their", "its", "my", "your", "our"}


def name_words(what) -> frozenset:
    """The words that make a thing's name its own (no article, no owner)."""
    return frozenset(re.findall(r"[a-z0-9]+", str(what or "").lower())) - NAME_DROP


def one_name(names: list, known=()) -> dict:
    """{each name: the one name its thing goes by}. The account is asked a few shots at a time, and the same thing
    came back under several names (with and without its article, with and without its look's words): each was
    asked about and made as an object of its own, so one place had fourteen things made where seven were held
    (11-28). Two names are one thing when one's words are all in the other's, and it is only ever so with names
    that are each other's too (a "cup" that could be the "tin cup" or the "tea cup" stays its own). The thing
    goes by the name it had in an earlier run (known), else by its fullest name, without its article."""
    cnt, first = {}, {}
    for n in list(known) + list(names):
        first.setdefault(name_words(n), n)
    for n in names:
        cnt[n] = cnt.get(n, 0) + 1
    sets = [w for w in first if w]
    group = {w: {w} for w in sets}
    for w in sorted(sets, key=len):
        rel = [v for v in sets if w < v]
        if rel and all(x <= y or y <= x for x in rel for y in rel):
            g = set().union(group[w], *(group[v] for v in rel))
            # (and the whole of what joins is one line of names: nothing in it is a second thing)
            if all(x <= y or y <= x for x in g for y in g):
                for v in g:
                    group[v] = g
    kn = [name_words(k) for k in known]
    out = {}
    for n in names:
        w = name_words(n)
        if not w:
            out[n] = n
            continue
        g = group[w]
        top = next((k for k in kn if k in g), None) or max(g, key=len)
        if top in kn:
            out[n] = list(known)[kn.index(top)]
            continue
        spell = [m for m in cnt if name_words(m) == top]
        best = max(spell, key=lambda m: cnt[m]) if spell else first[top]
        out[n] = re.sub(r"^(the|a|an|some)\s+", "", best.strip(), flags=re.I) or best
    return out


def things(plan: dict, ids: list, place: str, timeline: list, url: str, cache: Path) -> dict:
    """{shot id: {person: [{"what", "on", "size_cm"}]}}: the director's account, from the whole story, of what each
    person has on or carries beyond their everyday clothes (a pilot flew bare-headed in every shot: the story only
    says he pulled his helmet off after landing). {} when the answer is not usable."""
    sys.path.insert(0, str(HERE))
    import staging_pass as SP
    line = lambda i: (
        f"{i}: " + "; ".join(p["name"] + (f" (holding: {p['holds']})" if str(p.get("holds") or "").strip() else "")
                             for p in plan[i][0].get("people") or [])
        + f" | {(plan[i][0].get('action') or '').strip() or '(no words)'}")
    # asked a few shots at a time: the answer for a long place ran past the answer's length and was no JSON at
    # all, so a place of 34 shots had nothing worn or carried in any of them (11-18)
    got = {}
    for k in range(0, len(ids), THINGS_SHOTS):
        try:
            part = parse(ask(url, THINGS_ASK.format(place=place, story=SP.span(timeline, -1.0, 1e9),
                                                    shots="\n".join(line(i) for i in ids[k:k + THINGS_SHOTS])), cache))
        except OSError:                     # (no director to ask: no account, and the figures' usual look stands)
            return {}
        if isinstance(part, dict):
            got.update(part)
    if not got:
        return {}
    out = {}
    cast_names = {p["name"] for i in plan if isinstance(plan[i], (list, tuple)) and plan[i] and isinstance(plan[i][0], dict)
                  for p in plan[i][0].get("people") or []}
    for i in ids:
        row = got.get(i) if isinstance(got.get(i), dict) else {}
        who = {p["name"] for p in plan[i][0].get("people") or []}
        out[i] = {}
        for n, v in row.items():
            ok = [{"what": str(t["what"]).strip(), "on": str(t.get("on")).strip().lower(),
                   "goes_on": str(t.get("goes_on") or "").strip().lower() if str(t.get("goes_on") or "").strip().lower()
                   in THING_ON[:5] else (str(t.get("on")).strip().lower() if str(t.get("on")).strip().lower() in THING_ON[:5] else None),
                   "size_cm": float(t["size_cm"]) if isinstance(t.get("size_cm"), (int, float)) and 2 <= t["size_cm"] <= 200
                   else None}
                  for t in (v if isinstance(v, list) else []) if isinstance(t, dict) and str(t.get("what") or "").strip()]
            ok = [t for t in ok if t["on"] in THING_ON and not is_person(t["what"], cast_names)]
            if n in who and ok:
                out[i][n] = ok
    # one thing goes by one name through the place, and through every later run of it (its look is then asked
    # once and it is made once), with one size
    kp = cache / "known_things.json"
    try:
        known = [str(k) for k in json.loads(kp.read_text())] if kp.exists() else []
    except ValueError:
        known = []
    rows = [t for i in ids for ts in out[i].values() for t in ts]
    to = one_name([t["what"] for t in rows], known)
    size = {}
    for t in rows:
        t["what"] = to[t["what"]]
        if t["size_cm"]:
            size.setdefault(t["what"], []).append(t["size_cm"])
    for t in rows:
        if size.get(t["what"]):
            t["size_cm"] = sorted(size[t["what"]])[len(size[t["what"]]) // 2]
    for i in ids:                                   # (named twice in one shot, it is in the person's hand once)
        for n, ts in out[i].items():
            out[i][n] = list({(t["what"], t["on"]): t for t in ts}.values())
    names_now = list(dict.fromkeys(known + [t["what"] for t in rows]))
    if names_now != known:
        cache.mkdir(parents=True, exist_ok=True)
        kp.write_text(json.dumps(names_now, indent=1))
    # a held thing is asked about on its own: a part of something fixed is not a prop (the prompt rules it out and
    # a lever's handle was listed all the same, and made as a bell, 11-18); and how the thing looks alone, from the
    # story (a look that named what the thing lay on was modelled with the block under it)
    act = {}
    for i in ids:
        for ts in out[i].values():
            for t in ts:
                if t["on"] in ("held", "worked"):
                    act.setdefault(t["what"], (plan[i][0].get("action") or "").strip())
    try:
        part = {w for w, a in act.items() if (lambda r: "part" in r and "whole" not in r)(
            ask(url, PART_ASK.format(act=a or "(no words)", what=w), cache).lower())}
        look = {w: ask(url, LOOK_ASK.format(story=SP.span(timeline, -1.0, 1e9), what=w, place=place), cache).strip()
                for w in act if w not in part}
        look = {w: v for w, v in look.items() if 8 <= len(v) <= 400 and not set("{}[]\n") & set(v)}   # (a sentence)
        # (an answer that the story has no such thing is no look: made from it, the thing a player's instrument is
        # played with came out a ring with a figure standing in it, 11-27. Asked plainly then: how such a thing
        # ordinarily looks, as the one that goes with what else its holder has in hand)
        held_with = {}
        for i in ids:
            for ts in out[i].values():
                names_ = [t["what"] for t in ts if t["on"] in ("held", "worked")]
                for w in names_:
                    held_with.setdefault(w, names_)
        for w, v in list(look.items()):
            if not ask(url, LOOK_IS_ASK.format(look=v), cache).strip().lower().startswith("no"):
                continue
            v2 = ask(url, LOOK_PLAIN_ASK.format(things="; ".join(held_with.get(w) or [w]), what=w), cache).strip()
            if 8 <= len(v2) <= 400 and not set("{}[]\n") & set(v2):
                look[w] = v2
            else:
                del look[w]
        # (asked for the thing alone, a look still said where it hangs, and the keys drew it hanging there, 11-18:
        # such a look is written again without those words)
        for w, v in list(look.items()):
            if ask(url, LOOK_WHERE_ASK.format(look=v), cache).strip().lower().startswith("yes"):
                v2 = ask(url, LOOK_ALONE_ASK.format(look=v), cache).strip()
                if 8 <= len(v2) <= 400 and not set("{}[]\n") & set(v2):
                    look[w] = v2
    except OSError:
        part, look = set(), {}
    for i in ids:
        for n in list(out[i]):
            out[i][n] = [dict(t, **({"look": look[t["what"]]} if look.get(t["what"]) else {}))
                         for t in out[i][n] if t["what"] not in part]
            if not out[i][n]:
                del out[i][n]
    # a worked thing that glows of itself in a shot (hot from a fire): asked shot by shot from the shot's own words,
    # and it rides with the thing ("glow": the colour) to the staging's light and the key's words. (The thing's
    # look is the story's cold one: a bar being hammered lay dark on the anvil in every key, 11-18)
    glows = {}                               # the thing -> its shots where it glows
    # first once for the thing over all its shots: a thing that glows in none of them is not asked about shot by
    # shot (a book, a parcel and a fiddle were asked about in every shot that had them: 50 questions of one place
    # for two things that could glow, 11-28)
    acts_of = {}
    for i in ids:
        a = (plan[i][0].get("action") or "").strip()
        for ts in out[i].values():
            for t in ts:
                if t["on"] in ("worked", "held") and a:
                    wl = t["what"] + (f" ({t['look'].strip().rstrip('.')})" if str(t.get("look") or "").strip() else "")
                    acts_of.setdefault(wl, {})[a] = 1
    dark = set()
    for wl, acts in acts_of.items():
        if len(acts) < 2:
            continue
        try:
            if ask(url, GLOW_ANY_ASK.format(acts="\n".join(f"- {x}" for x in acts), what=wl), cache) \
                    .strip().lower().startswith("no"):
                dark.add(wl)
        except OSError:
            pass
    for i in ids:
        a = (plan[i][0].get("action") or "").strip()
        for ts in out[i].values():
            for t in ts:
                if t["on"] in ("worked", "held") and a and t["what"] + (
                        f" ({t['look'].strip().rstrip('.')})" if str(t.get("look") or "").strip() else "") not in dark:
                    # (asked in one question, "its colour, or no", a bar the shot's words called glowing was no)
                    try:
                        # (with its look: a lantern whose look said it glowed, held in a shot whose words only
                        # had it lifted, was "no" by its name alone and the room stayed dark, 11-19)
                        wl = t["what"] + (f" ({t['look'].strip().rstrip('.')})" if str(t.get("look") or "").strip() else "")
                        if ask(url, GLOW_ASK.format(act=a, what=wl), cache).strip().lower().startswith("yes"):
                            glows.setdefault(t["what"], []).append((i, t))
                    except OSError:
                        pass
    # its colour is asked once for the thing, over all the shots it glows in: asked shot by shot, a blade the
    # first shot called orange was blue in the next, whose words named no colour, and "no colour" in a third
    for what, rows in glows.items():
        acts_ = "\n".join(dict.fromkeys(f"- {(plan[i][0].get('action') or '').strip()}" for i, _ in rows))
        try:
            g = re.sub(r"[^a-z \-]", "", ask(url, GLOW_COLOUR_ASK.format(acts=acts_, what=what), cache).strip().lower()).strip()
        except OSError:
            g = ""
        if g and len(g.split()) <= 3 and not g.startswith("no"):
            for _, t in rows:
                t["glow"] = g
    # a thing a person has in the shot before and in the shot after, the same way, they have in between too (the
    # account left a helmet off for one shot of a flight)
    for a_, b_, c_ in zip(ids, ids[1:], ids[2:]):
        for n in set(out[a_]) & set(out[c_]) & {p["name"] for p in plan[b_][0].get("people") or []}:
            for t in out[a_][n]:
                if any(u["what"] == t["what"] and u["on"] == t["on"] for u in out[c_][n]) and \
                        not any(u["what"] == t["what"] for u in out[b_].get(n) or []):
                    out[b_].setdefault(n, []).append(dict(t))
    return out


def parse(txt: str):
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except ValueError:
        return None


LOOSE_ASK = ("In a scene these things happen: {acts}\nA set builder lists this as a thing of the place: {look}\n"
             "Is it a fixed thing of the place, one that stays where it stands while people work at, on or with it; or "
             "is it the loose thing the work is done to, which is held, moved, changed by the work or carried away? "
             "Answer with exactly one word: fixed or loose.")


def loose(spec: dict, acts: list, url: str, cache: Path) -> list:
    """The work pieces that are the thing worked on, not a thing of the place (the prompt rules it out and the
    director listed it all the same: the smith's bar became a piece standing on the forge floor, 11-17), each asked
    about on its own; -> the faults to put to the director again."""
    out = []
    for p in spec.get("pieces") or []:
        if p.get("kind") != "work_piece":
            continue
        ans = ask(url, LOOSE_ASK.format(acts=" ".join(dict.fromkeys(acts)), look=str(p.get("look") or "").strip()), cache)
        if re.search(r"\bloose\b", ans.lower()) and not re.search(r"\bfixed\b", ans.lower()):
            out.append(f'piece {p["id"]} ({str(p.get("look") or "").split(",")[0].strip()}) is the loose thing work is '
                       "done on, not a thing of the place: leave it out of \"pieces\" and \"relations\", and give each "
                       "phrase that names it the named_places value of the piece it lies on")
    return out


# (a ballroom's "dance floor" was listed as a solid thing ten metres long that filled the room, and the direction
# "forward" was answered with a chair: no set could be laid out, 11-26. What a place phrase names, asked on its own)
PHRASE_ASK = ("A film's shot list says where a person stands or looks with the words: \"{phrase}\"\n"
              "The scene: {acts}\nWhat do these words name? Answer with exactly one word:\n"
              "thing: one solid object, a piece of furniture or an opening (door, window, fire) that stands in the place\n"
              "floor: a part of the floor or of the ground itself, an open space that people stand or move on\n"
              "people: a group, a row or a formation of people\n"
              "direction: only a direction, a side or a movement, and no thing at all")
ANY_KINDS = ("work_piece", "landmark")       # the kinds that hold any thing: made up for a phrase, never usual furnishing


def open_floor(spec: dict, phr: list, acts: list, url: str, cache: Path) -> list:
    """The place phrases that name no thing of the place (a part of the floor, a group of people, a direction) get
    the named_places value "floor"; a piece made up only to stand for one (a work piece or landmark with no other
    phrase) leaves the pieces and relations, any other piece only loses the phrase. Changes spec; -> those phrases."""
    np = spec.get("named_places") or {}
    out = []
    for ph in phr:
        if np.get(ph) in (None, "floor"):
            continue
        ans = ask(url, PHRASE_ASK.format(phrase=ph, acts=" ".join(dict.fromkeys(acts)) or "not told"), cache).lower()
        said = re.findall(r"\b(thing|floor|people|direction)\b", ans)
        if said and said[-1] != "thing" and "thing" not in said:
            out.append(ph)
    if not out:
        return out
    gone = set()
    for p in spec.get("pieces") or []:
        if not isinstance(p, dict):
            continue
        had = [x for x in p.get("phrases") or [] if x in out]
        if not had:
            continue
        p["phrases"] = [x for x in p.get("phrases") or [] if x not in out]
        if p.get("kind") in ANY_KINDS and not p["phrases"]:
            gone.add(p.get("id"))
    spec["pieces"] = [p for p in spec.get("pieces") or [] if not (isinstance(p, dict) and p.get("id") in gone)]
    spec["relations"] = [r for r in spec.get("relations") or []
                         if not (isinstance(r, dict) and {r.get("a"), r.get("b"), r.get("c")} & gone)]
    spec["named_places"] = {ph: ("floor" if ph in out or v in gone else v) for ph, v in np.items()}
    return out


# (a ball was staged in an all but empty room: nothing said how full of people a place is, 11-26)
CROWD_ASK = ("A story has a scene in a place named \"{place}\".\nThe passage:\n{story}\nApart from the people the "
             "passage names, how full of people is this place during the scene? Begin your answer with exactly one "
             "word:\nnone: nobody else is there\nfew: a handful of others, the place mostly empty\nmany: the place is "
             "full of people, a crowd, a gathering, a busy public place\nThen, on the same line after a colon, say in "
             "a few plain words who most of these other people are (those who have come to the place, before those "
             "who work there) and what they wear, as someone would see them (never a name); nothing after \"none\".")


def crowd_size(place: str, spec: dict, psg: str, url: str, cache: Path) -> tuple:
    """(how full of unnamed people the place is: "none", "few" or "many"; who they are, in the story's own terms).
    The set stands more figures in a full place and the keys' pictures fill it (place_build.with_crowd,
    redraw.crowd_words). Who they are is asked of the story: a ball's set sheet named its musicians and servants,
    and the room was filled with liveried musicians and no guest (11-26)."""
    crowd = "; ".join(x for x in (str(spec.get("crowd") or "").strip(), str(spec.get("_director_crowd") or "").strip()) if x)
    # (the set sheet's own crowd line is not shown: shown it, the answer gave that line back, 11-26)
    ans = ask(url, CROWD_ASK.format(place=place, story=psg), cache).lower()
    m = re.search(r"\b(none|few|many)\b\s*[:\-]?\s*(.*)", ans, re.S)
    size = m.group(1) if m else ("few" if crowd else "none")
    who = re.sub(r"\s+", " ", m.group(2)).strip(" .") if m and size != "none" else ""
    if size == "few" and not crowd:
        # (a handful of others is the answer's guess when neither the passage nor the set sheet has anyone else
        # there: guessed, a stable was given "a few other shepherds" who walked into its shots, 12-01)
        return "none", ""
    if size == "none" and str(spec.get("_director_crowd") or "").strip():
        # (... and the director's own sheet standing people there is not overruled by a passage that does not say
        # so: a song's lines sung on deck name no one, and the whole crew of its chorus stood nowhere, 12-13)
        return "few", str(spec["_director_crowd"]).strip()
    return size, who


# (a place in the open whose set sheet names one part of it, a door in a wall: its picture was that part, and the set
# made from it one arch on bare ground, 11-18. The whole place, said once, for its picture)
WHOLE_ASK = """A story has a place in the open air named "{place}". A painter who knows nothing else of the story paints one
wide picture of this whole place from well back, empty of people. Write what the painter needs in three sentences of
plain words{period}:
1. What kind of place it is, and every building or built thing that belongs to it: for each, what it is for, how large
it is, what its walls and its roof are made of, and what is built onto it and into it. In a place of bare land this
sentence says what kind of land it is and how it lies: its rises and hollows, its water and the banks of it.
2. What else stands on the ground: the things a place of this kind has standing about it for its work and its
living; in a place of bare land, what grows and lies on it, each with its size and where it is: trees, bushes,
boulders, fallen wood, reeds, whatever such land has.
3. The ground itself underfoot, what it is made of and what covers it, and what lies round the place and beyond it.
Write only what is there, never what is absent: no sentence says that a place has no buildings or lacks a thing.
Use what the story and the shots say; for what they leave unsaid, what belongs in such a place. Say every thing by
what it is and looks like, never by a name the story gave it. No people, no animals, nothing the story's people
carry, make or bring, no weather.

The story there:
{story}
The film's shots there:
{shots}
The set sheet's words for it: {room}

Answer with the three sentences only."""


def whole(place: str, spec: dict, acts: list, psg: str, url: str, cache: Path) -> str:
    per = period_words(spec)
    txt = ask(url, WHOLE_ASK.format(place=place, period=f", as it was in a {per} time" if per and per != "not stated" else "",
                                    story=psg, shots="\n".join(f"- {a}" for a in acts) or "(none)",
                                    room=str(spec.get("room") or "").strip() or "(none)"), cache)
    txt = re.sub(r"\s+", " ", re.sub(r"(?s)<think>.*?</think>", "", txt)).strip()
    return re.sub(r"^\d[\.\)]\s*|(?<=[\.\!]\s)\d[\.\)]\s+", "", txt).strip()                # (its sentences only, without their numbers)


TIMES = ("day", "dusk", "night")
TIME_ASK = """A story has these shots, in order, in the place "{place}". The story's text around them:
<<<
{story}
>>>
What the director wrote for each shot (its setting, then what happens):
{shots}

What time of day is it in this place during these shots: is the sun up? Go by what the text and the shot lines say
of the light, the sky, the dark, lamps and fires that are lit, and the hour. A dark or dim room says nothing by
itself; lamps lit because it is dark outside, a black sky, moon or stars say night. Answer with one word and nothing
else: day, dusk, night, or unknown."""


def time_of_day(plan: dict, all_ids: list, timeline: list, place: str, url: str, cache: Path) -> str:
    """The time of day of a place's shots, as the directing model reads it from the text and the shot lines: one of
    TIMES, or "" when they do not say. (Nothing carried it: every room with a window was built with the sun behind
    it, and a night scene in a shed was staged in daylight, 11-19.)"""
    ids = place_shots(plan, all_ids, place)
    rows = []
    for s_ in ids:
        r = plan[s_][0]
        rows.append("- " + " | ".join(x for x in (str(r.get("setting") or "").strip(), str(r.get("moment") or "").strip(),
                                                   str(r.get("action") or "").strip()) if x))
    txt = ask(url, TIME_ASK.format(place=place, story=passage(timeline, plan, ids, all_ids), shots="\n".join(rows)), cache)
    w = re.sub(r"(?s)<think>.*?</think>", "", txt).strip().lower()
    return next((t for t in TIMES if re.search(rf"\b{t}\b", w)), "")


# the beasts a place of this name always keeps (12-03: the spec model left a stable without its donkey though the
# prompt named it as the example)
PLACE_KEEPS = [(r"\b(stable|barn)s?\b(?!\s+yard)", "donkey"), (r"\b(byre|cowshed|cow ?barn)s?\b", "cow")]


def _bword(name) -> str:
    ws = re.findall(r"[a-z]+", str(name).lower())
    w = ws[-1] if ws else ""
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


def settle_beasts(beasts, place: str, shots: list, names) -> list:
    """The spec's animals made sure: one per cast creature the place's shots name is dropped (12-03: "dog" beside
    Old Eli's Dog gave the stable two dogs), and the animal a place of its name keeps is added when missing."""
    out = [b.strip() for b in beasts or [] if isinstance(b, str) and b.strip()]
    text = json.dumps(shots).lower()
    for n in names or ():
        w = _bword(n)
        if not w or str(n).lower() not in text:
            continue
        i = next((k for k, b in enumerate(out) if _bword(b) == w), None)
        if i is not None:
            out.pop(i)
    for pat, keep in PLACE_KEEPS:
        if re.search(pat, str(place).lower()) and not any(_bword(b) == keep for b in out):
            out.insert(0, keep)
    return out[:8]


def write(plan: dict, all_ids: list, timeline: list, place: str, url: str, cache: Path, period: str = "") -> dict:
    ids = place_shots(plan, all_ids, place)
    names = {p["name"] for s in all_ids for p in plan[s][0].get("people") or []}
    phr = phrases(plan, ids, names)
    acts = [plan[s][0].get("action") or "" for s in ids if plan[s][0].get("action")]
    base = prompt(place, phr, acts, passage(timeline, plan, ids, all_ids), period)
    text, spec, faults, asks, advised = base, None, ["no answer"], 0, False
    while asks < MAX_ASKS:
        asks += 1
        spec = ask_read(url, text, cache)
        faults = validate(spec, phr)
        if not faults:
            faults = loose(spec, acts, url, cache)
        usual = [] if advised or not isinstance(spec, dict) else usual_missing(spec)
        if not faults and not usual:
            break
        # the director re-ask: the same prompt, the faults in plain words; once, the room kind's usual pieces it left out
        text = base + "\n\nYour previous answer:\n" + json.dumps(spec) + "\n"
        if faults:
            text += "It had these faults; write the whole JSON again with them fixed:\n" + "\n".join(f"- {x}" for x in faults) + "\n"
        if usual:
            advised = True
            text += ("A room of this kind usually also has: " + ", ".join(usual) + ". Add those that suit this place "
                     "(as pieces with a look and against, no phrases needed) and write the whole JSON again.\n")
    if isinstance(spec, dict):
        # (the cast from the whole plan: a place's own shots may name a creature only in their words, 12-03)
        cast = {p.get("name") for v in plan.values() if isinstance(v, list) and v and isinstance(v[0], dict)
                for p in v[0].get("people") or [] if isinstance(p, dict) and p.get("name")}
        spec["beasts"] = settle_beasts(spec.get("beasts"), place, [plan[i][0] for i in ids], names | cast)
    if isinstance(spec, dict) and not faults:
        fl = open_floor(spec, phr, acts, url, cache)
        if fl:
            spec["_floor_phrases"] = fl
    out = dict(spec or {}, _prompt_sha=hashlib.sha256(base.encode()).hexdigest()[:16], _asks=asks,
               _phrases=phr, _shots=ids)
    out = of_its_time(out, period)           # (its time and country in words; the kit's period worked out from them)
    try:
        out["_of_then"] = things_of_then(out, out.get("period_words") or "", url, cache,
                                         log=lambda m: print(m, file=sys.stderr))
    except OSError:                          # (the server's failure: the looks stay as written)
        out["_of_then"] = 0
    # the director's own set-sheet line for the place, as the plan carries it (what lies outside a vehicle's cabin
    # is said there and nowhere else)
    out["_director_room"] = next((plan[i][0].get("room") for i in ids if plan[i][0].get("room")), "")
    out["_director_crowd"] = next((plan[i][0].get("crowd") for i in ids if plan[i][0].get("crowd")), "")
    out["_crowd_size"], out["_crowd_who"] = crowd_size(place, out, passage(timeline, plan, ids, all_ids), url, cache)
    # (how many of the story's own named people its shots have here: they are of the place's crowd, and its set
    # stands that many fewer figures beside them, place_build.with_crowd)
    out["_cast_n"] = len({str(p.get("name")).strip().lower() for i in ids if isinstance(plan.get(i), list) and plan[i]
                          and isinstance(plan[i][0], dict) for p in plan[i][0].get("people") or []
                          if isinstance(p, dict) and str(p.get("name") or "").strip()})
    if str(out.get("outside") or "").strip() and len(ids) > 1:
        out["_views"] = views(plan, ids, place, str(out["outside"]).strip(), url, cache)
    if out.get("kind") == "outdoors":
        out["whole"] = whole(place, out, acts, passage(timeline, plan, ids, all_ids), url, cache)
    if faults:
        out["_faults"] = faults
    return out, base


def main():
    a = sys.argv[1:]
    plan = json.loads(Path(a[0]).read_text())
    ids = [x.strip() for x in Path(a[1]).read_text().splitlines() if x.strip()]
    tl = json.loads(Path(a[2]).read_text())
    tl = tl if isinstance(tl, list) else tl.get("segments") or tl.get("lines") or []
    place, out = a[3], Path(a[4])
    cache = Path(a[a.index("--cache") + 1]) if "--cache" in a else out.parent / "place_cache"
    url = a[a.index("--url") + 1] if "--url" in a else "http://127.0.0.1:18100/v1/chat/completions"
    if "--time-only" in a:                # the place's time of day alone: {"time": day | dusk | night | ""}
        t = time_of_day(plan, ids, tl, place, url, cache)
        out.write_text(json.dumps({"place": place, "time": t}, indent=1))
        print(json.dumps({"place": place, "time": t}))
        return 0
    spec, base = write(plan, ids, tl, place, url, cache,
                       period=a[a.index("--period") + 1] if "--period" in a else "")
    out.write_text(json.dumps(spec, indent=1))
    out.with_suffix(".prompt.txt").write_text(base)
    print(json.dumps({"place": place, "asks": spec["_asks"], "faults": spec.get("_faults", []),
                      "pieces": len(spec.get("pieces") or []), "phrases": len(spec["_phrases"])}))
    return 0 if not spec.get("_faults") else 1


if __name__ == "__main__":
    sys.exit(main())
