"""What a place's world sheet is drawn from: the finished set described thing by thing by the directing model
(stdlib). A drawing model paints what is named and nothing else: told only a place's own words and "rich and
full", it drew the bare land the words describe. Here the model that directs the film names the things of the set,
each with where it stands, from the story's words, the hour, the period and the feeling the film's maker asks for.

    python tools/assets/scenes/world_sheet.py PLACE_SPEC.json OUT.txt [--time WORDS] [--mood WORDS] [--period WORDS]
                                              [--cache DIR] [--url URL]

Cached by the prompt. The drawing made from OUT.txt is read back (concept.py --sheet) and the place's world is
written from both (world_plan.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

SEED = 7
LEAST, MOST = 16, 22        # how many things the description names
WORDS_MOST = 240
FEEL = 4                    # how many of them carry the feeling the maker asks for

ASK = """You are the art director of a film. Describe the FINISHED SET of the place "{place}" for a painter who
paints exactly the things you name and nothing else.
What the story says of the place: {words}
{period}{time}{mood}
Write ONE paragraph of at most {most_words} words that names {least} to {most} separate things of the set, each with
where it is (near, in the middle distance or far; to the left, in the centre or to the right), what it is made of
and its colour. A set is BUILT and DRESSED: be generous, a place that is only its bare land is an empty stage.
The set shows WHOSE place it is: the rank, the wealth and the work of the people it belongs to are seen in how
large it is, how well it is built and what is hung, carved, laid out, lit and kept there, as such people of that
period and country had it. The seat of a king or a lord is the grandest room its country and time could build and
is dressed so (what hangs on its walls and from its timbers, what burns, what is set out for show); a poor
family's room holds little, worn and mended. Name nothing the place "lacks": only what is there.
{rules}
{feel_rule}Everything of the period, nothing later. {middle} No people.
Reply with the paragraph only.
"""


OPEN_RULES = """- Large things first, at least half of all you name larger than a person: what the people of the story built or set
  up there or would find there (houses and huts, shelters, pens, walls, gates, carts, stacks, stores, a well, trees,
  a fire), on both sides and behind the open ground. Where people live or work there, several buildings, not one.
- Then what they work with, sit on, eat at and store things in, standing about in groups.
- The beasts kept or herded there, where and how many.
- Everything the story's words say is there.
- At night or dusk, several things that give light and where (fires, lamps, lit windows far off).
- Far off, what the country has there to be seen (a town or village and how large, a road, woods, water), and then
  the land round it and the sky, in one sentence at the end."""
INSIDE_RULES = """- This place is INDOORS, seen from where its fourth wall would be. Say where each thing is by the back wall, the left
  wall, the right wall, the middle of the floor, or overhead.
- Large things first, at least half of all you name larger than a person: what is built into or stands against the
  walls of THIS kind of place, as people of the period had it (in a stable: stalls, racks, a loft, troughs; in a
  house: a fireplace, shelves, cupboards, a bed or a sideboard; a door and what is seen through it) along the back
  wall and both side walls.
- Then what is kept and used there, standing and lying about in groups.
- Any beasts kept there, each by name, where it stands or lies.
- Everything the story's words say is there.
- What gives light and where (lamps, lanterns, a fire, a window).
- The walls, the floor and the ceiling, what each is finished with as such a room of that period and that kind
  of house was (papered, plastered, panelled; boards, flags, carpet; a plain ceiling, or open timbers only where
  such a place was built so), in one sentence at the end."""


FEEL_RULE = """The feeling the film's maker asks for must be seen at a glance: someone shown the drawing should be able to say
each part of that feeling back. So for EACH part of it name two or more things that carry it, {feel} at least in all:
things put up, strung between posts, hung, lit, flown or set out for such a night or day, made by such people from
what the period had, each large enough to see from across the set. Say them early in the paragraph. Never write a
word for a feeling, and nothing about the air or the mood.
"""


ASKED = ("What the film's maker asks of this place, done exactly so, whatever the story's words say of where things "
         "stand: {asked} Say each of these things where the maker has it, early in the paragraph.\n")


def prompt(spec: dict, time: str = "", mood: str = "", period: str = "", asked: str = "") -> str:
    s = spec.get("sheet", spec)
    words = " ".join(dict.fromkeys(x for x in (str(s.get(k) or "").strip() for k in
                                               ("_director_room", "whole", "room", "outside")) if x))
    looks = [str(p.get("look") or "").split(";")[0].strip() for p in s.get("pieces") or [] if p.get("look")]
    if looks:
        words += " Things of the place: " + "; ".join(looks) + "."
    inside = str(s.get("kind") or "") not in ("", "outdoors")
    if inside and str(s.get("size") or "").strip():          # (a hall told "large" was drawn a room four metres wide)
        words += f" Its size: {str(s['size']).strip()}."
    return ASK.format(place=s.get("place") or "", words=words, least=LEAST, most=MOST,
                      rules=INSIDE_RULES if inside else OPEN_RULES,
                      middle="The middle of the floor clear, where the people will stand." if inside else
                      "Open ground in the middle where the people will stand.",
                      feel_rule=FEEL_RULE.format(feel=FEEL) if mood.strip() else "", most_words=WORDS_MOST,
                      period=(f"The period: {period.strip()}. Where the story's words name a thing that time and "
                              f"country did not have, name what it had in its place for the same use, never "
                              f"that thing.\n") if period.strip() else "",
                      time=(f"The hour: {time.strip()}.\n" if time.strip() else "")
                      + (ASKED.format(asked=asked.strip()) if asked.strip() else ""),
                      mood=f"The feeling the film's maker asks for: {mood.strip()}.\n" if mood.strip() else "")


THEN_ASK = """This describes a film set. The film is set in this time and country: {period}.
{said}
Write the description again so that every thing in it is one that time and country had. A thing made with a craft, a
material or a design that came later, or that belongs to another country, is replaced by what people there and then
used for the same purpose, in the same place in the set, with what it is made of and its colour; the thing it
replaces is not named at all. Everything else stays as it is, word for word where it can.
{known}Reply with the paragraph only."""


def of_then(said: str, period: str, url: str, cache: Path | None, spec: dict | None = None) -> str:
    """The description with what its time and country did not have replaced by what they had; the description
    itself when the answer is no paragraph. The things the place's own pieces were changed from (place_spec
    things_of_then: a piece's "_was") are named to it with what each became: asked about the whole paragraph, a
    thing it had ruled out when asked about it alone was let stand."""
    if not period.strip():
        return said
    s = (spec or {}).get("sheet", spec or {})
    swaps = [(str(p["_was"]).split(",")[0].strip(), str(p.get("look") or "").strip())
             for p in s.get("pieces") or [] if isinstance(p, dict) and p.get("_was") and p.get("look")]
    known = ("These are already known not to be of that time and country, each with what stands in its place:\n"
             + "\n".join(f"- {a}: instead, {b}" for a, b in swaps) + "\n") if swaps else ""
    got = clean(ask(url, THEN_ASK.format(period=period.strip(), said=said, known=known), cache))
    return got or said


def clean(txt: str) -> str:
    """The answer as one paragraph of plain words, or "" when it is none (empty, a list of a few words, far too long)."""
    t = re.sub(r"<think>.*?</think>", " ", txt or "", flags=re.S)
    t = re.sub(r"[*#`]+", "", t)
    t = re.sub(r"\s+", " ", t).strip().strip('"')
    # (the question's own opening said back before the answer is no part of the set)
    t = re.sub(r"^This describes a film set\.\s*The film is set in this time and country:[^.]*\.(?:\s*\d+\s*BC\.)?\s*", "", t)
    n = len(t.split())
    return t if 40 <= n <= WORDS_MOST * 2 else ""


def ask(url: str, text: str, cache: Path | None) -> str:
    key = hashlib.sha256(f"world_sheet/1\n{SEED}\n{text}".encode()).hexdigest()[:24]
    fp = cache / f"sheet_{key}.txt" if cache else None
    if fp and fp.exists():
        return fp.read_text()
    body = {"model": "default", "messages": [{"role": "user", "content": text}], "temperature": 0.0, "seed": SEED,
            "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False}}
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=900) as r:
        got = json.loads(r.read())["choices"][0]
        txt = got["message"]["content"].strip()
        # (an answer cut off at its limit is not kept: kept, every later run was handed the cut one again)
        whole = got.get("finish_reason") != "length"
    if fp and whole:
        cache.mkdir(parents=True, exist_ok=True)
        fp.write_text(txt)
    return txt


def main():
    a = sys.argv[1:]
    opt = lambda k: a[a.index(k) + 1] if k in a else ""          # noqa: E731
    spec = json.loads(Path(a[0]).read_text())
    text = prompt(spec, opt("--time"), opt("--mood"), opt("--period"), opt("--asked"))
    got = clean(ask(opt("--url") or "http://127.0.0.1:18100/v1/chat/completions", text,
                    Path(opt("--cache")) if opt("--cache") else None))
    if not got:
        print("world sheet: no usable description")
        return 1
    if opt("--period").strip():              # (asked on its own, after: told as a rule among others it was not kept)
        was = got
        try:
            got = of_then(got, opt("--period"), opt("--url") or "http://127.0.0.1:18100/v1/chat/completions",
                          Path(opt("--cache")) if opt("--cache") else None, spec)
        except OSError:
            pass
        if got != was:
            Path(a[1]).with_suffix(".was.txt").write_text(was)
            print("world sheet: described again with the things of its own time")
    Path(a[1]).write_text(got)
    print(f"world sheet: described in {len(got.split())} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
