"""Where the film's maker puts someone, by hand: a person laid in a bed, sat on a bench, stood by a door, whatever
the shot plan says (`bookcaster put <book> "<who>" "<where>" --pose lying`). Kept in the book's put.json:

    {"put": [{"who": name, "at": place phrase, "pose": "lying" | "sitting" | "standing",
              "place": words of the place's name or "", "from": seconds or null, "to": seconds or null}],
     "shots": [{"t": seconds, "words": what is seen, "framing": "close" | "medium" | "wide" or null}]}

A shot directed by hand (`bookcaster shot <book> 2:46 "<what is seen>" --framing close`): the shot on screen at
that time is seen as the maker says, in those words and that framing, in place of the plan's.

`apply(plan, puts)` writes each into the shot plan before anything reads it: in every shot of the place (and of the
time, when given) that names the person, the person is where and how the maker said; in the first shot of each
visit to the place that does not name them, they are added, so the staging has them there from then on (it carries
people from shot to shot). The shot's own words no longer say someone holds or carries them. Stdlib only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

POSES = ("lying", "sitting", "standing")
HELD = r",?\s*(?:and\s+)?(?:holding|cradling|carrying|rocking|nursing)\s+(?:the\s+|a\s+)?(?:baby\s+|infant\s+|little\s+)?{who}(?:\s+in\s+(?:her|his|their)\s+(?:arms|lap))?"
RESTS = r",?\s*(?:resting|sleeping|nestled|cradled|held)\s+(?:quietly\s+|close\s+)?(?:in\s+[A-Z][\w' ]*?'s\s+(?:arms|lap)|against\s+[A-Z]\w+)"
TEXTS = ("picture", "keyshot", "action", "moment", "setting")
# ... nor that they are in someone's arms or lap: there they are where the maker put them
IN_ARMS = r"{who}\s+(?:lies|lie|rests|sleeps|stands|sits|is|nestles)\s+(?:quietly\s+|asleep\s+)?in\s+[A-Z][\w' ]*?'s\s+(?:arms|lap)"


def read(book: Path) -> list:
    f = Path(book) / "put.json"
    try:
        return [p for p in json.loads(f.read_text()).get("put") or [] if isinstance(p, dict) and p.get("who") and p.get("at")]
    except (OSError, ValueError):
        return []


def read_shots(book: Path) -> list:
    f = Path(book) / "put.json"
    try:
        return [s for s in json.loads(f.read_text()).get("shots") or [] if isinstance(s, dict) and s.get("words")
                and isinstance(s.get("t"), (int, float))]
    except (OSError, ValueError):
        return []


def write(book: Path, puts: list, shots: list | None = None) -> None:
    f = Path(book) / "put.json"
    shots = read_shots(book) if shots is None else shots
    if puts or shots:
        f.write_text(json.dumps({"put": puts, "shots": shots}, indent=1) + "\n")
    else:
        f.unlink(missing_ok=True)


FRAMINGS = ("close", "medium", "wide")
SHOT_TEXTS = ("picture", "keyshot", "action", "moment")


def shot_at(plan: dict, t: float):
    """The id of the shot on screen at a time: the last one that starts at or before it."""
    best = None
    for k in plan:
        s = None if str(k).startswith("_") else seconds(k)
        if s is not None and s <= float(t) + 0.5 and (best is None or s >= best[0]):
            best = (s, k)
    return best[1] if best else None


def named_in(words: str, names: list) -> list:
    """The story's people the words name, in the order they first appear ("Mary, close: ... Baby Jesus" -> Mary,
    Baby Jesus). A name counts as whole words, with or without its leading "The" ("the three shepherds" names no
    one called "The Shepherd")."""
    low, hits = str(words).lower(), []
    for n in names:
        core = re.sub(r"^the\s+", "", str(n).strip(), flags=re.I).lower()
        m = core and re.search(r"(?<![\w'])" + re.escape(core) + r"(?![\w])", low)
        if m:
            hits.append((m.start(), n))
    return [n for _, n in sorted(hits)]


def apply_shots(plan: dict, shots: list) -> list:
    """Each shot directed by hand written into the plan (in place): what is seen there and how it is framed are
    the maker's. When the words name some of the story's people, those are the shot's people (a shot that lists
    none takes the people of the shot before: "Mary, close" was staged with the shepherds there, 12-01). -> the
    ids changed."""
    names = []
    for k in plan:
        rows = plan[k] if isinstance(plan[k], list) and not str(k).startswith("_") else []
        for q in (rows[0].get("people") or []) if rows and isinstance(rows[0], dict) else []:
            if isinstance(q, dict) and q.get("name") and q["name"] not in names:
                names.append(q["name"])
    done = []
    for s in shots:
        sid = shot_at(plan, s["t"])
        if not sid:
            continue
        sh = plan[sid][0]
        words = str(s["words"]).strip()
        for k in SHOT_TEXTS:
            sh[k] = words
        if s.get("framing") in FRAMINGS:
            sh["framing"] = s["framing"]
        for q in (sh.get("people") or []) + (sh.get("placed") or []):   # (what each was doing there is said anew)
            if isinstance(q, dict):
                q.pop("state", None)
                q.pop("facing", None)      # (which way each looks is in the maker's words now, not the plan's)
        who = named_in(words, names)
        if who:
            had = {q.get("name"): q for q in sh.get("people") or [] if isinstance(q, dict)}
            sh["people"] = [had.get(n) or {"name": n} for n in who]
        sh["_directed"] = True
        done.append(sid)
    return done


def seconds(sid: str):
    """A shot's time from its id ("talk-01m03s-000632": 63.0), or None."""
    m = re.search(r"-(\d+)m(\d+)s-", str(sid))
    return int(m.group(1)) * 60.0 + int(m.group(2)) if m else None


def _thing(at: str) -> str:
    """The thing a place phrase names: its last word ("in the manger" -> "manger")."""
    ws = re.findall(r"[a-z']+", str(at).lower())
    return ws[-1] if ws else ""


def _here(put: dict, place: str, shots: list) -> bool:
    """Whether a put is meant for this place: by the words of its name, else where a shot's words name the thing."""
    want = [w for w in re.findall(r"[a-z]+", str(put.get("place") or "").lower())]
    if want:
        return all(w in place.lower() for w in want)
    t = _thing(put["at"])
    return bool(t) and any(t in json.dumps(sh).lower() for sh in shots)


def apply(plan: dict, puts: list) -> int:
    """The plan with every put written into it (in place). -> how many shots were changed."""
    ids = [k for k in plan if not str(k).startswith("_") and isinstance(plan[k], list) and plan[k] and isinstance(plan[k][0], dict)]
    by_place = {}
    for i in ids:
        by_place.setdefault(str(plan[i][0].get("place") or ""), []).append(plan[i][0])
    changed = set()
    for put in puts:
        who, at, pose = str(put["who"]), str(put["at"]).strip(), str(put.get("pose") or "standing")
        held = re.compile(HELD.format(who=re.escape(who)), re.I)
        arms = re.compile(IN_ARMS.format(who=re.escape(who)))
        prev = None
        timed = put.get("from") is not None or put.get("to") is not None
        entered = set()                                # (places this timed put has entered someone into)
        for i in ids:
            sh = plan[i][0]
            place = str(sh.get("place") or "")
            first = place != prev                      # (the first shot of a visit to this place)
            prev = place
            t = seconds(i)
            if not place or not _here(put, place, by_place[place]):
                continue
            if t is not None and ((put.get("from") is not None and t < float(put["from"]))
                                  or (put.get("to") is not None and t > float(put["to"]))):
                continue
            people = sh.get("people") if isinstance(sh.get("people"), list) else None
            mine = next((q for q in people or [] if isinstance(q, dict) and q.get("name") == who), None)
            # a put for a stretch of time enters them at the first shot of it, wherever the visit began (an angel put
            # into 0:24-0:26 of a visit that began at 0:00 was never in any shot, 12-01)
            if timed and place not in entered:
                first = True
            entered.add(place)
            if mine is None and not first:
                named = False
            else:
                if mine is None:
                    mine = {"name": who}
                    # a shot that listed nobody (it carries the people of the shot before) lists its own first: a
                    # list of the put one alone made a talk shot of the put baby, its singer never staged (12-02:
                    # four of the Shepherd's lines framed the manger and were dropped)
                    # (an empty list is the same: 12-03, three talk shots with "people": [] still lost the Shepherd)
                    if not people:
                        sh["people"] = [{"name": n} for n in sh.get("who") or [] if isinstance(n, str) and n != who]
                    sh["people"].append(mine)
                named = True
                if mine.get("at") != at or mine.get("pose") != pose:
                    changed.add(i)
                mine.update(at=at, pose=pose)
                mine.pop("state", None)            # (what the plan had them doing where they were)
                for k in ("pose", "pose_end", "pose_held"):
                    if isinstance(sh.get(k), dict):
                        sh[k][who] = pose
                for q in sh.get("placed") or []:
                    if isinstance(q, dict) and q.get("name") == who:
                        q.update(at=at, pose=pose)
            for q in (sh.get("people") or []) + (sh.get("placed") or []):
                if isinstance(q, dict) and q.get("name") != who:
                    for k in ("holds", "state"):
                        if who.lower() in str(q.get(k) or "").lower():
                            q.pop(k)
                            changed.add(i)
            for k in TEXTS:                            # nobody holds them any more, in this place and time
                if isinstance(sh.get(k), str) and (held.search(sh[k]) or arms.search(sh[k])
                                                   or (who in sh[k] and re.search(RESTS, sh[k]))):
                    sh[k] = arms.sub(f"{who} is {pose} {at}", held.sub("", sh[k]))
                    if who in sh[k]:
                        sh[k] = re.sub(RESTS, "", sh[k])
                    changed.add(i)
            if named and isinstance(sh.get("picture"), str) and who in (sh.get("who") or []) \
                    and f"{who} " not in sh["picture"]:
                sh["picture"] = sh["picture"].rstrip(". ") + f". {who}, {pose} {at}."
    return len(changed)
