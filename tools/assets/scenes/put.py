"""Where the film's maker puts someone, by hand: a person laid in a bed, sat on a bench, stood by a door, whatever
the shot plan says (`bookcaster put <book> "<who>" "<where>" --pose lying`). Kept in the book's put.json:

    {"put": [{"who": name, "at": place phrase, "pose": "lying" | "sitting" | "standing",
              "place": words of the place's name or "", "from": seconds or null, "to": seconds or null}]}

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
TEXTS = ("picture", "action", "setting")


def read(book: Path) -> list:
    f = Path(book) / "put.json"
    try:
        return [p for p in json.loads(f.read_text()).get("put") or [] if isinstance(p, dict) and p.get("who") and p.get("at")]
    except (OSError, ValueError):
        return []


def write(book: Path, puts: list) -> None:
    f = Path(book) / "put.json"
    if puts:
        f.write_text(json.dumps({"put": puts}, indent=1) + "\n")
    else:
        f.unlink(missing_ok=True)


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
        prev = None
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
            if mine is None and not first:
                named = False
            else:
                if mine is None:
                    mine = {"name": who}
                    sh.setdefault("people", []).append(mine)
                named = True
                if mine.get("at") != at or mine.get("pose") != pose:
                    changed.add(i)
                mine.update(at=at, pose=pose)
                for k in ("pose", "pose_end", "pose_held"):
                    if isinstance(sh.get(k), dict):
                        sh[k][who] = pose
                for q in sh.get("placed") or []:
                    if isinstance(q, dict) and q.get("name") == who:
                        q.update(at=at, pose=pose)
            for k in TEXTS:                            # nobody holds them any more, in this place and time
                if isinstance(sh.get(k), str) and held.search(sh[k]):
                    sh[k] = held.sub("", sh[k])
                    changed.add(i)
            if named and isinstance(sh.get("picture"), str) and who in (sh.get("who") or []) \
                    and f"{who} " not in sh["picture"]:
                sh["picture"] = sh["picture"].rstrip(". ") + f". {who}, {pose} {at}."
    return len(changed)
