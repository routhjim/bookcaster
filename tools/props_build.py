"""The PHYSICAL props of a chapter, classified (any book; book data in, book data out).

CLASSIFY (tools/stage_templates/prop_classes.json, logged; plan()): each chapter prop (anim/keyframes.json "props")
is PHYSICAL, SET dressing (the sets), a CHARACTER feature (the character models / wardrobe) or SKY/FX; physical
props group into FAMILIES with STATES ("Sword, heated", "Dark Blue Sword" = states of the sword); the library props
the chapter's staged shots use (an anvil, tongs) are added. Each family has a MOBILITY (fixed / movable / semi) and,
for articulated ones, JOINTS. -> <book>/work/video/stage/props/plan.json.
The textured prop models that were built from this plan (image-to-3D shape, Blender paint; the 3D flow of October)
were removed on 12-19 with that flow.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import numpy as np
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import characters as CH  # noqa: E402

BLENDER = os.path.expanduser("~/opt/blender/current/blender")
CLASSES = json.loads((HERE / "stage_templates" / "prop_classes.json").read_text())


def log(m):
    sys.stderr.write(f"{time.strftime('%H:%M:%S')} {m}\n")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def classify(name):
    """(class, rule) for one chapter prop name; physical rules first, by word -- except a vision / ghost (fx)
    and a name whose HEAD noun is a set word (10-21: "Stone Well" became the 'stone' prop instead of the
    star-iron; "Vision of Forge" became a hearth prop)."""
    low = name.lower()
    if re.search(r"\b(vision|ghostly|translucent|apparition)\b", low):
        return "fx", {"word": "vision"}
    head = (re.findall(r"[a-z]+", low) or [""])[-1]
    if head in CLASSES["set"]:
        return "set", {"word": head}
    for r in CLASSES["physical"]:
        for w in r["words"]:
            if re.search(rf"\b{re.escape(w)}", low):
                state = None
                rest = re.sub(rf"\b{re.escape(w)}\w*", "", low).replace(",", " ").strip()
                for sw in (r.get("state_words") or {}):
                    if sw in rest:
                        state = sw
                return "physical", dict(r, state=state, word=w)
    for k in ("character", "fx", "set"):
        for w in CLASSES[k]:
            if re.search(rf"\b{re.escape(w)}", low):
                return k, {"word": w}
    return "unknown", {}


SIMILE_RX = re.compile(r",?\s*\b(?:about |roughly |nearly |almost )?(?:the size of|the shape of|shaped like|as (?:big|large|"
                       r"long|heavy) as|like)\s+(?:a|an|the)\s+[^,.;]+", re.I)


def literal_desc(desc: str) -> str:
    """A prop description as an image model reads it: comparisons drawn literally are cut (10-22: "a large dark stone
    the size of a sleeping dog" drew a bronze dog twice; the class's size_m carries the size)."""
    out = SIMILE_RX.sub("", desc or "")
    return re.sub(r"\s{2,}", " ", out).strip(" ,")


def shot_props(s) -> set:
    """The props a staged shot uses: its set props, held items and prop states."""
    here_ = set()
    for pr in (s.get("set") or {}).get("props", []):
        if "contact proxy" in (pr.get("name") or "") or pr.get("prop") in ("box", "facade"):
            continue
        here_.add(pr.get("prop") or pr.get("name"))
    for f in s.get("figures", []):
        here_.update((f.get("holds") or {}).values())
        for e in (s.get("end") or {}).get("figures", []):
            here_.update((e.get("holds") or {}).values())
    here_.update(((s.get("props_state") or {}).get("props") or {}).keys())
    return here_


def moment_bases(cd, moments) -> set:
    """The prop families a set of moments uses (11-24: a time window of a chapter builds only these): their
    keyframes' props and, once the scene layer has run, their staged shots'."""
    cd = Path(cd)
    kp = cd / "anim" / "keyframes.json"
    names = {p for f in (json.loads(kp.read_text()).get("frames") or [] if kp.exists() else [])
             if f.get("shot") in moments for p in f.get("props") or []}
    for mid in moments:
        sp = cd / "stage" / "shots" / f"{mid}.json"
        if sp.exists():
            names |= shot_props(json.loads(sp.read_text()))
    return {classify(n)[1].get("base") or n for n in names if n}


def plan(book, chapter):
    vd = CH.vdir_of(book)
    cd = vd / chapter
    kf = json.loads((cd / "anim" / "keyframes.json").read_text())
    props = dict(kf.get("props") or {})
    # library props the staged shots use (set props and held items), if the scene layer has run
    sd = cd / "stage" / "shots"
    used = set()
    refs = {}                                          # base -> number of shots that reference it
    shot_files = sorted(sd.glob("*.json")) if sd.exists() else []
    for p in shot_files:
        s = json.loads(p.read_text())
        here_ = shot_props(s)
        used |= here_
        for u in here_:
            if u:
                b_ = classify(u)[1].get("base") or u
                refs[b_] = refs.get(b_, 0) + 1
    for u in sorted(x for x in used if x):
        if not any(classify(n)[1].get("base") == classify(u)[1].get("base") for n in props) and classify(u)[0] == "physical":
            props[u.title()] = f"a {u}"
    # physical props the PROMPTS name though no keyframe lists them (an anvil under the hammer): only before the
    # scene layer has run (after it, the shots ARE the prop set)
    txt = " ".join((f.get("prompt", "") + " " + f.get("motion", "")) for f in kf.get("frames", [])).lower()
    have = {classify(n)[1].get("base") for n in props}
    try:
        placewords = {re.findall(r"[a-z]+", n_.lower())[-1] for n_ in json.loads((vd / "look.json").read_text())
                      .get("places", {}) if re.findall(r"[a-z]+", n_.lower())}       # a place's HEAD noun only
    except (OSError, ValueError):
        placewords = set()
    for r in CLASSES["physical"]:
        if r["base"] in have or shot_files:
            continue
        # as a NOUN only: after an article / possessive / number (10-21: "Edric bows to the King" built a bow)
        det = r"\b(?:a|an|the|his|her|their|its|this|that|one|two)\s+(?:[a-z'-]+\s+){0,2}"
        # ...and as the HEAD noun ("the stone walls" is walls), never a word of a place's name ("the forge" is the
        # building, not a hearth prop; 10-21)
        head = r"(?!\s+(?!(?:in|on|at|by|of|with|to|from|and|or|as|is|was|that|which|under|over|beside|near)\b)[a-z]{3,}\b)"
        # a word an existing prop's description already uses for itself ("a dark, shimmering stone" = the star-iron)
        dw = " ".join(str(v) for n_, v in props.items() if classify(n_)[0] == "physical").lower()
        hits = sum(len(re.findall(rf"{det}{re.escape(w)}s?\b{head}", txt)) for w in r["words"]
                   if w not in placewords and not re.search(rf"\b{re.escape(w)}\b", dw))
        if hits >= 2:
            props[r["base"].title()] = f"a {r['base']} (named {hits}x in the chapter's shots)"
    fams, rows = {}, []
    for name, desc in props.items():
        cls, r = classify(name)
        rows.append({"name": name, "class": cls, "base": r.get("base"), "state": r.get("state"), "rule": r.get("word")})
        if cls != "physical":
            continue
        fam = fams.setdefault(r["base"], {"base": r["base"], "mobility": r["mobility"], "size_m": r["size_m"],
                                          "joints": r.get("joints"), "light": r.get("light"), "names": [],
                                          "states": {}, "desc": {}})
        fam["names"].append(name)
        fam["desc"][name] = literal_desc(desc)
        if r.get("state"):
            fam["states"][r["state"]] = dict((r.get("state_words") or {}).get(r["state"]) or {}, name=name)
    # STATES WITH THEIR OWN SHAPE get their own mesh (a sub-family "<base>__<state>" on the same library entry):
    # a cracked ingot, a glowing finished sword, the dark-blue sword; plus the FORGING WORK state of a family
    # (prop_classes "work_state": the sword's rough blank on the anvil)
    for b, fam in list(fams.items()):
        for st_, sd in fam["states"].items():
            # a MATERIAL / CONDITION state (heated, cracked, dark blue) is DERIVED from the base mesh (same geometry:
            # tint, emission, cracks); only a state whose class entry says "shape": true gets its own picture + shape
            fx_ = {k: v for k, v in sd.items() if k != "name"}
            fams[f"{b}__{slug(st_)}"] = {"base": b, "state_of": b, "state": st_, "mobility": fam["mobility"],
                                         "derive": not fx_.get("shape"), "state_fx": fx_,
                                         "size_m": fam["size_m"], "joints": fam.get("joints"), "light": fam.get("light"),
                                         "names": [sd["name"]], "states": {}, "desc": {sd["name"]: fam["desc"].get(sd["name"], "")}}
        rule = next((r for r in CLASSES["physical"] if r["base"] == b), {})
        ws = rule.get("work_state")
        if ws:
            fams[f"{b}__{slug(ws['name'])}"] = {"base": ws.get("library", b), "state_of": b, "state": ws["name"],
                                                "ref_prompt": ws.get("ref_prompt"),
                                                "mobility": fam["mobility"], "size_m": fam["size_m"], "joints": None,
                                                "light": None, "names": [ws["name"]], "states": {},
                                                "desc": {ws["name"]: ws["desc"]}}
    # THE BOOK'S PROP SET = what the staged shots reference (grounded props, held items, set props of the sets
    # used): anything else is not built and is pruned from the registry (a library entry is never instantiated
    # for a book unless a shot needs it)
    pruned = {}
    if shot_files:
        for k in list(fams):
            b_ = k.split("__")[0]
            if refs.get(b_, 0) == 0 and refs.get(fams[k]["base"], 0) == 0:
                pruned[k] = "0 shot references"
                del fams[k]
        for k, f in fams.items():
            f["shot_refs"] = refs.get(k.split("__")[0], 0) or refs.get(f["base"], 0)
    out = vd / "stage" / "props"
    out.mkdir(parents=True, exist_ok=True)
    pl = {"chapter": chapter, "classified": rows, "families": fams, "pruned": pruned, "shot_refs": refs}
    (out / "plan.json").write_text(json.dumps(pl, indent=1))
    return vd, pl


PRIORITY = ("sword", "hammer", "tongs", "ingot", "lantern", "shield")


# ------------------------------------------------------------------------------------------------ freeze / gate
FROZEN_FILES = ("model.blend", "model.json", "job.json", "ref_used.txt", "ref_rgba.png")


def _approvals(vd):
    p = vd / "stage" / "approvals.json"
    return p, (json.loads(p.read_text()) if p.exists() else {"items": {}})


def frozen(vd):
    """{prop: frozen record} from the book's approvals.json (items "prop:<name>" with a "frozen" record)."""
    _, ap = _approvals(vd)
    return {k.split(":", 1)[1]: e["frozen"] for k, e in ap.get("items", {}).items()
            if k.startswith("prop:") and e.get("frozen")}

