"""The face gate (stdlib): a person whose face the engine frame shows toward the camera, large enough to read, must
have a human face in the redraw. It blocks: a key whose person is drawn as a creature, a statue or no face at all
is never kept, whatever else it passes (11-18: a close shot's head drawn as a rough stone with pointed ears was kept
as the "least bad" of two tries, its only recorded misses the outfit and the hair).

keycheck.py asks the vision judge HUMAN_Q on the person's head crop (head top to chin from the engine's own points)
when due() says so; accept.py reads the answer through verdict() and treats a failed gate as BLOCKING: such a try
never wins the pick over one that passes it, and a shot whose every try fails it gets no key.

Why the judge, not a detector score: the check station's whole-body pose model scores face points on anything
face-shaped (the stone head 0.52-0.57, the engine's own depth picture 0.49, real people lying on their side
0.49-0.59 over the knight_1116 and space_1113 runs), so its face scores cannot tell a human face from a monster; no
identity embedding is computed at the check station (scenelook/lookfeat's CLIP head embeddings are a separate lab
pass, not run by story_keys), so there is no similarity floor here.
"""
from __future__ import annotations

FACE_GATE_DEG = 60.0     # head turned at most this far from the camera (keycheck's neck check: "face within 60 deg")
FACE_GATE_HEAD = 0.12    # head top to chin at least this share of the frame's height (scenelook.FACE_BAR: a head
                         # this tall, 77 px of 640, carries a face; below it the judge sees a few pixels)
CROP_PAD = 0.35          # the judge's crop: the square on head top to chin, widened by this many head heights a side
GATE_REV = 2             # raised when the gate's way of judging changes: a picture's kept check (story_keys.early_checked)
#                          is of the same list entry in every word, so an older gate's answer is not kept
CROP_WIDE = 1.0          # the second look at a head the first called no human face: this many head heights a side
CROP_MIN = 336           # ... enlarged to at least this many pixels a side for the judge

HUMAN_Q = ("The picture shows the head of one character in a film frame. What is drawn where the face is? Answer "
           "with one word: human (an ordinary living human face: human skin, two eyes, a nose and a mouth), "
           "creature (an animal's or monster's face, or skin of stone, rock, bark or scales), statue (a carved, "
           "sculpted or doll-like head), mask (a mask or a helmet over the face), none (no face: blank, smeared, "
           "melted or hidden).")
HUMAN_YES = ("human",)
HUMAN_NO = ("creature", "statue", "mask", "none")

# whose face: a moustache or beard on someone who has none, or none on someone who has one, is another person's face
# (the user, 12-09: "sherlock shouldn't ever have a moustache": in a frame of three men the drawing gave Holmes
# Watson's). The judge names the facial hair on the person's sheet (once a sheet) and on the head drawn.
WHISKERS_Q = ("The picture shows one person's face. What hair is on the face below the nose? Answer with one word: "
              "none (clean-shaven, or only the shadow or stubble of a shaved face: no grown moustache and no grown "
              "beard), moustache (a grown moustache: full hair on the upper lip), beard (grown hair on the chin or "
              "jaw, with or without a moustache).")
WHISKERS = ("none", "moustache", "beard")
_SHEET_WHISKERS = {}

BLOCKING = ("human face", "whose face", "unclothed", "lettered")   # accept.py failures(): a try with one of these is never a key
NO_KEY_WHY = "no try drew {who} with a human face of their own"


def _in_frame(pt) -> bool:
    return bool(pt) and 0.0 <= pt[0] < 1.0 and 0.0 <= pt[1] < 1.0


def due(p: dict) -> bool:
    """Whether the gate applies to one person of a check item (keycheck's person dict: creature, face_covered,
    head_to_camera_deg, joints2d with the engine's eye joints, chin and head top as [x, y, seen] in 0-1 units):
    not a creature, face not covered by what they wear, head within FACE_GATE_DEG of the camera, both eyes inside
    the frame and at least one of them seen by the engine (not hidden behind something), head top to chin at
    least FACE_GATE_HEAD of the frame."""
    if p.get("creature") or p.get("face_covered"):
        return False
    deg = p.get("head_to_camera_deg")
    if deg is None or abs(deg) > FACE_GATE_DEG:
        return False
    j2 = p.get("joints2d") or {}
    eyes = [j2.get("FACIAL_L_Eye"), j2.get("FACIAL_R_Eye")]
    if not all(_in_frame(e) for e in eyes) or not any(len(e) > 2 and e[2] for e in eyes):
        return False
    return head_height(j2) >= FACE_GATE_HEAD


WHISKERS_HEAD = 0.045    # a face too small for the gate, at least this tall, is still asked whose whiskers it has: in
                         # wide shots Watson was drawn as a second Holmes, his moustache gone (12-10)


def whiskers_due(p: dict) -> bool:
    """Whether a person the gate is not due for is asked about whiskers alone: as due(), with a head of at least
    WHISKERS_HEAD of the frame (and a sheet to compare with)."""
    if not p.get("sheet") or p.get("creature") or p.get("face_covered") or due(p):
        return False
    deg = p.get("head_to_camera_deg")
    if deg is None or abs(deg) > FACE_GATE_DEG:
        return False
    j2 = p.get("joints2d") or {}
    eyes = [j2.get("FACIAL_L_Eye"), j2.get("FACIAL_R_Eye")]
    if not all(_in_frame(e) for e in eyes) or not any(len(e) > 2 and e[2] for e in eyes):
        return False
    return head_height(j2) >= WHISKERS_HEAD


def ask_whiskers(judge, frame, p: dict) -> dict:
    """whiskers() on a small face's head crop, for a person whiskers_due() says; {} otherwise."""
    if not whiskers_due(p):
        return {}
    c = _head(frame, p)
    r = whiskers(judge, c, str(p["sheet"])) if c is not None else {}
    if r.get("whiskers_ok") is False:   # (read on a small face: counted against the try, never blocking)
        r.update(whiskers_ok=None, whiskers_lost=True, whiskers_small=True)
    return r


def head_height(j2: dict) -> float:
    if "chin" not in j2 or "head_top" not in j2:
        return 0.0
    return max(0.0, j2["chin"][1] - j2["head_top"][1])


def crop_box(j2: dict, W: int, H: int, pad: float = CROP_PAD) -> tuple:
    """The judge's square (pixels x0, y0, x1, y1, clipped to the frame) around head top to chin (facecrop.py's
    rule with a tighter pad: the face, not the shoulders)."""
    hh = head_height(j2) * H
    side = hh * (1 + 2 * pad)
    mx = (j2["head_top"][0] + j2["chin"][0]) / 2 * W
    my = (j2["head_top"][1] + j2["chin"][1]) / 2 * H
    return (int(max(0, mx - side / 2)), int(max(0, my - side / 2)), int(min(W, mx + side / 2)),
            int(min(H, my + side / 2)))


def _head(frame, p: dict, pad: float = CROP_PAD):
    c = frame.crop(crop_box(p.get("joints2d") or {}, frame.width, frame.height, pad))
    if min(c.size) < 8:
        return None
    if max(c.size) < CROP_MIN:
        from PIL import Image
        sc = CROP_MIN / max(c.size)
        c = c.resize((round(c.width * sc), round(c.height * sc)), Image.BICUBIC)
    return c


def ask(judge, frame, p: dict, engine=None) -> dict:
    """The gate's question for one person on one redraw (frame: the PIL picture at the check's 1152 x 640; judge:
    anything with vl_judge.Judge's ask(image, question, max_new_tokens, max_side)) -> {"human_face": answer,
    "human_face_ok": verdict} for a person the gate is due for, else {} (keycheck.py merges it into the person's
    record). engine: the engine's own frame of the shot at the same size. A redraw whose head is a mask or a helmet
    is asked about again on it: a figure that wears its helmet in the engine frame too is drawn as it stands, and
    the gate gives no verdict (a man in a visored helm, part of his figure and so not known as worn, had no key in
    either try, 11-19)."""
    if not due(p):
        return {}
    c = _head(frame, p)
    if c is None:
        return {}
    a = str(judge.ask(c, HUMAN_Q, 4, 512)).strip().lower()
    out = {"human_face": a, "human_face_ok": verdict(a)}
    if out["human_face_ok"] is False and _word(a) == "mask" and engine is not None:
        ce = _head(engine, p)
        ae = str(judge.ask(ce, HUMAN_Q, 4, 512)).strip().lower() if ce is not None else ""
        if _word(ae) == "mask":
            out.update(human_face_ok=None, human_face_engine=ae)
    if out["human_face_ok"] is False and _word(a) != "mask":
        # a blocking answer must hold on a second, wider look (head and shoulders): the tight square alone read a
        # plainly human face under a big hat as "statue" in both tries of two shots, which had no key (12-17)
        cw = _head(frame, p, CROP_WIDE)
        aw = str(judge.ask(cw, HUMAN_Q, 4, 512)).strip().lower() if cw is not None else ""
        out["human_face_wide"] = aw
        if verdict(aw):
            out["human_face_ok"] = None
    if out["human_face_ok"] and p.get("sheet"):
        out.update(whiskers(judge, c, str(p["sheet"])))
    return out


def whiskers(judge, head, sheet: str) -> dict:
    """{"whiskers": [on the sheet, on the head drawn], "whiskers_ok": False when one is clean-shaven and the other
    is not, True when they agree on that} - {} when either answer is no plain word (no verdict). A moustache
    against a beard is not told apart: the judge mixes the two on a small head. "whiskers_lost": the sheet has
    them and the head drawn has none (not blocking)."""
    if sheet not in _SHEET_WHISKERS:
        try:
            from PIL import Image
            im = Image.open(sheet).convert("RGB")
            _SHEET_WHISKERS[sheet] = _word(judge.ask(im, WHISKERS_Q, 4, 768))
        except Exception:                    # noqa: BLE001 - a sheet that cannot be read gives no verdict
            _SHEET_WHISKERS[sheet] = ""
    a, b = _SHEET_WHISKERS[sheet], _word(judge.ask(head, WHISKERS_Q, 4, 512))
    if a not in WHISKERS or b not in WHISKERS:
        return {}
    # blocking only one way: a moustache or beard DRAWN ON someone whose sheet has none. The other way round the
    # sheet's reading decides, and a sheet's shaded jaw was read as a beard: Holmes's, and his clean-shaven heads
    # were thrown out as someone else's in 15 of 16 pictures, 12 shots left without a key (12-09). That way it is
    # an ordinary miss ("face"), counted against the try and never blocking.
    return {"whiskers": [a, b], "whiskers_ok": not (a == "none" and b != "none"),
            **({"whiskers_lost": True} if a != "none" and b == "none" else {})}


def _word(answer) -> str:
    w = str(answer or "").strip().lower().lstrip("*\"' ").split()
    return w[0].strip(".,;:!*\"'") if w else ""


def verdict(answer) -> bool | None:
    """The judge's answer -> True (a human face), False (a creature, statue, mask or no face), None (not asked or
    not understood: no verdict, nothing blocked)."""
    if not answer:
        return None
    w = str(answer).strip().lower().lstrip("*\"' ").split()
    w = w[0].strip(".,;:!*\"'") if w else ""
    if w in HUMAN_YES:
        return True
    if w in HUMAN_NO:
        return False
    return None


def blocked(fails: dict) -> list:
    """The people of an item's fails ({person: [checks]}) that failed a blocking check."""
    return sorted(k for k, fs in (fails or {}).items() if any(f in BLOCKING for f in fs))


LOST = ("arms lost",)     # a part the engine frame shows and the drawing left out: never blocking (a shot keeps a
                         # key), but a try with it loses to any try without it, whatever else that try misses


def rank(fails: dict) -> tuple:
    """Pick order for a try (lower is better): any blocking failure first, then a part lost, then the number of
    failures. (12-09: the user, of the Sitting Room clip: "Sherlock and Helen are missing their arms in several
    shots". The engine frames had both arms; the drawing left them out in 12 of 39 people-tries, and a try with no
    arms was kept over one with them whenever it had fewer misses besides.)"""
    return (bool(blocked(fails)), sum(1 for v in (fails or {}).values() for f in v if f in LOST),
            sum(len(v) for v in (fails or {}).values()))
