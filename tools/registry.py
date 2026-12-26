"""One owner for who and where (10-27 audit: five name resolvers, alias duplicates in look.json with DIFFERENT
looks, plans holding their own copies of the looks, places under several spellings - Watson never got a LoRA,
two Roylotts, two Baker Street bedrooms, Helen's lines moved Holmes's lips).

Every step asks the registry:
    R = registry.Book(book)
    R.person("Stoner")            -> "Helen Stoner"   (the cast name; aliases, Dr./Doctor, a unique surname or
                                                        first name, the narrator label, LoRA folder slugs)
    R.people()                    -> the cast, one name per person (look.json's first-stored spelling)
    R.look("Dr. Watson")          -> his one look (look.json)
    R.place("Baker Street Bedroom (inside)") -> "Baker Street Bedroom"   R.place_look(...) -> its one description
    R.style()                     -> the book's one art style
    R.lora("Dr. Watson")          -> (path, trigger, build hash) or (None, None, None)

look.json is the owner of every look and place description; nothing else is read for them."""
from __future__ import annotations

import json
import re
from pathlib import Path

DEFAULT_STYLE = ("detailed 19th-century book illustration, pen and ink linework with a soft watercolour wash, "
                 "muted period colours")
# What a book's pictures are when nobody chose a style: photographs. The technique only, never content. The same
# words draw everything those pictures are made from (sheets, outfit sheets, LoRA captions, the 3D figure's views,
# prop pictures): 11-24, a book with no chosen style got photographic keys but pen-and-ink sheets - the hatching
# baked onto the 3D figure as wrinkles (a face decades older than its look) and the LoRA learned drawings.
PHOTO_STYLE = "realistic colour photograph, natural skin and cloth texture, soft even light"


def _style_key(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().rstrip(".").strip().lower()


def is_photo(style) -> bool:
    """These style words are the photographic ones (a chosen style never is)."""
    return _style_key(style).startswith(_style_key(PHOTO_STYLE))


def unchosen(style) -> bool:
    """Nobody chose these style words: none at all, the old default a chapter's style.txt holds when no style was
    given, or the photographic words themselves."""
    return _style_key(style) in ("", _style_key(DEFAULT_STYLE), _style_key(PHOTO_STYLE))
SIDE_WORD = re.compile(r"\s*\((inside|outside)\)\s*$", re.I)
TITLE = re.compile(r"^(?:the|mr|mister|mrs|missus|miss|ms|sir|lady|lord|dr|doctor|professor|captain|colonel|father|"
                   r"saint|st)\.?$", re.I)


def person_key(name) -> str:
    """One key per person, whatever the spelling: 'Dr. Watson' = 'Doctor Watson' = folder 'doctor_watson'. A title
    written as it is spoken is the same title (11-24: the recorded text says "Mister", the cast list "Mr.": the two
    were two people, so one got a second sheet without the look set for the other)."""
    s = str(name or "").lower().replace("_", " ")
    s = re.sub(r"\bdr\b\.?", "doctor", s)
    s = re.sub(r"\bmister\b", "mr", s)
    s = re.sub(r"\bmissus\b", "mrs", s)
    return re.sub(r"[^a-z]", "", s)


PLACE_DESC = re.compile(r"^\s*(inside|outside)\s*:", re.I)   # a place's description opens with its side


def place_named(name, desc, places) -> bool:
    """A cast entry that is really a place (11-05: a story's four rooms were listed as characters too, so their
    "creature" LoRAs would train and the director cast the rooms): its name is one of the places, or its
    description is written as a place's ("Inside: ..." / "Outside: ...")."""
    d = desc if isinstance(desc, str) else str((desc or {}).get("look") or "")
    return place_key(name) in {place_key(p) for p in places or {}} or bool(PLACE_DESC.match(d))


def place_key(name) -> str:
    """One key per place: 'Baker Street Bedroom (inside)' = 'Baker Street Bedroom' = 'the baker street bedroom'."""
    s = SIDE_WORD.sub("", str(name or "")).lower()
    s = re.sub(r"^the\s+", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def side_of(name, desc: str = "") -> str:
    """'inside' / 'outside' as the place's own name ("X (inside)") or description ("Inside: ...") says, else ''."""
    m = SIDE_WORD.search(str(name or ""))
    if m:
        return m.group(1).lower()
    m = SIDE_PREFIX.match(str(desc or ""))      # stacked side words: the last one, as place_look reads it (10-29)
    return re.findall(r"(inside|outside)", m.group(0), re.I)[-1].lower() if m else ""


def _words(name: str) -> list:
    return [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", str(name or "")) if not TITLE.match(w)]


def book_of(path):
    """The book folder holding *path* (the book itself, work/video, a chapter, refs ...), or None."""
    p = Path(path).expanduser()
    for d in (p, *p.parents):
        if (d / "work" / "video").is_dir() or ((d / "work").is_dir() and (d / "chapters").is_dir()):
            return d
    return None


_AT: dict = {}


def at(path):
    """The registry of the book holding *path*, cached until its look.json or book.cast.json changes; None outside
    a book."""
    b = book_of(path) if path else None
    if b is None:
        return None
    sig = tuple((f.stat().st_mtime_ns, f.stat().st_size) if f.exists() else None
                for f in (b / "work" / "video" / "look.json", b / "book.cast.json"))
    hit = _AT.get(str(b))
    if hit and hit[0] == sig:
        return hit[1]
    R = Book(b)
    _AT[str(b)] = (sig, R)
    return R


_SENTENCE_START = re.compile(r"(?:^|[.!?:;—–\n\"“‘’”(]\s*)$")


def common_words(text: str) -> set:
    """The words *text* writes in lower case and capitalises only where a sentence starts ("and", "but"), never a
    name. Lower-cased. (The same rule as tts_reader.speakers.common_words, which makes the voice labels; kept here so
    the registry needs no tts_reader of the same age.)"""
    low, named = set(), set()
    for m in re.finditer(r"[A-Za-z][a-z'’]*", text):
        w = m.group(0)
        if w[0].islower():
            low.add(w)
        elif not _SENTENCE_START.search(text[max(0, m.start() - 3):m.start()]):
            named.add(w.lower())
    return low - named


class Looks(dict):
    """{name: look} whose keys are the given spellings (a chapter's cast) and whose lookups take ANY spelling of a
    person: looks.get("Dr. Watson") is Doctor Watson's look, "Stoner" in looks is Helen (10-27: chars.get(w, "")
    gave an empty look for every spelling but the stored one)."""
    def __init__(self, R: "Book", items):
        super().__init__(items)
        self.R = R

    def key(self, name):
        """The key here that is the same person as *name*, or None."""
        if dict.__contains__(self, name):
            return name
        return self.R.key_in(name, list(dict.keys(self)))

    def __contains__(self, name):
        return self.key(name) is not None

    def __getitem__(self, name):
        k = self.key(name)
        if k is None:
            raise KeyError(name)
        return dict.__getitem__(self, k)

    def get(self, name, default=None):
        k = self.key(name)
        return dict.__getitem__(self, k) if k is not None else default


class Book:
    def __init__(self, book):
        self.book = Path(book)
        self.vd = self.book / "work" / "video"
        lp = self.vd / "look.json"
        self.data = json.loads(lp.read_text()) if lp.exists() else {}
        chars = self.data.get("characters") or {}
        self._people, self._looks = [], {}
        for n, d in chars.items():                 # the first-stored spelling of each person owns their look
            if place_named(n, d, self.data.get("places")):     # (a place listed as a character too: not a person)
                continue
            k = person_key(n)
            if k not in self._looks:
                self._people.append(n)
                self._looks[k] = (n, d if isinstance(d, str) else str((d or {}).get("look") or d or ""))
        places = self.data.get("places") or {}
        self._places, self._entries = {}, {}
        for n, d in places.items():                # one description per place: the first non-empty one stored
            if not isinstance(d, str) or not d.strip():
                continue
            k = place_key(n)
            if k and k not in self._places:
                self._places[k] = (SIDE_WORD.sub("", n).strip(), d)
            if k:                                  # every description of it, in stored order, with its side
                self._entries.setdefault(k, []).append((n, d, side_of(n, d)))
        self._voices = {}
        self._narrator = self._narrator_name()
        self._voices = self._voice_map()

    # --- people ---------------------------------------------------------------------------------------------
    def _narrator_name(self):
        try:
            cast = json.loads((self.book / "book.cast.json").read_text())["characters"]
        except (OSError, ValueError, KeyError):
            return None
        n = next((n for n, c in cast.items() if str(c.get("same_as", "")).lower() == "narrator"), None)
        return self.person(n, narrator=False) if n else None

    def _voice_map(self) -> dict:
        """The voice cast's labels (book.cast.json: "Holmes", "Stoner", "Julia", ...) -> cast names, resolved
        together: a label naming one person takes them; a label naming several takes the one no other label has
        ("Julia" is Julia Stoner, so "Stoner" is Helen Stoner). The narrator's label is the narrator."""
        try:
            cast = json.loads((self.book / "book.cast.json").read_text())["characters"]
        except (OSError, ValueError, KeyError):
            return {}
        out, open_ = {}, {}
        for lab, c in cast.items():
            if str(c.get("same_as", "")).lower() == "narrator" and self._narrator:
                out[lab] = self._narrator
                continue
            words = {w.lower() for w in _words(lab)}
            cands = [n for n in self._people if person_key(n) == person_key(lab) or
                     (words and words <= {w.lower() for w in _words(n)})]
            if len(cands) == 1:
                out[lab] = cands[0]
            elif cands:
                open_[lab] = cands
        for lab, cands in open_.items():
            left = [n for n in cands if n not in out.values()]
            if len(left) == 1:
                out[lab] = left[0]
        return out

    def people(self) -> list:
        return list(self._people)

    def narrator(self):
        return self._narrator

    def person(self, name, default=None, narrator: bool = True):
        """The cast name for any spelling of a person, or `default` (never a guess between two people)."""
        s = str(name or "").strip()
        if not s:
            return default
        k = person_key(s)
        if k in self._looks:
            # (one of the book's own people first, whatever they are called: a poem told by "The Narrator", a
            # person of its look list with no voice-cast entry, was nobody: never the same person as himself, so
            # he got no LoRA and no figure, and every shot of the lead was an empty room, 12-26)
            return self._looks[k][0]
        if narrator and s.lower() in ("narrator", "the narrator", "i", "me") and \
                (self._narrator or s.lower() in ("i", "me")):
            return self._narrator or default
        if s in self._voices:              # a voice label ("Stoner" in the timeline: Helen Stoner)
            return self._voices[s]
        words = [w.lower() for w in _words(s)]
        if not words:
            return default
        # every word of the given name in one person's name, and in nobody else's ("Stoner" alone: Helen or Julia?
        # -> no answer; "Helen Stoner" / "Miss Helen" -> Helen)
        hits = [n for n in self._people if set(words) <= {w.lower() for w in _words(n)}]
        if not hits:
            # 11-08 (E26): a voice label with the narration's lead word taken in ("And Peter said to them," gave "And
            # Peter"; the label is made so in tts_reader/speakers.py, now fixed there, but timelines carry it): the
            # talk shot of Peter's 16 s line went unmatched and was dropped. Leading words that the book uses as
            # common words and that are in no cast name are not part of the name
            names = {w.lower() for n in self._people for w in _words(n)}
            while len(words) > 1 and words[0] not in names and words[0] in self._common():
                words = words[1:]
            hits = [n for n in self._people if set(words) <= {w.lower() for w in _words(n)}]
        return hits[0] if len(hits) == 1 else default

    def _common(self) -> set:
        """The book's common words (common_words of its text), read once."""
        if getattr(self, "_common_words", None) is None:
            fs = [self.book / "book.txt"] if (self.book / "book.txt").exists() else \
                sorted((self.book / "chapters").glob("*.txt"))
            self._common_words = common_words("\n\n".join(f.read_text() for f in fs))
        return self._common_words

    def same(self, a, b) -> bool:
        pa, pb = self.person(a), self.person(b)
        return pa is not None and pa == pb

    def key_in(self, name, keys):
        """The one key of *keys* (a plan's cast, a wardrobe, a pin list) that is the same person as *name*: the
        exact spelling, else the same person_key, else the same registry person; None when none or two match."""
        keys = list(keys or [])
        if name in keys:
            return name
        hits = [k for k in keys if person_key(k) == person_key(name)]
        if not hits and self.person(name) is not None:
            hits = [k for k in keys if self.same(k, name)]
        if len({person_key(self.person(k) or k) for k in hits}) != 1:
            return None
        p = self.person(name)                  # several spellings of the one person: the registry's own first
        return p if p in hits else hits[0]

    def aliases(self, name) -> list:
        """Every look.json spelling of this person (the first stored first)."""
        p = self.person(name)
        return [n for n in (self.data.get("characters") or {}) if p and self.person(n) == p]

    def looks(self, names=None, fallback=None) -> "Looks":
        """{name: the registry's look} for *names* (default: the cast); a name the registry does not know keeps
        *fallback*'s look (a plan's own copy) or ''."""
        fb = fallback or {}
        names = self.people() if names is None else list(names)
        return Looks(self, {n: (self.look(n) if self.person(n) else str(fb.get(n) or "")) for n in names})

    def look(self, name) -> str:
        p = self.person(name)
        return self._looks[person_key(p)][1] if p else ""

    def slug(self, name) -> str:
        p = self.person(name) or str(name or "")
        return re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_")[:50] or "x"

    def lora(self, name):
        """(path, trigger, build hash) of the person's LoRA, found under any spelling's folder."""
        cl = self.vd / "charlora"
        p = self.person(name) or str(name or "").strip()     # (a person look.json lacks: their own spelling's folder)
        if not p or not cl.exists():
            return None, None, None
        for d in [cl / self.slug(p)] + sorted(x for x in cl.iterdir() if x.is_dir()):
            if person_key(d.name) == person_key(p) and (d / "build.json").exists():
                b = json.loads((d / "build.json").read_text())
                return b.get("lora"), b.get("trigger"), b.get("hash") or b.get("built")
        return None, None, None

    # --- places ---------------------------------------------------------------------------------------------
    def place(self, name, default=None):
        """The one name of a place, without '(inside)/(outside)'; a place not yet described keeps its own name."""
        s = str(name or "").strip()
        if not s:
            return default
        k = place_key(s)
        return self._places[k][0] if k in self._places else SIDE_WORD.sub("", s).strip()

    def _entry(self, name):
        """(key, description) of the place's one description: the first stored; for a name that says its side ("X
        (outside)") the first stored FOR that side, else none (10-27: a mill described inside AND outside must not
        draw its outside view from the inside's words). 11-09 (E34): a description that says no side is not taken
        for a side either - a house's "(inside)" took the house's unmarked outside words (its stone front, its
        lawn), so its picture was the facade and every shot inside the house was drawn on the lawn. A side with no
        description of its own is described for that side (describe_places)."""
        es = self._entries.get(place_key(name)) or []
        sd = side_of(name)
        # 11-08: never the OTHER side's words ("Ship Deck (inside)", the cabin, took the open deck's "Outside: ..."
        # description and was drawn on the deck); 11-09 (E34): nor the unmarked ones. With none of its own a side is
        # undescribed, and describe_places writes it (as place_slot stores it: a place of its own)
        e = next((e for e in es if e[2] == sd), None) if sd else (es or [None])[0]
        return (e[0], e[1]) if e else (None, "")

    def place_id(self, name) -> str:
        """The place AND its side, as one name: "The Mill (inside)" - what one picture and one layout are
        of (its inside and outside are two pictures; the hero file is named from this)."""
        s = str(name or "").strip()
        sd = side_of(s)
        return (self.place(s) or s) + (f" ({sd})" if sd else "")

    def place_look(self, name) -> str:
        # one side word at the front (10-29: "Outside: Outside: Outside: Inside: A dark oak writing desk ..." - each run
        # wrote its side word in front of the stored one; the last written is the side it was described from)
        d = self._entry(name)[1]
        m = SIDE_PREFIX.match(d or "")
        return (re.findall(r"(inside|outside)", m.group(0), re.I)[-1].capitalize() + ": " + d[m.end():]) if m else d

    def place_entry(self, name):
        """The look.json key whose description place_look(name) returns, or None."""
        return self._entry(name)[0]

    def places(self) -> list:
        return [n for n, _ in self._places.values()]

    def place_key_in(self, name, keys):
        """The key of *keys* that is the same place as *name* (the exact spelling first), or None."""
        keys = list(keys or [])
        if name in keys:
            return name
        hits = [k for k in keys if place_key(k) == place_key(name)]
        return hits[0] if hits else None

    # --- style ----------------------------------------------------------------------------------------------
    def _art(self) -> str:
        a = self.book / "art_style.txt"
        return a.read_text().strip() if a.exists() else ""

    def _chapter_style(self, stem: str | None = None) -> str:
        """The chapter's own style.txt (video.style_guard writes it), else the first chapter's that has one."""
        cands = [self.vd / stem / "style.txt"] if stem else []
        cands += sorted(self.vd.glob("[0-9][0-9]_*/style.txt"))
        for f in cands:
            if f.exists() and f.read_text().strip():
                return f.read_text().strip()
        return ""

    def chosen_style(self, stem: str | None = None) -> str:
        """The style somebody CHOSE for the book, or "": `bookcaster art` (art_style.txt), else a chapter's style.txt
        unless it only holds the words written when nothing was chosen (unchosen)."""
        c = self._art() or self._chapter_style(stem)
        return "" if unchosen(c) else c

    def photographic(self, stem: str | None = None) -> bool:
        """Nobody chose a picture style: the book's pictures, and everything they are made from, are photographs."""
        return not self.chosen_style(stem)

    def style(self, stem: str | None = None) -> str:
        """The book's one art style: `bookcaster art` (art_style.txt), else the chapter's chosen style.txt, else
        photographic (PHOTO_STYLE) - the same words for keys, place pictures, sheets and LoRA captions (10-27: keys
        read only art_style.txt and were drawn photographic while every sheet and LoRA was pen-and-ink watercolour)."""
        return self.chosen_style(stem) or PHOTO_STYLE

    def ref_style(self, stem: str | None = None) -> str:
        """The REFERENCE style: what the character sheets are drawn in and their LoRAs captioned with. A book with
        a chosen style: the chapter's own style.txt, else the old default; never `bookcaster art` itself (10-27
        user: back to realistic keys without retraining the LoRAs - a LoRA carries who someone is, the picture's
        style is the key's). A book nobody chose a style for: photographic, as its pictures are (11-24)."""
        c = self._chapter_style(stem)
        if self._art():
            return c or DEFAULT_STYLE
        return PHOTO_STYLE if unchosen(c) else c

    def direction(self) -> str:
        """The author's own direction for the film, verbatim, and the recording's style notes (a song made by
        tts_reader/song.py: song.json "direction" and "tags"), as one block for the planning prompts; "" for a book.
        11-08: the user's "more festive and merry ..." reached no prompt, and the song's own tags none either.
        <book>/direction.txt: the user's own direction for the film (its theme, what its places look like), any
        book, written by hand; first, before a song's (12-14: a song's direction says only how it sounds, and its
        film's places were drawn with none of what the song is about)."""
        own = ""
        try:
            own = " ".join((self.book / "direction.txt").read_text().split())
        except OSError:
            pass
        try:
            s = json.loads((self.book / "song.json").read_text())
        except (OSError, ValueError):
            s = {}
        d, t = str(s.get("direction") or "").strip(), str(s.get("tags") or "").strip()
        d = " ".join(x for x in (own, d) if x)
        return ((f"THE AUTHOR'S DIRECTION for this film, in their own words (follow it; how is yours to decide): "
                 f"\"{d}\"\n" if d else "") +
                (f"The song recording's own style notes: {t}\n" if t else ""))

    def picture_style(self) -> str:
        """The PICTURE style of the shots flow's keys and place pictures: `bookcaster art` (art_style.txt), else none -
        the image model's own photographic look (the user's choice of 10-27)."""
        return self._art()


SIDE_PREFIX = re.compile(r"^\s*(?:(?:inside|outside)\s*:\s*)+", re.I)


def place_slot(places: dict, name, desc: str = ""):
    """Where a place goes in a {name: description} store -> (key, already described?). The same place (place_key)
    already described for this side is that entry (or one with no side, unless the NAME says its side: 11-09, E34,
    as Book._entry); a place described only for the other side ("The Mill (inside)" stored, "The Mill (outside)"
    asked) is a place of its own under its own name; a new place is stored under its one name, without
    "(inside)"/"(outside)" (10-27: places were stored under every new spelling - two Baker Street bedrooms)."""
    pk, sd = place_key(name), side_of(name, desc)
    same = [(k, side_of(k, v)) for k, v in (places or {}).items()
            if place_key(k) == pk and isinstance(v, str) and v.strip()]
    ok = (sd,) if side_of(name) else ("", sd)
    k = next((k for k, s in sorted(same, key=lambda x: bool(sd) and x[1] != sd) if not sd or s in ok), None)
    if k is not None:
        return k, True
    if same or any(place_key(k) == pk for k in places or {}):
        return str(name).strip(), False
    return SIDE_WORD.sub("", str(name)).strip() or str(name), False


def write_place(book, name, desc, overwrite: bool = False) -> str:
    """Store a place description in look.json in its place_slot; a stored description stays unless *overwrite*.
    -> the name it is stored under."""
    lp = Path(book) / "work" / "video" / "look.json"
    data = json.loads(lp.read_text()) if lp.exists() else {}
    places = data.setdefault("places", {})
    key, known = place_slot(places, name, desc)
    if overwrite or not known:
        places[key] = desc
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return key
