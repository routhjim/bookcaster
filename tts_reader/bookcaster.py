"""bookcaster: plain, non-interactive steps for turning a public-domain book
into a cast, scored audiobook. Built for an agent (or a person) to drive:

    bookcaster search "sherlock holmes"        find books on Project Gutenberg
    bookcaster fetch 1661                      download one into the library
    bookcaster chapters <book>                 list its chapters
    bookcaster pick <book> 8 | "speckled"      choose what to record
    bookcaster cast <book> [--do "..."]        propose / direct the cast
    bookcaster voices [--filter old] [--mine]  the voice library
    bookcaster voice-add <recording> --name N  make a voice from your own recording
    bookcaster voice-remove <name>             delete one of your recorded voices
    bookcaster audition <book> Holmes          hear a character's voice
    bookcaster music <book> ["style"]          set / show the music style
    bookcaster pace <book> [1.25] [--who Name]  set / show the listening speed (pitch kept); --who: one voice's own
    bookcaster art <book> ["style"]            set / show the picture style (--sample)
    bookcaster make <book> [--level L]         record it (background job); L, cheapest first:
                                               audio | music (default) | pictures | moments | animated
    bookcaster video <book> [--level L]        picture/animated video of what's recorded
    bookcaster estimate <book>                 rough box time for each level
    bookcaster sfx <book>                      add sound effects to recorded chapters (job)
    bookcaster storyboard <book>               review pack before recording: voices, looks,
                                               music, art (out/storyboard/; background job)
    bookcaster look <book> [--do "N = desc"]   show / change how a character looks
    bookcaster redraw <book> 12:30 [p021]      redraw pictures you don't like
                    [--music-only]             redo just the music, keep the voices
                    [--music-only --chapter N] new music for one chapter (planned afresh)
    bookcaster jellyfin [<book>]               copy finished videos to the Jellyfin server
    bookcaster status [<book>]                 what's running / done
    bookcaster stop <book>                     cancel a job
    bookcaster library                         books on this machine
    bookcaster services                        the voice / music / LLM servers

A book lives in $BOOKCASTER_HOME/<slug>/ (default ~/audiobooks): book.txt
(the download), meta.json, chapters/ (what was picked), book.* caches (cast,
speaker attribution, delivery cues), work/ (renders, music) and out/ (the
finished MP3s: the ones to download).
"""

from __future__ import annotations

import argparse
import fcntl
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

HOME = Path(os.environ.get("BOOKCASTER_HOME", Path.home() / "audiobooks")).expanduser()
ARCHIVE = Path(os.environ.get("BOOKCASTER_ARCHIVE", Path.home() / "dev-nvme" / "bookcaster-archive")).expanduser()


def _settings_of_the_login(home: Path = None):
    """The BOOKCASTER_* settings of the user's login (~/.config/environment.d/*.conf), for a shell that was started
    without them (a job directed by the box's model because its caller's shell had no director set, 11-29)."""
    for f in sorted(((home or Path.home()) / ".config" / "environment.d").glob("*.conf")):
        try:
            for ln in f.read_text().splitlines():
                k, eq, v = ln.strip().partition("=")
                if eq and k.startswith("BOOKCASTER_") and v.strip():
                    os.environ.setdefault(k, v.strip().strip('"'))
        except OSError:
            pass


_settings_of_the_login()
LLM_URL = os.environ.get("BOOKCASTER_LLM_URL", "http://127.0.0.1:18100/v1/chat/completions")
LLM_MODEL = os.environ.get("BOOKCASTER_LLM_MODEL", "flashnext-c2t8")
# The director's own chat model (text only: the passes that write the shots and their direction). Unset: the model
# above. Everything that sends pictures stays on LLM_URL.
DIRECTOR_URL = os.environ.get("BOOKCASTER_DIRECTOR_URL", "").strip()
DIRECTOR_MODEL = os.environ.get("BOOKCASTER_DIRECTOR_MODEL", "").strip()
JOB_ENV = ("BOOKCASTER_LLM_URL", "BOOKCASTER_LLM_MODEL", "BOOKCASTER_DIRECTOR_URL", "BOOKCASTER_DIRECTOR_MODEL",
           # the vision judge's model (tools/vl_judge.py: VL_URL a server to ask in place of the local 8B, 12-04;
           # VL_FALLBACK_URL the one asked when it does not answer: the box's own model with pictures on, 12-05)
           "VL_URL", "VL_FALLBACK_URL", "VL_THINK", "VL_THINK_TOKENS", "VL_SEES_S",
           # (a trial of the keys held by their frame's outlines too: assets/story_keys.py, 12-15)
           "STORY_KEYS_LINES",
           # (settings of a set's light to try on one build: sets/place_build.py room_post)
           "SET_POST",
           # (the director another way for one job, its shots in a folder of their own: tools/shot_flow.py SHOTS_AS)
           "BOOKCASTER_SHOTS_AS", "BOOKCASTER_DIRECT_SCENE_PLAN", "BOOKCASTER_DIRECT_WHOLE_SCENE",
           "BOOKCASTER_DIRECT_EFFORT", "BOOKCASTER_DIRECTOR_CONTEXT", "BOOKCASTER_DIRECT_TEMP",
           "BOOKCASTER_DIRECT_THINK_TOKENS",
           # (a trial of the keys drawn wholly anew over the engine's depth: tools/assets/story_keys.py)
           "STORY_KEYS_FACES")
# tokens the director's server holds, the answer's included (BOOKCASTER_DIRECTOR_CONTEXT: a server that holds more)
DIRECTOR_CONTEXT = int(os.environ.get("BOOKCASTER_DIRECTOR_CONTEXT", "") or 64000)
DIRECTOR_CHARS_PER_TOKEN = 3.0   # a prompt's size in tokens, taken on the safe side
DIRECTOR_ANSWER_S = 5.0          # how long the server may take to answer /v1/models
from . import director as _director_words      # noqa: E402
DIRECTOR_LOCK = _director_words.LOCK     # it serves one request at a time: the director's calls go one by one
_DIRECTOR: dict = {}             # this process's choice, made once: {"llm": (url, model)}


def director_llm(log=print) -> tuple:
    """(url, model) for the director's requests: BOOKCASTER_DIRECTOR_URL / _MODEL when set and the server answers
    /v1/models within DIRECTOR_ANSWER_S, else the usual model (said once, when a set server does not answer)."""
    if "llm" not in _DIRECTOR:
        use = (LLM_URL, LLM_MODEL)
        if DIRECTOR_URL and DIRECTOR_URL != LLM_URL:
            try:
                with urlopen(DIRECTOR_URL.rsplit("/chat/", 1)[0] + "/models", timeout=DIRECTOR_ANSWER_S) as r:
                    r.read(1)
                use = (DIRECTOR_URL, DIRECTOR_MODEL or LLM_MODEL)
                log(f"director: its own model at {DIRECTOR_URL}")
            except Exception as e:                # noqa: BLE001  (any failure to answer: the usual model)
                log(f"!!! director: {DIRECTOR_URL} did not answer in {DIRECTOR_ANSWER_S:g} s ({e.__class__.__name__}): "
                    f"the usual model at {LLM_URL} directs")
        _DIRECTOR["llm"] = use
    return _DIRECTOR["llm"]


def director_call(fn, chars: int, max_tokens: int, log=print):
    """One request of the director: fn(url, model) -> its result, on the director's own model when there is one,
    one request at a time. A prompt too long for that server (DIRECTOR_CONTEXT, with the answer) and a request the
    server fails go to the usual model, and after a failure so does the rest of the run."""
    url, model = director_llm(log)
    if (url, model) == (LLM_URL, LLM_MODEL):
        return fn(LLM_URL, LLM_MODEL)
    need = int(chars / DIRECTOR_CHARS_PER_TOKEN) + int(max_tokens)
    if need > DIRECTOR_CONTEXT:
        log(f"director: a request of about {need} tokens with its answer is over the {DIRECTOR_CONTEXT} of {url}: "
            f"asked of the usual model")
        return fn(LLM_URL, LLM_MODEL)
    try:
        with DIRECTOR_LOCK:
            return fn(url, model)
    except OSError as e:                          # (refused, unreachable, timed out, an HTTP error)
        log(f"!!! director: {url} failed ({e.__class__.__name__}: {e}): the usual model at {LLM_URL} directs from here on")
        _DIRECTOR["llm"] = (LLM_URL, LLM_MODEL)
        return fn(LLM_URL, LLM_MODEL)


FISH_URL = os.environ.get("BOOKCASTER_FISH_URL", "http://127.0.0.1:5014/v1/audio/speech")
ACE_URL = os.environ.get("BOOKCASTER_ACE_URL", "http://127.0.0.1:8001")
STACK = Path(__file__).resolve().parents[1] / "tools" / "fish_stack.sh"
TTS = [sys.executable, "-m", "tts_reader"]
# add_voice.py needs faster-whisper, which lives in the Fish adapter's venv.
WHISPER_PY = Path(os.environ.get("BOOKCASTER_WHISPER_PYTHON",
                                 Path.home() / "tts-ab" / ".venv-qwen" / "bin" / "python"))
VOICES_DIR = Path(os.environ.get("F5_VOICES_DIR")
                  or Path.home() / ".local" / "share" / "tts_reader" / "f5_voices").expanduser()
USER_SOURCE = "user recording"
CHARS_PER_SEC = 16.0          # Fish narration pace, for time estimates
# What a recording includes, cheapest first; each level adds to the one before:
# voices; + a score; + the still-picture video; + animated key moments;
# fully animated (lip-synced dialogue, moving narration scenes).
LEVELS = ["audio", "music", "pictures", "moments", "animated"]


def at_least(level: str, floor: str) -> bool:
    return LEVELS.index(level) >= LEVELS.index(floor)
UA = {"User-Agent": "bookcaster/0.1 (personal audiobook tool)"}
_DEPTH = [0]            # how deep in the job runners this process is (see _set_status: one writer of the outcome)


def _runner(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        _DEPTH[0] += 1
        try:
            return fn(*a, **k)
        finally:
            _DEPTH[0] -= 1
    return run


# --- small helpers -------------------------------------------------------------

def slugify(text: str) -> str:
    s = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"[\s_-]+", "_", s).strip("_")[:60] or "book"


def book_dir(name: str) -> Path:
    """A book by slug, by path, or by a unique part of its slug."""
    p = Path(name).expanduser()
    if p.is_dir() and (p / "book.txt").exists():
        return p.resolve()
    if (HOME / name / "book.txt").exists():
        return HOME / name
    hits = [d for d in HOME.glob("*") if (d / "book.txt").exists() and slugify(name) in d.name]
    if len(hits) == 1:
        return hits[0]
    if hits:
        sys.exit(f"'{name}' matches several books: {', '.join(d.name for d in hits)}")
    sys.exit(f"no book '{name}' in {HOME} — `bookcaster library` lists them")


def minutes(chars: int) -> float:
    return chars / CHARS_PER_SEC / 60


def http_ok(url: str) -> bool:
    try:
        with urlopen(url, timeout=5):
            return True
    except Exception:
        return False


def tts(*args, capture=False, log=None) -> subprocess.CompletedProcess:
    cmd = [*TTS, *map(str, args)]
    if log is not None:
        with open(log, "a") as fh:
            fh.write(f"\n$ {' '.join(cmd[2:])}\n")
            fh.flush()
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return subprocess.run(cmd, capture_output=capture, text=True)


def stem(book: Path) -> Path:
    """Where the book's shared caches live: book.speakers.json, book.cast.json..."""
    return book / "book"


def chapter_files(book: Path) -> list[Path]:
    return sorted((book / "chapters").glob("[0-9][0-9]_*.txt"))


# --- finding and fetching books -----------------------------------------------

def search(query: str, limit: int = 12) -> list[dict]:
    """Project Gutenberg's own catalog search (most-downloaded first)."""
    url = f"https://www.gutenberg.org/ebooks/search.opds/?query={quote_plus(query)}"
    with urlopen(Request(url, headers=UA), timeout=30) as resp:
        root = ET.fromstring(resp.read())
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns):
        m = re.search(r"/ebooks/(\d+)", e.findtext("a:id", "", ns))
        if not m:
            continue
        out.append({"id": int(m.group(1)), "title": e.findtext("a:title", "", ns).strip(),
                    "author": (e.findtext("a:content", "", ns) or "").strip()})
    return out[:limit]


def _gutenberg_urls(book_id: int) -> list[str]:
    """The main site's text, then Project Gutenberg's own mirror (the main site has outages)."""
    stem = "/".join(str(book_id)[:-1]) or "0"
    mirror = f"https://gutenberg.pglaf.org/{stem}/{book_id}/{book_id}"
    return [f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt", mirror + "-0.txt", mirror + ".txt"]


def fetch(book_id: int, name: str | None = None, title: str | None = None, author: str | None = None) -> Path:
    """Download a Gutenberg book's plain text into the library."""
    raw, err = None, None
    for url in _gutenberg_urls(book_id):
        try:
            with urlopen(Request(url, headers=UA), timeout=120) as resp:
                raw = resp.read().decode("utf-8", "replace")
            break
        except OSError as e:
            err = e
    if raw is None:
        raise SystemExit(f"could not download book {book_id} from Project Gutenberg or its mirror: {err}")
    m_t, m_a = re.search(r"^Title:\s*(.+)$", raw, re.M), re.search(r"^Author:\s*(.+)$", raw, re.M)
    title = title or (m_t.group(1).strip() if m_t else f"Gutenberg {book_id}")   # the mirror's files carry no header
    author = author or (m_a.group(1).strip() if m_a else "")
    d = HOME / (name or slugify(title))
    d.mkdir(parents=True, exist_ok=True)
    (d / "book.txt").write_text(raw, encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({
        "title": title, "author": author, "gutenberg_id": book_id, "source": url,
        "license": "Project Gutenberg (public domain in the USA); see the license text in book.txt",
        "fetched": time.strftime("%Y-%m-%d")}, indent=1))
    if not (d / "pace.txt").exists():
        set_pace(d, DEFAULT_PACE)          # pace.txt is the one owner of a book's pace (10-27)
    return d


def abridge(book: Path, listen_min: float, name: str | None = None, outline_only: bool = False,
            rate: list[str] | None = None, trim: bool = True) -> int:
    """A shorter version of *book* as a new book: about listen_min minutes at the book's pace."""
    from . import condense
    from .speakers import NO_THINKING, post_chat

    def chat(prompt: str, max_tokens: int) -> str:
        r = post_chat(LLM_URL, {"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.3, "max_tokens": max_tokens,
                                "chat_template_kwargs": NO_THINKING}, timeout=900)
        return r["choices"][0]["message"]["content"]

    hand = {}
    for x in rate or []:
        m = re.fullmatch(r"[Ss]?(\d+)=([0-5])", x)
        if not m:
            raise SystemExit(f"--rate takes S<number>=<0-5>, not {x!r}")
        hand[int(m.group(1))] = int(m.group(2))
    pace = book_pace(book)
    target = listen_min * 60 * pace * CHARS_PER_SEC
    d = HOME / (name or f"{book.name}_{listen_min:g}min")
    work = d / "work" / "abridge"
    work.mkdir(parents=True, exist_ok=True)
    out, rep = condense.condense(load_book_text(book), target, chat, work / "state.json",
                                 ratings=hand, outline_only=outline_only, trim=trim)
    st = json.loads((work / "state.json").read_text(encoding="utf-8"))
    (work / "outline.txt").write_text(condense.outline(st["scenes"]), encoding="utf-8")
    (work / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f"{rep['scenes']} scenes: {rep['full']} shown, {rep['brief']} told in a sentence, {rep['cut']} left out "
          f"(the list: {work / 'outline.txt'})")
    if out is None:
        print(f"planned ~{minutes(rep['planned_chars']) / pace:.0f} min of listening; change a scene with "
              f"--rate S<number>=<0-5>, then run again without --outline-only")
        return 0
    (d / "book.txt").write_text(out, encoding="utf-8")
    meta = json.loads((book / "meta.json").read_text()) if (book / "meta.json").exists() else {}
    meta.update(abridged_from=book.name, abridged_minutes=listen_min)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    if not (d / "pace.txt").exists():
        set_pace(d, pace)
    q = rep["quotes"]
    print(f"saved '{d.name}': ~{minutes(len(out)) / pace:.0f} min of listening at {pace:g}x "
          f"({len(out) / max(1, rep['source_chars']):.0%} of the book); "
          f"{q['not_in_source']} of {q['spoken_sentences']} spoken sentences are not word for word from the book")
    return 0


def load_book_text(book: Path) -> str:
    from .cli import _load_text

    return _load_text(str(book / "book.txt"), strip_gutenberg=True)


def chapters_of(book: Path):
    from .chapters import DEFAULT_HEADING, detect_chapters

    return detect_chapters(load_book_text(book), pattern=DEFAULT_HEADING)


def pick(book: Path, selectors: list[str]) -> list[Path]:
    """Write the chosen chapters to chapters/NN_<title>.txt (and the whole
    selection to selection.txt, which the cast is built from)."""
    chs = chapters_of(book)
    chosen: list[int] = []
    for sel in selectors:
        sel = sel.strip()
        if sel.lower() in ("all", "*"):
            chosen += range(len(chs))
        elif re.fullmatch(r"\d+(-\d+)?", sel):
            a, _, b = sel.partition("-")
            chosen += range(int(a) - 1, int(b or a))
        else:
            hits = [i for i, c in enumerate(chs) if sel.lower() in c.title.lower()]
            if not hits:
                sys.exit(f"no chapter title contains '{sel}' — see `bookcaster chapters`")
            chosen += hits
    chosen = sorted({i for i in chosen if 0 <= i < len(chs)})
    if not chosen:
        sys.exit("nothing picked")
    out = book / "chapters"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    files = []
    for i in chosen:
        c = chs[i]
        f = out / f"{i + 1:02d}_{slugify(c.title)[:40]}.txt"
        f.write_text(c.title + "\n\n" + c.text.strip() + "\n", encoding="utf-8")
        files.append(f)
    (book / "selection.txt").write_text(
        "\n\n".join(f.read_text(encoding="utf-8") for f in files), encoding="utf-8")
    return files


# --- cast -----------------------------------------------------------------------

# Voice sources kept out of casting (comma-separated, matched in name or
# description). EARS: declined by the user (its emotion clips need Qwen).
EXCLUDE = [x for x in os.environ.get("BOOKCASTER_EXCLUDE_VOICES", "ears_").split(",") if x]


def cast_args(book: Path) -> list:
    args = ["cast", book / "selection.txt", "--cache-stem", stem(book),
            "--llm-url", LLM_URL, "--llm-model", LLM_MODEL, "--no-play"]
    for x in EXCLUDE:
        args += ["--exclude-voices", x]
    return args


def voice_map(book: Path) -> str:
    r = tts(*cast_args(book), "--do", "map", capture=True)
    m = re.search(r'--voice-map "([^"]+)"', r.stdout or "")
    if not m:
        sys.exit("couldn't read the cast — run `bookcaster cast <book>` first\n"
                 + (r.stdout or "")[-1500:] + (r.stderr or "")[-1500:])
    return m.group(1)


def speaker_lines(book: Path) -> dict[str, list[str]]:
    """Each character's quotes, from the cached attribution."""
    from .speakers import attribute_segments, segment_dialogue
    from .textprep import prepare_for_speech

    text = prepare_for_speech((book / "selection.txt").read_text(encoding="utf-8"))
    segs = segment_dialogue(text)
    attribute_segments(segs, attributor=None, cache_path=Path(str(stem(book)) + ".speakers.json"),
                       log=lambda *a, **k: None)
    lines: dict[str, list[str]] = {}
    for s in segs:
        if s.kind == "quote" and s.speaker:
            lines.setdefault(s.speaker, []).append(s.text.strip())
    return lines


def audition(book: Path, who: str, text: str | None = None) -> Path:
    vm = dict(kv.split("=", 1) for kv in voice_map(book).split(","))
    key = next((k for k in vm if k.lower() == who.lower()), None) or next(
        (k for k in vm if who.lower() in k.lower()), None)
    if key is None:
        sys.exit(f"'{who}' isn't in the cast: {', '.join(vm)}")
    voice = vm[key]
    if not text:
        quotes = speaker_lines(book).get(key) or []
        # A whole sentence of theirs, not a fragment cut by a speech tag.
        good = sorted((q for q in quotes if 40 <= len(q) <= 260 and q[:1].isupper()),
                      key=len, reverse=True)
        text = (good or quotes or ["I have nothing to say."])[0]
    body = json.dumps({"input": text, "voice": voice, "model": "fish"}).encode()
    with urlopen(Request(FISH_URL, body, {"Content-Type": "application/json"}), timeout=300) as r:
        wav = r.read()
    out = book / "out" / "auditions"
    out.mkdir(parents=True, exist_ok=True)
    mp3 = out / f"{slugify(key)}.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "-", "-b:a", "128k", str(mp3)],
                   input=wav, check=True)
    print(f"{key} ({voice}): \"{text}\"")
    return mp3


# --- your own voices -------------------------------------------------------------

TEST_LINE = ("It was late in the evening when the letter came. I read it twice, "
             "and then I laughed out loud! Who on earth, I wondered, would send such a thing?")


def say(text: str, voice: str, mp3: Path) -> Path:
    body = json.dumps({"input": text, "voice": voice, "model": "fish"}).encode()
    with urlopen(Request(FISH_URL, body, {"Content-Type": "application/json"}), timeout=300) as r:
        wav = r.read()
    mp3.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "-", "-b:a", "128k", str(mp3)],
                   input=wav, check=True)
    return mp3


def voice_add(recording: Path, name: str, gender: str, description: str,
              accent: str, replace: bool) -> int:
    if not recording.exists():
        sys.exit(f"no such file: {recording}")
    r = subprocess.run([str(WHISPER_PY), "-I", str(STACK.parent / "add_voice.py"), str(recording),
                        "--name", name, "--gender", gender, "--description", description,
                        "--accent", accent] + (["--replace"] if replace else []),
                       capture_output=True, text=True, env={**os.environ, "HIP_VISIBLE_DEVICES": ""})
    if r.returncode:
        sys.exit((r.stderr.strip().splitlines() or ["adding the voice failed"])[-1])
    info = json.loads(r.stdout.strip().splitlines()[-1])
    print(f"added voice '{info['name']}': {info['clip_seconds']} s taken from "
          f"{info['from'][0]}-{info['from'][1]} s of your {info['recording_seconds']} s recording")
    print(f"  it says: \"{info['text']}\"")
    if http_ok(FISH_URL.rsplit("/v1/", 1)[0] + "/health"):
        print(f"  test: {say(TEST_LINE, info['name'], HOME / 'voices' / (info['name'] + '_test.mp3'))}")
    print(f"  cast it with: bookcaster cast <book> --do \"<Character> = {info['name']}\"")
    return 0


def voice_meta() -> dict:
    p = VOICES_DIR / "voices.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def voice_remove(name: str) -> None:
    meta = voice_meta()
    if not str(meta.get(name, {}).get("source", "")).startswith(USER_SOURCE):
        sys.exit(f"'{name}' isn't one of your recorded voices (only those can be removed here)")
    for f in [VOICES_DIR / f"{name}.wav", VOICES_DIR / f"{name}.txt", HOME / "voices" / f"{name}_test.mp3"]:
        f.unlink(missing_ok=True)
    del meta[name]
    (VOICES_DIR / "voices.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    print(f"removed voice '{name}'")


# --- pace -------------------------------------------------------------------------
# The Fish server can't speak faster ("speed" is accepted but not applied), so
# a book's pace is a pitch-preserving time-stretch of each chapter's voice
# track right after recording, with the timeline scaled to match: music,
# effects, captions, pictures and animation all follow it. ffmpeg's atempo:
# the user's pick by ear (10-16) over Sonic, Rubber Band R2/R3, SoundTouch
# and PSOLA on the same passage at 1.25x (R2 "sounded awful").

# the user's standing choice (10-17): every book at 1.25x unless its pace.txt says otherwise. pace.txt is the one owner
# (10-27: pace had three - pace.txt, DEFAULT_PACE/BOOKCASTER_PACE and <stem>.pace - so a changed env re-paced old
# books): written at fetch, and the first time an older book's pace is read; <stem>.pace only says what a track is at.
DEFAULT_PACE = float(os.environ.get("BOOKCASTER_PACE", "1.25"))


def book_pace(book: Path) -> float:
    return pace_spec(book)[0]


def pace_spec(book: Path) -> tuple:
    """(the book's pace, {cast name: its own pace}). 10-29 user: "I think Helen just talks too fast, can you keep her
    at 1x and everyone else at 1.25x?" - pace.txt's first line is the book's pace, each later "Name = pace" line one
    voice's own (its quoted lines; the narration keeps the book's)."""
    f = book / "pace.txt"
    if not f.exists():
        set_pace(book, DEFAULT_PACE)
    lines = [x.strip() for x in f.read_text().splitlines() if x.strip()]
    own = {}
    for x in lines[1:]:
        k, _, v = x.partition("=")
        if k.strip() and v.strip():
            own[k.strip()] = float(v)
    return float(lines[0]), own


def _check_pace(pace: float) -> None:
    if not 0.7 <= pace <= 1.6:
        sys.exit("pace must be between 0.7 and 1.6 (1.25 = a quarter faster)")


def set_pace(book: Path, pace: float, own: dict | None = None) -> None:
    _check_pace(pace)
    own = {k: v for k, v in (own if own is not None else (pace_spec(book)[1] if (book / "pace.txt").exists()
                                                           else {})).items() if abs(v - pace) > 1e-6}
    for v in own.values():
        _check_pace(v)
    (book / "pace.txt").write_text(f"{pace:g}\n" + "".join(f"{k} = {v:g}\n" for k, v in sorted(own.items())))


def pace_voice(book: Path, who: str) -> str:
    """The cast name (the timeline's speaker) a "--who" means: "Helen Stoner", "Helen" or "Stoner" -> "Stoner"."""
    cf = book / "book.cast.json"
    keys = list((json.loads(cf.read_text()).get("characters") or {}) if cf.exists() else {})
    w = who.casefold().split()
    hit = [k for k in keys if k.casefold() == who.casefold() or k.casefold() in w]
    if not hit:                         # a first name: through the looks' full names ("Helen" -> "Helen Stoner")
        lf = book / "work" / "video" / "look.json"
        full = list((json.loads(lf.read_text()).get("characters") or {}) if lf.exists() else {})
        names = [n for n in full if set(w) <= set(n.casefold().split())]
        hit = [k for k in keys for n in names if k.casefold() in n.casefold().split()]
    hit = list(dict.fromkeys(hit))
    if len(hit) != 1:
        sys.exit(f"--who {who!r}: " + (f"which one of {', '.join(hit)}?" if hit else
                                       f"no such voice (the cast: {', '.join(keys)})"))
    return hit[0]


def _pace_mark(spec: tuple) -> str:
    return f"{spec[0]:g}" + "".join(f";{k}={v:g}" for k, v in sorted(spec[1].items()))


def _pace_map(mark: Path, raw_len: float) -> list:
    """[[raw second, track second], ...] for the track as it is now (its .pace mark): a plain number is one stretch
    (older marks); a per-voice one carries its own map."""
    if not mark.exists():
        return [[0.0, 0.0], [raw_len, raw_len]]
    t = mark.read_text().strip()
    if t.startswith("{"):
        return json.loads(t)["map"]
    return [[0.0, 0.0], [raw_len, raw_len / float(t)]]


def _remap(x: float, src: list, dst: list) -> float:
    """Piecewise-linear from one track's seconds to another's, through their raw-second maps."""
    import numpy as np
    s_raw, s_t = np.array([a for a, _ in src]), np.array([b for _, b in src])
    d_raw, d_t = np.array([a for a, _ in dst]), np.array([b for _, b in dst])
    return float(np.interp(np.interp(x, s_t, s_raw), d_raw, d_t))


def _line_map(work: Path, stem: str) -> list | None:
    """[[line number, its start in the track's seconds], ..., [the line count, the track's length]] of a chapter's
    recording as it is now; None without one. Two recordings of a chapter are mapped through it (_line_maps)."""
    r, tl = work / f"{stem}.mp3", work / f"{stem}.timeline.json"
    if not r.exists() or not tl.exists():
        return None
    ts = [float(x["t"]) for x in json.loads(tl.read_text())]
    try:
        end = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(r)], capture_output=True, text=True).stdout.strip())
    except ValueError:
        end = 0.0
    return [[i, t] for i, t in enumerate(ts)] + [[len(ts), max([end] + ts)]]


def _line_maps(was: list, now: list) -> tuple:
    """(old map, new map) for _remap, from a chapter's recording before to the one it has now: line to line when both
    have the same lines (a moment keeps its place among them), else end to end."""
    if len(was) != len(now):
        return [[0, 0.0], [1, was[-1][1]]], [[0, 0.0], [1, now[-1][1]]]
    old, new = [was[0]], [now[0]]
    for a, b in zip(was[1:], now[1:]):      # (two lines at one instant: one point)
        if a[1] > old[-1][1] and b[1] > new[-1][1]:
            old.append(a)
            new.append(b)
    return old, new


def _stretch_by_voice(raw: Path, timeline: list, spec: tuple, out: Path) -> list:
    """The voice track with each run of lines at its own pace (ffmpeg atempo per run, the PCM pieces joined
    sample-exact); returns the [raw second, new second] map at the runs' edges."""
    import tempfile, wave
    pace, own = spec
    with tempfile.TemporaryDirectory(prefix="pace_") as td:
        td = Path(td)
        wav = td / "raw.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-ac", "2", "-ar", "44100", str(wav)], check=True)
        with wave.open(str(wav)) as w:
            sr, n = w.getframerate(), w.getnframes()
        end = n / sr
        ps = [own.get(str(x.get("speaker") or ""), pace) if x.get("kind") == "quote" else pace for x in timeline]
        runs = []                       # (raw start, raw end, pace): consecutive lines at one pace are one run
        for i, x in enumerate(timeline):
            a = 0.0 if i == 0 else float(x["t"])
            if runs and abs(runs[-1][2] - ps[i]) < 1e-6:
                continue
            if runs:
                runs[-1][1] = a
            runs.append([a, end, ps[i]])
        pieces, mp, at = [], [[0.0, 0.0]], 0.0
        for j, (a, b, pc) in enumerate(runs):
            if b - a < 1e-3:
                continue
            pz = td / f"p{j:05d}.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af",
                            f"atrim=start_sample={round(a * sr)}:end_sample={round(b * sr)},asetpts=N/SR/TB,atempo={pc:g}",
                            str(pz)], check=True)
            with wave.open(str(pz)) as w:
                at += w.getnframes() / sr
            pieces.append(pz)
            mp.append([round(b, 4), round(at, 4)])
        lst = td / "list.txt"
        lst.write_text("".join(f"file '{x}'\n" for x in pieces))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-b:a", "192k",
                        "-f", "mp3", str(out)], check=True)
    return mp


def _unit_active(unit: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "-q", unit]).returncode == 0


def box_state() -> list[str]:
    """Which of the box's servers are up now: "fish" (voices), "ace" (music), "strata" (the language model)."""
    from . import animate
    units = {"fish": "tts-fish", "ace": "tts-ace", "strata": animate.STRATA_UNIT}
    return [k for k, u in units.items() if _unit_active(u)]


def job_pids(unit: str) -> list[int]:
    """The processes of one job: every process carrying its BOOKCASTER_JOB tag (start_job sets it), including the
    video renderers in scopes of their own outside the job's unit. 10-27: stop ended renderers by name, box-wide,
    killing another book's render."""
    tag, out = f"BOOKCASTER_JOB={unit}".encode(), []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            env = (d / "environ").read_bytes()
        except OSError:
            continue
        if tag in env.split(b"\0"):
            out.append(int(d.name))
    return out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def end_pids(pids: list[int], log=print) -> None:
    import signal
    left = [p for p in pids if _alive(p)]
    for p in left:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    for _ in range(10):
        if not any(_alive(p) for p in left):
            break
        time.sleep(1)
    for p in left:
        if _alive(p):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
    if left:
        log(f"  ended {len(left)} process(es) of the job outside its unit (video renderers)")


def restore_idle(book: Path, st: dict, log=print) -> None:
    """After a stopped job, give the box back exactly what the job took from it: the servers that were up when it took
    the box lease (job.json "box_before") and are down now. 10-18: a stop mid-render left the voice and music servers
    down. 10-27: it restored a fixed set instead - starting the 90 GB language model after a shots job that never had
    it (the memory floor) and the music server always - so now only what this job paused, and only while nobody else
    holds the box."""
    from . import animate, boxlease
    if "box_before" not in st:
        log("  the job hadn't taken the box yet (it was waiting): nothing to give back")
        return
    before = set(st["box_before"])
    try:
        with boxlease.lease(book.name, "stop", wait=False):
            for _ in range(30):                  # a renderer's card lock goes with its process
                if not boxlease.busy_cards():
                    break
                time.sleep(1)
            # the picture checker holds the voice server's card: left running by a stop, the voice server
            # couldn't start and the next make refused to run (10-18)
            subprocess.run(["systemctl", "--user", "stop", "bookcaster-checker"], capture_output=True)
            now = set(box_state())
            back = [k for k in ("fish", "ace") if k in before and k not in now]
            llm = "strata" in before and "strata" not in now
            # 10-31: the job started the language model itself (the director, on the iGPU) and a stop left it up -
            # 90 GB held, another session's LTX bench aborted on its RAM guard. What the job started goes down too
            started = "strata" in now and "strata" not in before
            if back and animate._servers("up", log, back):
                log("  " + " and ".join({"fish": "voice", "ace": "music"}[k] for k in back) + " server back up")
            if started:
                subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)
                log("  the language model stopped (the job had started it)")
            if llm:
                try:
                    animate.igpu("strata", log)  # the VAE server off, the language model back (its own memory check)
                except RuntimeError as exc:
                    log(f"  {exc}")
            elif _unit_active(animate.VAE_UNIT):
                animate._vae_server("down", log)
            if not back and not llm and not started:
                log("  the servers are as the job found them: nothing to restart")
    except BlockingIOError as exc:
        log(f"  left the servers as they are: {exc} has the box now")


def voices_key(f: Path, args) -> str:
    """What a chapter's voice track was recorded from: its text and the recording options (cast)."""
    import hashlib
    h = hashlib.sha256(f.read_bytes())
    h.update("\0".join(map(str, args)).encode())
    return h.hexdigest()


def apply_pace(book: Path, f: Path, log, fresh: bool = False, was: list | None = None) -> bool:
    """Bring a chapter's voice track and timeline to the book's pace, from the
    unstretched copies (kept as .raw.*). *fresh*: the voices were just
    recorded (at 1.0); *was*: the recording they replace (_line_map, taken
    before it was overwritten), None for a first one. True if anything changed."""
    work = book / "work"
    r, tl = work / f"{f.stem}.mp3", work / f"{f.stem}.timeline.json"
    raw, raw_tl, mark = work / f"{f.stem}.raw.mp3", work / f"{f.stem}.raw.timeline.json", work / f"{f.stem}.pace"
    if fresh:
        for x in (raw, raw_tl, mark):
            x.unlink(missing_ok=True)
    if not r.exists() or not tl.exists():
        return False
    spec = pace_spec(book)
    now = mark.read_text().strip() if mark.exists() else "1"
    now = json.loads(now)["spec"] if now.startswith("{") else f"{float(now):g}"
    paced = now != _pace_mark(spec)
    if not paced and not (fresh and was):
        return False
    if paced:
        old_map, new_map = _stretch(r, tl, raw, raw_tl, mark, spec)
    if fresh:
        # 11-09: a new recording is not the old one at another pace. Its lines fall where the new voices put them,
        # so what was planned against the old one moves line to line, old start to new start. (The moments went
        # through the pace maps instead, as if the old track were unstretched: a book at 1.25x had its moment list
        # shrunk by 1.25 a second time, every moment 20% early and the list - so the film - 88 s short of a 411 s
        # chapter.) Without an old recording nothing was timed against one.
        old_map, new_map = _line_maps(was, _line_map(work, f.stem)) if was else (None, None)
    return _retime(book, f, log, fresh, old_map, new_map, spec if paced else None)


def _stretch(r: Path, tl: Path, raw: Path, raw_tl: Path, mark: Path, spec: tuple) -> tuple:
    """apply_pace's track and timeline at the pace -> (old map, new map) of [raw second, track second]."""
    target = spec[0]
    if not raw.exists():
        shutil.copyfile(r, raw)
        shutil.copyfile(tl, raw_tl)
    timeline = json.loads(raw_tl.read_text())
    try:                                # (a uniform stretch's map doesn't need the length: 1e6 when unknown)
        raw_len = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                        "csv=p=0", str(raw)], capture_output=True, text=True).stdout.strip()) or 1e6
    except ValueError:
        raw_len = 1e6
    old_map = _pace_map(mark, raw_len)
    voices = {str(x.get("speaker") or "") for x in timeline if x.get("kind") == "quote"}
    if any(k in voices and abs(v - target) > 1e-6 for k, v in spec[1].items()):
        tmp = r.with_name("." + r.name)
        new_map = _stretch_by_voice(raw, timeline, spec, tmp)
        tmp.replace(r)
        for seg in timeline:
            seg["t"] = round(_remap(float(seg["t"]), [[a, a] for a, _ in new_map], new_map), 3)
        mark.write_text(json.dumps({"spec": _pace_mark(spec), "map": new_map}))
    elif abs(target - 1.0) < 1e-6:
        shutil.copyfile(raw, r)
        mark.unlink(missing_ok=True)
        new_map = [[0.0, 0.0], [raw_len, raw_len]]
    else:
        tmp = r.with_name("." + r.name)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af",
                        f"atempo={target:g}",
                        "-b:a", "192k", "-f", "mp3", str(tmp)], check=True)
        tmp.replace(r)
        for seg in timeline:
            seg["t"] = round(float(seg["t"]) / target, 3)
        mark.write_text(f"{target:g}")
        new_map = [[0.0, 0.0], [raw_len, raw_len / target]]
    tl.write_text(json.dumps(timeline, ensure_ascii=False))
    return old_map, new_map


def _retime(book: Path, f: Path, log, fresh: bool, old_map: list | None, new_map: list | None,
            spec: tuple | None) -> bool:
    """apply_pace's other half: what was timed against the track as it was, moved (the moment lists, through the
    maps) or dropped (the rest). spec: the pace just applied, None when the track kept its pace."""
    work = book / "work"
    # Everything timed in seconds against the old track is stale now - except, for a fresh recording,
    # the music composed ahead from estimated lengths: the score run re-times those cues to the real
    # voices. Deleting them raced the composer still writing into the folder ("composing ahead failed:
    # no such file cue08.wav") and threw the composed-ahead music away on every recording (10-18).
    if not fresh:
        shutil.rmtree(work / "score" / f.stem, ignore_errors=True)
    shutil.rmtree(work / "sfx" / f.stem, ignore_errors=True)
    vw = _video_work(book, f)
    # the moment list (anim/manifest.json) is kept, re-timed: deleting it forced a full replan (10-27); the clips and
    # the CPU moment routing (flow3d/plan.json: frame counts and speech lengths in seconds) are redone
    # 11-09: the moments added since (stage/extra_moments.json: the stretches the planner left without one) move
    # with them - they were left at their old times, and the moment list was built from both
    lists = {p: json.loads(p.read_text()) for p in (vw / "anim" / "manifest.json", vw / "stage" / "extra_moments.json")
             if p.exists()}
    shutil.rmtree(vw / "anim", ignore_errors=True)
    for p, moments in lists.items():
        for m in moments if old_map else []:    # through the old and new maps (a per-voice pace stretches unevenly)
            if isinstance(m.get("t"), (int, float)):
                t0 = float(m["t"])
                m["t"] = round(_remap(t0, old_map, new_map), 3)
                if isinstance(m.get("dur"), (int, float)):
                    m["dur"] = round(_remap(t0 + float(m["dur"]), old_map, new_map) - m["t"], 3)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(moments, indent=1))
    (vw / "flow3d" / "plan.json").unlink(missing_ok=True)
    # a saved shots plan is timed to the old track: a resume after a pace change rendered its shots on the old
    # timings (10-27; tools/shot_flow.py's _plan_sig doesn't see the pace)
    for fz in (vw / "shots").glob("plan_*.json"):
        fz.unlink()
    if spec:
        log(f"  {f.stem}: voices at {_pace_mark(spec).replace(';', ', ')}x (music, effects and animated shots will be redone)")
    if fresh and old_map and lists:
        log(f"  {f.stem}: the planned moments moved to the new recording's lines"
            + ("" if len(old_map) > 2 else " (end to end: its lines are not the old one's)"))
    return True


# --- music style ------------------------------------------------------------------

def music_style(book: Path) -> str:
    f = book / "music_style.txt"
    return f.read_text(encoding="utf-8").strip() if f.exists() else ""


def set_music_style(book: Path, style: str) -> None:
    f = book / "music_style.txt"
    if style.strip():
        f.write_text(style.strip() + "\n", encoding="utf-8")
    elif f.exists():
        f.unlink()


def music_sample(book: Path, seconds: float = 30.0) -> Path:
    """A short cue in the book's music style, to hear before recording."""
    from .score import compose
    style = music_style(book) or "sparse cinematic underscore, strings and piano"
    out = book / "out" / "auditions"
    out.mkdir(parents=True, exist_ok=True)
    wav, mp3 = out / "music_sample.wav", out / "music_sample.mp3"
    compose(ACE_URL, {"music": f"{style}, instrumental underscore, no vocals",
                      "t0": 0.0, "t1": seconds}, wav)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-t", str(seconds),
                    "-af", f"afade=t=out:st={seconds - 3}:d=3", "-b:a", "160k", str(mp3)],
                   check=True)
    wav.unlink()
    return mp3


# --- storyboard and looks -----------------------------------------------------------

STORYBOARD_SCENES = 12
STORYBOARD_VOICES = 6

_SHEET = """
import sys, json
from PIL import Image, ImageDraw, ImageFont
items, out, cols, w = json.loads(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
font = None
for f in ("/usr/share/fonts/google-noto/NotoSans-Regular.ttf", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"):
    try:
        font = ImageFont.truetype(f, 22); break
    except OSError:
        pass
font = font or ImageFont.load_default()
ims = [Image.open(p).convert("RGB") for p, _ in items]
h = max(int(w * im.height / im.width) for im in ims)
rows = (len(ims) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * (h + 34)), "white")
d = ImageDraw.Draw(sheet)
for n, (im, (_, label)) in enumerate(zip(ims, items)):
    x, y = (n % cols) * w, (n // cols) * (h + 34)
    sheet.paste(im.resize((w, int(w * im.height / im.width))), (x, y))
    d.text((x + 6, y + h + 4), label, fill="black", font=font)
sheet.save(out, quality=88)
"""


def _contact_sheet(items: list[tuple[str, str]], out: Path, cols: int, width: int) -> Path:
    """A grid of pictures with a caption under each (PIL lives in the drawing venv)."""
    from . import video
    subprocess.run([str(video.ART_PYTHON), "-I", "-c", _SHEET, json.dumps(items), str(out),
                    str(cols), str(width)], check=True)
    return out


@_runner
def run_storyboard_job(book: Path) -> int:
    """A cheap review pack before the expensive recording: the main voices,
    every character's look, a music sample and the first scenes in the art
    style, in out/storyboard/ with a summary of what to change and how."""
    from . import video
    files = chapter_files(book)
    log = _logger(book)
    if not files:
        _set_status(book, state="failed", step="nothing picked (bookcaster pick)")
        return 1
    _set_status(book, state="running", step="storyboard", chapters=len(files), done=0, outputs=[],
                started=time.strftime("%Y-%m-%d %H:%M"))
    stamp = time.strftime("%m%d-%H%M")
    sb = book / "out" / "storyboard"
    sb.mkdir(parents=True, exist_ok=True)
    made, notes = [], []
    style = book_style(book)
    try:
        _set_status(book, step="storyboard: planning the pictures (characters, places, scenes)")
        plan = plan_pictures_for(book, files[0], log)
        work = _video_work(book, files[0])
        first = plan["pictures"][:STORYBOARD_SCENES]
        _set_status(book, step=f"storyboard: drawing the character sheets and {len(first)} scenes")
        video.draw(first, work / "img", log=log, plan=plan, style=style)
        chars, places = video.looks(plan)
        prompts = video.ref_prompts(plan, style)
        refs = work.parent / "refs"
        seen, sheets = set(), []
        for name in chars:
            if name in prompts and video.canon(name) not in seen:
                seen.add(video.canon(name))
                sheets.append((str(video.ref_path(refs, name, prompts[name][0])), name))
        for name, rows in (plan.get("wardrobe") or {}).items():     # each outfit change, after the base
            for r in rows:
                sheets.append((str(video.outfit_ref(refs, plan, style, name, r)), f"{name} ({r['id']})"))
        sheets = [x for x in sheets if Path(x[0]).exists()]
        if sheets:
            made.append(_contact_sheet(sheets, sb / f"characters-{stamp}.jpg", 3, 640))
            notes.append(f"characters-{stamp}.jpg: how each character looks, and each outfit change the "
                         f"story makes (Name (outfit)). Change one with "
                         f"`bookcaster look {book.name} --do \"Name = new description\"` or "
                         f"`--do \"Name (outfit) = what they wear\"` "
                         f"(see `bookcaster look {book.name}` for the current ones).")
        scenes = [(str(work / "img" / f"{p['id']}.png"), f"{p['id']}: {p['prompt'][:46]}") for p in first
                  if (work / "img" / f"{p['id']}.png").exists()]
        if scenes:
            made.append(_contact_sheet(scenes, sb / f"scenes-{stamp}.jpg", 4, 480))
            notes.append(f"scenes-{stamp}.jpg: the first {len(scenes)} scenes of {files[0].stem} in the art "
                         f"style ({style[:60]}...). Change the style with `bookcaster art {book.name} "
                         f"\"...\"`, one picture with `bookcaster redraw`.")
    except Exception as exc:
        log(f"storyboard pictures failed: {exc}")
        notes.append(f"(pictures failed: {exc})")
    try:
        _set_status(book, step="storyboard: voices")
        lines = speaker_lines(book)
        cast = sorted(lines, key=lambda k: -len(lines[k]))[:STORYBOARD_VOICES]
        clips, order = [], []
        for who in cast:
            try:
                clips.append(audition(book, who))
                order.append(who)
            except (SystemExit, Exception) as exc:
                log(f"audition {who} failed: {exc}")
        if clips:
            gap = sb / ".gap.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                            "anullsrc=r=44100:cl=mono", "-t", "0.9", str(gap)], check=True)
            lst = sb / ".voices.txt"
            lst.write_text("".join(f"file '{c}'\nfile '{gap}'\n" for c in clips))
            out = sb / f"voices-{stamp}.mp3"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-ar", "44100", "-ac", "1", "-b:a", "128k", str(out)], check=True)
            lst.unlink(); gap.unlink()
            made.append(out)
            vm = dict(kv.split("=", 1) for kv in voice_map(book).split(","))
            notes.append(f"voices-{stamp}.mp3: in order " + ", ".join(f"{w} ({vm.get(w, '?')})" for w in order)
                         + f". Change one with `bookcaster cast {book.name} --do \"...\"`.")
    except Exception as exc:
        log(f"storyboard voices failed: {exc}")
        notes.append(f"(voices failed: {exc})")
    try:
        _set_status(book, step="storyboard: music sample")
        if http_ok(f"{ACE_URL}/health"):
            m = music_sample(book)
            out = sb / f"music-{stamp}.mp3"
            shutil.copyfile(m, out)
            made.append(out)
            notes.append(f"music-{stamp}.mp3: 30 s in the music style "
                         f"({music_style(book) or 'default: the planner picks per scene'}). "
                         f"Change it with `bookcaster music {book.name} \"...\"`.")
        else:
            notes.append("(no music sample: the music server is down)")
    except Exception as exc:
        log(f"storyboard music failed: {exc}")
        notes.append(f"(music failed: {exc})")
    summary = sb / f"storyboard-{stamp}.txt"
    summary.write_text(f"Storyboard for {book.name}\n\n" + "\n\n".join(notes)
                       + f"\n\nWhen it's right: bookcaster make {book.name} --level <audio|music|pictures|"
                         f"moments|animated> (see bookcaster estimate {book.name}).\n")
    made.append(summary)
    _set_status(book, state="done", step="storyboard ready", outputs=[str(m) for m in made],
                finished=time.strftime("%Y-%m-%d %H:%M"))
    return 0


def keyframes_sample(book: Path, n: int = 8, chapter: int = 1, replan: bool = False, clips: bool = False) -> str:
    """The keyframe stage on n key frames spread through a recorded chapter, in a separate folder
    (<chapter>-sample), with a contact sheet: test a change here before a real run (user 10-18: hours went
    to fixing things live on the real run). Plans the keyframes first if the chapter has none."""
    from . import animate, video
    files = chapter_files(book)
    f = files[min(max(chapter, 1), len(files)) - 1]
    work = _video_work(book, f)
    log = print
    timeline = book / "work" / f"{f.stem}.timeline.json"
    if not timeline.exists():
        sys.exit("record the chapter first (bookcaster make)")
    animate.igpu("strata", log)
    draw_pictures_for(book, f, log)
    prep = animate_for(book, f, "animated", log, phase="plan-only")
    kf, plan = prep["kf"], prep["plan"]
    keys = [x for x in kf["frames"] if x.get("mode") == "key"]
    pick = [keys[round(i * (len(keys) - 1) / max(1, n - 1))] for i in range(min(n, len(keys)))]
    style = book_style(book)
    if replan:
        # the sampled scenes planned afresh under the current rules (poses, end frames, ...): the chapter's
        # keyframes.json stays as it is
        want = {x["pic"] for x in pick}
        shots = [s for s in prep["shots"] if s["pic"] in want]
        fresh = animate.plan_keyframes(shots, prep["pics"], prep["timeline"], prep["total"], plan, style,
                                       LLM_URL, LLM_MODEL, log, prep["starts"])
        animate._drop_people_props(fresh, plan)
        animate._add_creatures(fresh["frames"], video.looks(plan)[0])
        animate.apply_wardrobe(fresh, plan, prep["starts"])
        plan["look"]["props"] = {**fresh.get("props", {}), **plan["look"].get("props", {})}
        keys = [x for x in fresh["frames"] if x.get("mode") == "key"]
        pick = [keys[round(i * (len(keys) - 1) / max(1, n - 1))] for i in range(min(n, len(keys)))]
        kf = fresh
    sample = dict(kf, frames=[dict(x, carry=False) for x in pick])
    sw = work.with_name(work.name + "-sample")
    shutil.rmtree(sw, ignore_errors=True)
    (sw / "anim").mkdir(parents=True)
    (sw / "anim" / "keyframes.json").write_text(json.dumps(sample, indent=1, ensure_ascii=False))
    t = time.time()
    with video.drawing_session(sw / "anim" / "draw.log", log):
        animate.draw_keyframes(sample, plan, style, sw, log, llm_url=LLM_URL, model=LLM_MODEL)
    st = json.loads((sw / "anim" / "keyframe_checks.json").read_text())
    items = []
    for x in pick:
        png = sw / "anim" / "keyframes" / f"{x['shot']}.png"
        c = st.get("chosen", {}).get(x["shot"], {})
        kept = [e for e in st.get("log", []) if e.get("id") == x["shot"] and e.get("kept")]
        cap = f"{x['shot']}: {c.get('cand', '?')} of {c.get('of', '?')}" + (" KEPT WITH FAULTS" if kept else "")
        if png.exists():
            items.append((str(png), cap))
            end = animate.end_path(png)
            if end.exists():
                items.append((str(end), f"{x['shot']}: END"))
    t_draw = time.time() - t
    out = book / "out" / "storyboard" / f"keyframes-sample-{time.strftime('%m%d-%H%M')}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    _contact_sheet(items, out, 4, 480)
    msg = (f"{len(pick)} key frame(s) in {t_draw / 60:.1f} min -> {out}\n"
           f"(folder {sw}; the chapter's own keyframes are untouched)")
    if clips:
        msg += "\n" + _sample_clips(sw, pick, kf, plan, style, log)
    return msg


def _sample_clips(sw: Path, pick: list[dict], kf: dict, plan: dict, style: str, log) -> str:
    """The sample's key frames animated with the action engine (Wan2.2 pipelined: start -> end frame)."""
    from . import animate
    kdir = sw / "anim" / "keyframes"
    shots = [{"id": x["shot"], "kind": "action", "t": animate._shot_t(x["shot"]), "dur": animate.ACTION_S,
              "pic": x.get("pic"), "seed": 9665, "out": str(sw / "anim" / f"{x['shot']}.mp4"),
              "prompt": f"{str(x.get('motion', '')).rstrip('. ')}. {animate.MOTION} {style}.",
              "refs": [str(kdir / f"{x['shot']}.png")], "mode": "key"}
             for x in pick if (kdir / f"{x['shot']}.png").exists()]
    resume = animate._servers("down", log)
    animate.igpu("vae", log)
    t = time.time()
    try:
        if animate.ACTION_ENGINE == "ltx":
            import sys as _sys
            _sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
            import ltx_flow
            ltx_flow.render_ltx(shots, [], plan, style, sw, sw / "none.wav", log)
        elif animate.ACTION_ENGINE == "i2v22":
            for p in animate._action_pipeline(shots, {}, plan, style, sw):
                p.wait()
        else:
            p = animate._action_batch("05", shots, {}, plan, style, sw)
            if p:
                p.wait()
    finally:
        animate._vae_server("down", log)
        animate._servers("up", log, resume)
        animate.igpu("strata", log)
    ok = [s for s in shots if Path(s["out"]).exists()]
    return f"{len(ok)}/{len(shots)} clip(s) in {(time.time() - t) / 60:.1f} min, in {sw / 'anim'}"


def _registry(book: Path):
    """The book's registry (tools/registry.py): the one owner of who and where (10-27)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import registry
    return registry.Book(book)


def show_looks(book: Path) -> str:
    reg = book / "work" / "video" / "look.json"
    if not reg.exists():
        return "no looks yet: they're written with the first picture plan (bookcaster storyboard)"
    R = _registry(book)
    out = [f"{n}: {R.look(n)}" for n in R.people()]          # one line per person, the registry's look
    for plan_f in sorted((book / "work" / "video").glob("[0-9][0-9]_*/plan.json")):
        plan = json.loads(plan_f.read_text())
        pins = {(R.person(n) or n, i.lower()) for n, i in plan.get("_pinned_outfits") or []}
        for name, rows in (plan.get("wardrobe") or {}).items():
            for r in rows:
                pin = " (set by hand)" if (R.person(name) or name, r["id"].lower()) in pins else ""
                out.append(f"{name} ({r['id']}), {plan_f.parent.name} from paragraph {r['from']}: {r['dress']}{pin}")
    return "\n".join(out)


def set_outfit(book: Path, name: str, oid: str, dress: str) -> str | None:
    """Change one wardrobe outfit ("Edric (star-iron armor) = ...") in every chapter that has it: its
    sheet and the pictures and keyframes with it are redrawn at the next job. None if there's none.
    The outfit is PINNED (plan "_pinned_outfits": [[wardrobe name, id], ...]): a look change or a wardrobe re-plan
    keeps it (10-27: set_look dropped every outfit, hand-set ones too)."""
    from . import video
    R = _registry(book)
    hit = None
    for plan_f in sorted((book / "work" / "video").glob("[0-9][0-9]_*/plan.json")):
        plan = json.loads(plan_f.read_text())
        w = plan.get("wardrobe") or {}
        mine = video.wardrobe_key(plan, name, R)
        if mine is None:                         # (a part of the name: "Maren" for "Princess Maren")
            sub = [n for n in w if name.lower() in n.lower()]
            mine = sub[0] if len(sub) == 1 else None
        changed = False
        for r in w.get(mine, []) if mine else []:
            if r["id"].lower() == oid.lower() or oid.lower() in r["id"].lower():
                r["dress"] = video.literal_safe(dress).rstrip(".")
                hit, changed = f"{mine} ({r['id']})", True
                pins = plan.setdefault("_pinned_outfits", [])
                if [mine, r["id"]] not in pins:
                    pins.append([mine, r["id"]])
        if changed:
            plan_f.write_text(json.dumps(plan, indent=1, ensure_ascii=False))
    return hit


def _clothes(desc: str) -> str:
    """What a look says they wear (from "wearing" / "dressed" on), for telling a clothes change from a face one."""
    m = re.search(r"\b(?:wearing|dressed|clad)\b(.*)$", str(desc or ""), re.I | re.S)
    return re.sub(r"\W+", " ", m.group(1)).strip().lower() if m else ""


def set_look(book: Path, name: str, desc: str, pinned: bool = False) -> str:
    """Give a character a new look. It is written under the registry's one spelling of them and their other
    spellings are REMOVED from look.json (and from a chapter plan's looks where nothing in that plan uses them), so
    the data converges on one key per person (10-27: "Doctor Watson" and "Dr. Watson", two Roylotts with different
    looks). Their reference sheet is redrawn and scenes with them are redrawn at the next storyboard / video job (the
    scene prompts include the look). -> the name it is stored under."""
    from . import video
    reg_path = book / "work" / "video" / "look.json"
    if not reg_path.exists():
        sys.exit("no looks yet: run bookcaster storyboard first")
    reg = json.loads(reg_path.read_text())
    chars = reg.setdefault("characters", {})
    R = _registry(book)
    key = R.person(name, narrator=True)
    if key is None:
        sub = [k for k in R.people() if name.lower() in k.lower()]
        if len(sub) > 1:
            sys.exit(f"which character? " + ", ".join(sorted(sub)))
        # someone the storyboard's few pictures didn't need yet (John, a crowd, ...): the full picture
        # plan keeps looks already in the registry, so setting one now fixes how they'll be drawn
        key = sub[0] if sub else name.strip()
    alias = [k for k in R.aliases(key) if k != key]
    desc = video.literal_safe(desc)
    old = R.look(key) if R.person(key) else ""
    chars[key] = desc
    pins = reg.get("_pinned") or {}
    for k in alias:
        chars.pop(k, None)
        if k in pins:                            # a pin under another spelling moves to theirs (a new pin replaces it)
            v = pins.pop(k)
            if not pinned:
                pins.setdefault(key, v)
    if pinned:                                   # set by hand (`bookcaster look`): the plan's look audit never
        reg.setdefault("_pinned", {})[key] = desc   # overrides it (10-22: it took the Knight's armor off)
    reg_path.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
    same = {key, *alias}
    import registry as _RG
    is_them = lambda n: n in same or _RG.person_key(n) in {_RG.person_key(x) for x in same}
    # their outfits were written from the old look: planned again from the new one at the next video job (10-25:
    # the Disciple's new brown + ochre look kept the old white + blue in Acts 2's wardrobe, every key) - but only when
    # the CLOTHES changed (10-27: a face-only or no-op change dropped every outfit, even hand-set ones), and never an
    # outfit set by hand (set_outfit's "_pinned_outfits")
    redress = _clothes(old) != _clothes(desc)
    for pp in sorted(reg_path.parent.glob("[0-9][0-9]_*/plan.json")):
        plan = json.loads(pp.read_text())
        pc = (plan.get("look") or {}).get("characters") or {}
        mine = [n for n in pc if is_them(n)]
        w = plan.get("wardrobe") or {}
        worn = [n for n in w if is_them(n)]
        if not mine and not worn:
            continue
        before = json.dumps(plan, sort_keys=True)
        used = {x for pic in plan.get("pictures") or [] for x in pic.get("who") or []} | set(w) | \
            set(plan.get("sheet_cast") or []) | {x for sc in plan.get("scenes") or [] for x in sc.get("present") or []}
        keep = [n for n in mine if n in used] or mine[:1]
        for n in mine:                  # the chapter's own copy of the looks draws its keys (10-25: still white + blue)
            if n in keep:
                pc[n] = desc
            else:
                pc.pop(n)
        if worn and redress:
            pins_ = {(n, i.lower()) for n, i in plan.get("_pinned_outfits") or []}
            for n in worn:
                rows = [r for r in w[n] if (n, r["id"].lower()) in pins_]
                if rows:
                    w[n] = rows
                else:
                    w.pop(n)
            plan["wardrobe"] = w
            plan.pop("wardrobe_k", None)     # planned again (an EMPTY wardrobe with no key reads as current: "")
            if not w:
                plan["wardrobe_k"] = ""
        if json.dumps(plan, sort_keys=True) != before:
            pp.write_text(json.dumps(plan, indent=1, ensure_ascii=False))
    return key


PHOTO_ASK = ("Describe this person for an illustrator in one phrase of at most 30 words: sex, apparent age, hair "
             "(colour and length; if a hat hides it, leave hair out), beard or clean-shaven, eye colour, build. "
             "Nothing about their clothes, hat, glasses, expression or the background. Reply with ONLY the phrase.")
PHOTO_MERGE = ("A character in an illustrated story is described as:\n{look}\n\nThey are now to be drawn as this "
               "real person: {seen}\n\nRewrite the description in one sentence: the person's sex, age, hair, beard, "
               "eyes and build come from the real person; what they WEAR and carry stays exactly as in the "
               "description. Reply with ONLY the new description.")


def _photo_person(book: Path, name: str) -> tuple:
    """(registry, the name the person's look is stored under), any spelling or an unambiguous part of one."""
    if not (book / "work" / "video" / "look.json").exists():
        sys.exit("no looks yet: run bookcaster storyboard first")
    R = _registry(book)
    key = R.person(name)
    if key is None:
        sub = [k for k in R.people() if name.lower() in k.lower()]
        if len(sub) != 1:
            sys.exit(f"which character? " + ", ".join(sorted(sub or R.people())))
        key = sub[0]
    return R, key


class _llm_lent:
    """The language model for one command run outside a job: started if it is down, and stopped again at the end if
    this command started it (11-25: left up, it was still holding the iGPU when the next job loaded its own models)."""
    def __init__(self, log=print):
        self.log = log

    def __enter__(self):
        from . import animate
        self.was = animate.strata_up()
        animate.igpu("strata", self.log)
        return self

    def __exit__(self, *exc):
        from . import animate
        if not self.was:
            animate.strata_down(self.log, "this command started it")
        return False


def _store_photos(d: Path, files: list[str], first: int, log=print) -> None:
    """The photographs cut to the head as d/photo<first>.png ..., each one's view (front, three-quarter, profile,
    and the side) asked once and kept in d/views.json - for these and any stored before the views were asked."""
    from PIL import Image, ImageOps
    from . import video
    for i, f in enumerate(files, first):
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        im.thumbnail((1024, 1024))
        im.save(d / "_whole.png")                # cut to the head: clothes left in a photograph get drawn
        im = video.head_crop(im, video._look_at(LLM_URL, LLM_MODEL, d / "_whole.png", video.HEAD_ASK))
        (d / "_whole.png").unlink()
        im.save(d / f"photo{i}.png")
    views = video.photo_views(d)
    for f in sorted(d.glob("*.png")):
        if f.name not in views:
            views[f.name] = video.photo_view(video._look_at(LLM_URL, LLM_MODEL, f, video.VIEW_ASK))
            log(f"{f.name}: {views[f.name]}")
    (d / "views.json").write_text(json.dumps(views, indent=1))
    ages = video.photo_ages(d)                   # ... and the age each one reads (a look younger than the photographs
    for f in sorted(d.glob("*.png")):            # is drawn from them shown at the look's age: video.younger_dir)
        if f.name not in ages:
            m = re.search(r"\d+", video._look_at(LLM_URL, LLM_MODEL, f, video.PHOTO_AGE_ASK) or "")
            if m:
                ages[f.name] = int(m.group())
                log(f"{f.name}: reads {ages[f.name]}")
    (d / "ages.json").write_text(json.dumps(ages, indent=1))


def _drop_sheets(book: Path, key: str) -> list:
    """A person's own sheets are removed under every spelling of their name (11-25: the plan wrote the title as it
    is spoken, the cast list abbreviated it; the sheet under the plan's spelling stayed and was used as current).
    Their outfit sheets have other names and stay. -> the files removed"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import registry as RG
    gone = []
    for f in sorted((book / "work" / "video" / "refs").glob("*-????????.png")):
        if RG.person_key(f.stem[:-9]) == RG.person_key(key):
            f.unlink()
            gone.append(f)
    return gone


def set_photo(book: Path, name: str, files: list[str], log=print) -> tuple[str, str]:
    """Draw a character from photographs of a real person (`bookcaster look --photo NAME FILE...`): the pictures
    are kept in work/video/faces/<person>/, the look's face, hair, age and build are rewritten from the first one
    (their clothes stay) and pinned, and their sheet is drawn from the photographs at the next storyboard or video
    job; the LoRA and every key follow the sheet. -> the name the look is stored under."""
    from . import video
    from .speakers import NO_THINKING, post_chat
    R, key = _photo_person(book, name)
    d = book / "work" / "video" / "faces" / video.slug(key)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    _store_photos(d, files[:video.PHOTO_MAX], 1, log)
    # a sheet is named by its words alone: one drawn from the old photographs would be kept as current
    _drop_sheets(book, key)
    seen = video._look_at(LLM_URL, LLM_MODEL, d / "photo1.png", PHOTO_ASK).strip().strip('"')
    r = post_chat(LLM_URL, {"model": LLM_MODEL, "temperature": 0.2, "max_tokens": 300,
                            "messages": [{"role": "user", "content": PHOTO_MERGE.format(look=R.look(key), seen=seen)}],
                            "chat_template_kwargs": NO_THINKING}, timeout=300)
    desc = " ".join(r["choices"][0]["message"]["content"].split()).strip('"')
    log(f"seen in the photograph: {seen}")
    return set_look(book, key, desc, pinned=True), desc


def add_photos(book: Path, name: str, files: list[str], log=print) -> tuple[str, bool]:
    """More photographs of someone already drawn from photographs (`bookcaster look --photo-add NAME FILE...`),
    e.g. their face from each side. The look's words stay. Photographs in profile go to the LoRA's training
    pictures only: the sheet and the 3D model stay, the LoRA is trained again and the keys follow it. One that
    faces the camera while the sheet has room for it changes what the sheet is drawn from: then the sheet is drawn
    again too, as after --photo. -> (the name the look is stored under, whether the sheet is drawn again)."""
    from . import video
    R, key = _photo_person(book, name)
    d = book / "work" / "video" / "faces" / video.slug(key)
    have = sorted(d.glob("*.png")) if d.is_dir() else []
    if not have:
        sys.exit(f"{key} is not drawn from photographs yet: bookcaster look --photo first")
    room = video.PHOTO_MAX - len(have)
    if len(files) > room:
        sys.exit(f"{key} has {len(have)} photographs, at most {video.PHOTO_MAX}: {room} more fit")
    # the stored ones are classed before the new ones arrive: what the sheet was drawn from is compared like for like
    _store_photos(d, [], 0, log)
    before = video.face_photos(R, key)
    _store_photos(d, files, len(have) + 1, log)
    redraw = video.face_photos(R, key) != before
    yd = video.younger_dir(R, key)               # the look is younger than the photographs read, and they are not
    if yd is not None and not all((yd / f.name).exists() for f in sorted(d.glob("*.png"))):  # yet shown at its age
        redraw = True
    if redraw:
        _drop_sheets(book, key)
    return key, redraw


def swap_looks(book: Path, a: str, b: str, log=print) -> None:
    """Two characters trade appearances (10-25 user: "John looks like what most people have seen as Jesus and vice
    versa ... just swap, no need to redo the LoRA"): the looks (pinned), the trained LoRAs and their base sheets
    change owner, and each LoRA is stamped current for its new owner's inputs so nothing retrains. Outfits stay with
    the person (they come from the story); their sheets redraw from the new look. Keys + clips with them redraw at
    the next video job."""
    import shutil
    from . import video
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    vd = book / "work" / "video"
    R = _registry(book)
    ka, kb = R.person(a), R.person(b)
    if not ka or not kb or ka == kb:
        sys.exit(f"no look for {a if not ka else b} (bookcaster look shows them)")
    la, lb = R.look(ka), R.look(kb)
    names = {ka: R.aliases(ka), kb: R.aliases(kb)}         # every spelling of each (their sheets are named by them)
    set_look(book, ka, lb, pinned=True)          # (the chapter plans' copies too: 10-27, a second swap of the plan
    set_look(book, kb, la, pinned=True)          # copies here swapped them straight back)
    R = _registry(book)
    cl = vd / "charlora"
    da, db, tmp = cl / R.slug(ka), cl / R.slug(kb), cl / f".swap_{R.slug(ka)}"
    if da.exists() and db.exists():
        da.rename(tmp)
        db.rename(da)
        tmp.rename(db)
        for d, old in ((da, db), (db, da)):       # the LoRA's paths name its old folder
            bj = d / "build.json"
            if bj.exists():
                bj.write_text(bj.read_text().replace(f"/charlora/{old.name}/", f"/charlora/{d.name}/"))
    # the base reference sheets: each drawing goes to the name its look now belongs to (named by prompt hash)
    # (10-25: the first version read chapter 2's old plan, which lists neither, and deleted both sheets unrenamed)
    refs = vd / "refs"
    olds = {n: sorted(p_ for sp in names[n] for p_ in refs.glob(f"{video.slug(sp)}-*.png")) for n in (ka, kb)}
    want = {ka: set(), kb: set()}                      # each chapter plan names a sheet by its own prompt
    for pj in vd.glob("[0-9][0-9]_*/plan.json"):
        pr = video.ref_prompts(json.loads(pj.read_text()), R.ref_style(pj.parent.name), R)
        ks = {n: R.key_in(n, list(pr)) for n in (ka, kb)}
        if all(ks.values()):                           # (a plan naming one of them wasn't swapped)
            for n in (ka, kb):
                want[n].add(video.ref_path(refs, ks[n], pr[ks[n]][0]))
    keep = {ka: olds[kb][:1], kb: olds[ka][:1]}         # the drawing of the look each one now has
    for n in (ka, kb):
        for dst in want[n]:
            if keep[n] and dst not in olds[n] + olds[ka if n == kb else kb]:
                shutil.copy2(keep[n][0], dst)
    for n in (ka, kb):
        for f in olds[n]:
            if f not in want[ka] | want[kb]:
                f.unlink()                             # stale names (outfit sheets redraw from the new look)
        for dst in want[n]:
            if dst in olds[ka] + olds[kb] and keep[n]:
                shutil.copy2(keep[n][0], dst.with_suffix(".swap"))
    for n in (ka, kb):
        for dst in want[n]:
            if dst.with_suffix(".swap").exists():
                dst.with_suffix(".swap").rename(dst)
    log(f"sheets: {sorted(p_.name for p_ in want[ka] | want[kb] if p_.exists())}")
    import charlora as L
    for n in (ka, kb):
        bj = cl / R.slug(n) / "build.json"
        if bj.exists():
            d = json.loads(bj.read_text())
            c = L.Char(str(book), n)
            d.update(hash=L.input_hash(c, L.STEPS), shape_hash=L.shape_hash(c, L.STEPS), swapped_from=d.get("trigger"))
            bj.write_text(json.dumps(d, indent=1))
    log(f"{ka} now looks like {kb} did and {kb} like {ka} did (looks, LoRAs, sheets); keys and clips with them "
        f"redraw at the next video job")


# --- finished files ------------------------------------------------------------------
# The Happier phone app saves a download under the file's own name and fails
# ("FileSystemFile.create ... already exists") if it has saved that name
# before; every book had an 01_full_text.mp3. So the tool keeps each finished
# file in work/final/<stem>.<ext> and publishes it to out/ under a name used
# once: <book>_<stem>_<MMDD-HHMM>.<ext> (older copies of it are removed).

def final_path(book: Path, f: Path, ext: str = "mp3") -> Path:
    p = book / "work" / "final" / f"{f.stem}.{ext}"
    legacy = book / "out" / f"{f.stem}.{ext}"
    if not p.exists() and legacy.exists():          # made before this layout
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(legacy, p)
        publish(book, p)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def published(book: Path, stem: str, ext: str) -> list[Path]:
    pat = re.compile(rf"^{re.escape(book.name)}_{re.escape(stem)}_\d{{4}}-\d{{4}}\.{ext}$")
    out = book / "out"
    return sorted(p for p in out.glob(f"*.{ext}") if pat.match(p.name)) if out.exists() else []


def publish(book: Path, final: Path) -> Path:
    """Hard-link a finished file into out/ under a fresh name."""
    out = book / "out"
    out.mkdir(exist_ok=True)
    stem, ext = final.stem, final.suffix[1:]
    stamp = time.strftime("%m%d-%H%M", time.localtime(final.stat().st_mtime))
    dest = out / f"{book.name}_{stem}_{stamp}.{ext}"
    for old in published(book, stem, ext):
        if old != dest:
            old.unlink()
    if not dest.exists():
        os.link(final, dest)
    return dest


def migrate_outputs(book: Path) -> None:
    for f in chapter_files(book):
        for ext in ("mp3", "mp4"):
            if (book / "out" / f"{f.stem}.{ext}").exists():
                final_path(book, f, ext)


# --- pictures / video ----------------------------------------------------------------

def art_auto(book: Path, log=print) -> str:
    """`bookcaster art <book> --auto`: the picture style chosen again from the story by the planner's language model
    (flow3d.infer_art_style, forced), written to art_style.txt. The keys follow it at once; a chapter already planned
    keeps its sheets (and their LoRAs) in its own style.txt until it is planned again."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import flow3d
    from . import animate
    animate.igpu("strata", log)                          # the planner's language model (as the plan starts it)
    text = "\n\n".join(_chapter_text(f) for f in chapter_files(book))
    return flow3d.infer_art_style(book, text, log, force=True)


def art_style(book: Path) -> str:
    f = book / "art_style.txt"
    return f.read_text(encoding="utf-8").strip() if f.exists() else ""


def book_style(book: Path) -> str:
    """The style of the book's plan, stills and 2D keys: `bookcaster art`, else photographic - the registry's words
    for a book nobody chose a style for (11-24: it was the pen-and-ink default here and photographic at the keys)."""
    from . import video
    return art_style(book) or video._rg().PHOTO_STYLE


def set_art_style(book: Path, style: str) -> None:
    f = book / "art_style.txt"
    if style.strip():
        f.write_text(style.strip() + "\n", encoding="utf-8")
    elif f.exists():
        f.unlink()


def _chapter_text(f: Path) -> str:
    from .cli import _load_text
    return _load_text(str(f), strip_gutenberg=True)


def _video_work(book: Path, f: Path) -> Path:
    return book / "work" / "video" / f.stem


def plan_pictures_for(book: Path, f: Path, log) -> dict:
    from . import video
    text = _chapter_text(f)
    return video.ensure_plan(text, _video_work(book, f), LLM_URL, LLM_MODEL,
                             book_style(book),
                             len(text) / CHARS_PER_SEC, log=log)


def draw_pictures_for(book: Path, f: Path, log) -> None:
    from . import video
    plan = plan_pictures_for(book, f, log)
    video.draw_checked(plan["pictures"], _video_work(book, f) / "img", plan,
                       book_style(book), LLM_URL, LLM_MODEL, log=log)


def redraw_pictures(book: Path, f: Path, which: list[str]) -> list[str]:
    """Mark pictures of a finished video to be drawn again (by time or id)."""
    from . import video
    work = _video_work(book, f)
    plan = json.loads((work / "plan.json").read_text())
    timeline = json.loads((book / "work" / f"{f.stem}.timeline.json").read_text())
    pics = video.timed(plan, _chapter_text(f), timeline, video.audio_seconds(final_path(book, f)))
    try:
        return video.reject(pics, work / "img", which)
    except ValueError as exc:
        sys.exit(str(exc))


def narrator_character(book: Path) -> str | None:
    """The cast member who is the book's first-person narrator: the registry's narrator (its cast name, e.g.
    "Doctor Watson"; 10-27: this returned the voice label "Watson" while the registry said "Doctor Watson"), else
    the voice cast's label when the looks don't know them yet."""
    try:
        R = _registry(book)
        if R.narrator():
            return R.narrator()
    except (OSError, ValueError):
        pass
    try:
        chars = json.loads((book / "book.cast.json").read_text())["characters"]
    except (OSError, ValueError, KeyError):
        return None
    return next((n for n, c in chars.items() if str(c.get("same_as", "")).lower() == "narrator"), None)


def animate_all(book: Path, files: list[Path], level: str, log, status=lambda **k: None) -> None:
    """Animated shots for every chapter: all planning first (keyframes planned, drawn, checked: the
    language model on the iGPU), then all rendering (the VAE server on the iGPU). One switch for the
    whole job; Strata takes minutes to load (10-17)."""
    from . import animate
    animate.igpu("strata", log)                # the picture plans and checks need it too
    for n, f in enumerate(files, 1):
        status(step=f"planning shots {n}/{len(files)}: {f.stem} ({level})")
        draw_pictures_for(book, f, log)
        animate_for(book, f, level, log, phase="plan")
    for rnd in range(animate.CLIP_ROUNDS + 1):
        for n, f in enumerate(files, 1):
            status(step=f"animating {n}/{len(files)}: {f.stem} ({level})"
                   + (f", again: clips that failed their check" if rnd else ""))
            animate_for(book, f, level, log, phase="render")
        # every clip checked against its plan (the language model's turn on the iGPU)
        animate.igpu("strata", log)
        again = []
        for n, f in enumerate(files, 1):
            status(step=f"checking clips {n}/{len(files)}: {f.stem}")
            again += animate_for(book, f, level, log,
                                 phase="check-final" if rnd == animate.CLIP_ROUNDS else "check")
        if not again:
            break


def animate_for(book: Path, f: Path, level: str, log, phase: str = "all") -> list:
    """Render the chapter's animated shots ("moments" or "animated"); the
    pictures must be drawn. Talking shots are lip-synced to the voices-only
    render (no music under the words)."""
    from . import animate, video
    voices = book / "work" / f"{f.stem}.mp3"
    timeline = book / "work" / f"{f.stem}.timeline.json"
    if not voices.exists() or not timeline.exists():
        raise RuntimeError(f"{f.stem} isn't recorded yet")
    return animate.animate_chapter(level, _chapter_text(f), voices, timeline, _video_work(book, f),
                                   book_style(book), log=log,
                                   narrator=narrator_character(book), llm_url=LLM_URL, llm_model=LLM_MODEL,
                                   phase=phase)


def estimate_text(book: Path, only: str | None = None) -> str:
    """Rough box time per level for the picked chapters (recorded ones use
    their real length and dialogue share)."""
    from . import animate, video
    total = dialogue = 0.0
    pics = 0
    for f in chapter_files(book):
        tl = book / "work" / f"{f.stem}.timeline.json"
        rec = book / "work" / f"{f.stem}.mp3"
        if tl.exists() and rec.exists():
            secs = video.audio_seconds(rec)
            dialogue += sum(r["t1"] - r["t0"] for r in animate.dialogue_runs(json.loads(tl.read_text()), secs))
        else:
            secs = len(_chapter_text(f)) / CHARS_PER_SEC
            dialogue += 0.6 * secs
        total += secs
        pics += max(3, round(secs / 60))
    hours = total / 3600
    base = {"audio": 15 * hours + 5, "music": 18 * hours + 5}
    base["pictures"] = base["music"] + pics * 12 / 60 + 4 * hours + 3
    for lv in ("moments", "animated"):
        base[lv] = base["pictures"] + animate.estimate_minutes(lv, total, dialogue, pics)
    desc = {"audio": "voices only", "music": "voices + score", "pictures": "+ still-picture video",
            "moments": f"+ {animate.MOMENTS_TALK} talking and {animate.MOMENTS_ACTION} action shots",
            "animated": f"fully animated ({dialogue / 60:.0f} min lip-synced dialogue)"}

    def fmt(m):
        return f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"

    rows = [lv for lv in LEVELS if only is None or lv == only]
    head = f"{book.name}: {total / 60:.0f} min of audio" + ("" if only else ", rough box time per level:")
    return "\n".join([head] + [f"  {lv:9s} {fmt(base[lv]):>8s}  {desc[lv]}" for lv in rows])


def video_for(book: Path, f: Path, log, level: str = "pictures") -> Path:
    from . import video
    audio = final_path(book, f)
    timeline = book / "work" / f"{f.stem}.timeline.json"
    if not audio.exists() or not timeline.exists():
        raise RuntimeError(f"{f.stem} isn't recorded yet")
    mp4 = video.make_video(_chapter_text(f), audio, timeline, final_path(book, f, "mp4"),
                           _video_work(book, f), LLM_URL, LLM_MODEL,
                           style=art_style(book), log=log, animated=at_least(level, "moments"))
    out = publish(book, mp4)
    if has_nomusic(book, f.stem):
        degrade(book, f"the {f.stem} video is WITHOUT music (its mix failed: `bookcaster make {book.name} --music-only`, "
                "then the video again)")
    if to_jellyfin(book, f, log):
        from . import jellyfin
        jellyfin.rescan(log)
    return out


def to_jellyfin(book: Path, f: Path, log=print, tag: str = "", mp4: Path | None = None) -> bool:
    """Copy a chapter's finished video to the Jellyfin server, if one is set up
    (~/.config/bookcaster/jellyfin). A failed copy never fails the job: it is one of the job's problems (10-27: it was
    only logged and the job said done). *tag* names a new version beside the
    one already there ("v2": "02 Chapter 2 v2.mp4"; 10-25 user: don't clobber the old one). *mp4*: another video
    of the chapter instead of its finished one (a --from/--to cut, sent as-is)."""
    from . import jellyfin
    mp4 = mp4 or book / "work" / "final" / f"{f.stem}.mp4"
    if not mp4.exists() or jellyfin.config() is None:
        return False
    meta = json.loads((book / "meta.json").read_text()) if (book / "meta.json").exists() else {}
    title = f.read_text(encoding="utf-8").split("\n", 1)[0]
    num = re.match(r"\d+", f.stem)
    name = f"{num.group(0) + ' ' if num else ''}{jellyfin.nice_title(title)}{' ' + tag if tag else ''}.mp4"
    try:
        if jellyfin.send(mp4, meta.get("title") or book.name, name, log=log):
            return True
        why = "the copy failed or the old one is in use (see the log)"
    except Exception as exc:
        why = str(exc)
    log(f"jellyfin: couldn't copy {f.stem}: {why}")
    degrade(book, f"{f.stem} NOT sent to Jellyfin: {why} (`bookcaster jellyfin {book.name}` retries)"[:300])
    return False


def art_sample(book: Path) -> Path:
    """One picture of the opening in the book's art style, to judge it."""
    from . import video
    files = chapter_files(book)
    if not files:
        sys.exit("pick chapters first: bookcaster pick <book> ...")
    style = book_style(book)
    paras = video.paragraphs(_chapter_text(files[0]))[:40]
    plan = video.plan_pictures(paras, LLM_URL, LLM_MODEL, style, 1)
    p = plan["pictures"][0]
    work = book / "work" / "art_sample"
    shutil.rmtree(work, ignore_errors=True)
    video.draw([{"id": "sample", "seed": 1000,
                 "full_prompt": video.full_prompt(p["prompt"], plan.get("look", {}), style)}],
               work, log=lambda m: None)
    out = book / "out" / "auditions" / "art_sample.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(work / "sample.png", out)
    print(f"  {p['prompt'][:200]}")
    return out


def _logger(book: Path):
    log = book / "work" / "job.log"

    def write(msg: str) -> None:
        with open(log, "a") as fh:
            fh.write(msg + "\n")
    return write


@_runner
def run_video_job(book: Path, level: str = "pictures") -> int:
    files = [f for f in chapter_files(book) if final_path(book, f).exists()]
    if not files:
        _set_status(book, state="failed", step="nothing recorded yet (bookcaster make)")
        return 1
    log = _logger(book)
    _set_status(book, state="running", step="video", chapters=len(files), done=0, outputs=[],
                started=time.strftime("%Y-%m-%d %H:%M"))
    outputs = []
    if at_least(level, "moments"):
        try:
            animate_all(book, files, level, log, lambda **k: _set_status(book, **k))
        except Exception as exc:
            log(f"animation failed: {exc}")
            _set_status(book, state="failed", step=f"animation: {exc}"[:300])
            return 1
    for n, f in enumerate(files, 1):
        _set_status(book, step=f"video {n}/{len(files)}: {f.stem} (planning, drawing, building)")
        try:
            outputs.append(str(video_for(book, f, log, level)))
        except Exception as exc:      # report it; the audio is unaffected
            log(f"video failed for {f.stem}: {exc}")
            _set_status(book, state="failed", step=f"video {f.stem}: {exc}"[:300])
            return 1
        _set_status(book, done=n, outputs=outputs)
    _set_status(book, state="done", step="finished", outputs=outputs,
                finished=time.strftime("%Y-%m-%d %H:%M"))
    return 0


# --- the recording job ------------------------------------------------------------

def _status_path(book: Path) -> Path:
    return book / "work" / "job.json"


# One writer of a job's outcome (10-27: `make` said "done" with the video failed - run_mannequin_job's "failed" was
# overwritten by the outer run_job): the runners count their nesting, a nested runner's state goes into the job's
# "failures" instead, and the outermost runner's "done" becomes "failed" / "done with problems" listing what went
# wrong. "problems" are degrades (no music, no effects, a fallback, a video not sent): degrade() adds one.
_STATUS_LOCK = threading.Lock()


def read_status(book: Path) -> dict:
    p = _status_path(book)
    try:
        return json.loads(p.read_text() or "{}") if p.exists() else {}
    except ValueError:
        return {}


def _update_status(book: Path, fn) -> dict:
    """job.json read-modify-written under a lock (the composer thread, the shot flow's degrade() and the main thread
    write it), replaced atomically."""
    p = _status_path(book)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _STATUS_LOCK, open(p.with_name(".job.json.lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = read_status(book)
        fn(st)
        st["updated"] = time.strftime("%H:%M:%S")
        tmp = p.with_name(f".job.json.{os.getpid()}")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(p)
    return st


def _add(st: dict, key: str, text: str) -> None:
    lst = st.setdefault(key, [])
    if text not in lst:
        lst.append(text)


def _set_status(book: Path, **kw) -> None:
    def upd(st):
        if _DEPTH[0] > 1:                       # a nested runner: progress only, its outcome into the lists
            state = kw.pop("state", None)
            for k in ("finished", "started", "outputs", "chapters", "done", "music"):
                kw.pop(k, None)
            if state == "failed":
                _add(st, "failures", str(kw.get("step") or "a step failed"))
        elif kw.get("state") in ("done", "failed"):
            fl, pr = st.get("failures") or [], st.get("problems") or []
            step = str(kw.get("step", st.get("step", "")))
            if fl:
                kw["state"] = "failed"
                step += " - FAILED: " + "; ".join(x for x in fl if x != step)
            elif pr and kw["state"] == "done":
                kw["state"] = "done with problems"
            if pr:
                step += " - PROBLEMS: " + "; ".join(pr)
            kw["step"] = step
        st.update(kw)
    _update_status(book, upd)


def degrade(book, text: str) -> None:
    """Record that the running job did something worse than asked (no music, no effects, a fallback, a video not
    sent to Jellyfin): in work/job.log and job.json "problems", so it ends "done with problems" listing it, never
    plain "done". Outside a job (a CLI command) it is only printed. tools/shot_flow.py calls it for its fallbacks."""
    book = Path(book)
    if _DEPTH[0] > 0:
        try:
            _logger(book)(f"PROBLEM: {text}")
        except OSError:
            pass
        _update_status(book, lambda st: _add(st, "problems", text))
    else:
        print(f"problem: {text}")


def fail_part(book: Path, text: str) -> None:
    """A part of the job failed but the job goes on (one chapter's video): it ends "failed" listing it."""
    _logger(book)(f"FAILED: {text}")
    _update_status(book, lambda st: _add(st, "failures", text))


def sfx_for(book: Path, f: Path, final: Path, log) -> None:
    """Mix sound effects into a finished chapter file (in place)."""
    from . import sfx
    sfx.add_sfx(final, book / "work" / f"{f.stem}.mp3", book / "work" / f"{f.stem}.timeline.json",
                book / "work" / "sfx" / f.stem, LLM_URL, LLM_MODEL, log=log)


@_runner
def run_sfx_job(book: Path) -> int:
    files = [f for f in chapter_files(book) if final_path(book, f).exists()]
    if not files:
        _set_status(book, state="failed", step="nothing recorded yet (bookcaster make)")
        return 1
    log = _logger(book)
    _set_status(book, state="running", step="sound effects", chapters=len(files), done=0, outputs=[],
                started=time.strftime("%Y-%m-%d %H:%M"))
    outputs = []
    for n, f in enumerate(files, 1):
        _set_status(book, step=f"sound effects {n}/{len(files)}: {f.stem}")
        try:
            final = final_path(book, f)
            sfx_for(book, f, final, log)
            outputs.append(str(publish(book, final)))
        except Exception as exc:
            log(f"sound effects failed for {f.stem}: {exc}")
            _set_status(book, state="failed", step=f"sound effects {f.stem}: {exc}"[:300])
            return 1
        _set_status(book, done=n, outputs=outputs)
    _set_status(book, state="done", step="finished", outputs=outputs, finished=time.strftime("%Y-%m-%d %H:%M"))
    return 0


@_runner
def chapter_named(files: list, chapter) -> list:
    """The chapter files a number ("4", "04") or a file stem names."""
    c = str(chapter).strip()
    return [f for f in files if f.stem == c or f.stem.startswith(c.zfill(2) + "_")]


def had_sfx(book: Path, f: Path) -> bool:
    """Whether the chapter's mix carries sound effects (they were planned for it)."""
    return (book / "work" / "sfx" / f.stem / "plan.json").exists()


def drop_score(book: Path, f: Path) -> list:
    """The chapter's music plan and composed cues removed: its next score run plans the music afresh, under the
    planner's rules as they are now (a plan is otherwise kept for good). -> what was removed"""
    d = book / "work" / "score" / f.stem
    gone = [q for q in [d / "plan.json", *sorted(d.glob("cue*.wav"))] if q.exists()]
    for q in gone:
        q.unlink()
    return gone


def run_job(book: Path, level: str = "music", music_only: bool = False, sfx: bool = False,
            chapter: str | None = None) -> int:
    """Everything after casting, in order: delivery cues and the scene plan
    (LLM), then the voices (Fish) while the music composes (ACE), then the
    mix. Finished files go to out/. *music_only* keeps the existing voice
    recordings and redoes just the music (after a style change)."""
    music, video = at_least(level, "music"), at_least(level, "pictures")
    work, out = book / "work", book / "out"
    work.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    log = work / "job.log"
    files = chapter_files(book)
    if not files:
        _set_status(book, state="failed", step="nothing picked (bookcaster pick)")
        return 1
    if music_only and chapter:          # one chapter's music made new: planned again, the other chapters untouched
        files = chapter_named(files, chapter)
        if not files:
            _set_status(book, state="failed", step=f"no chapter {chapter} to redo the music of")
            return 1
        for f in files:
            _logger(book)(f"  {f.stem}: new music asked for, {len(drop_score(book, f))} planned / composed file(s) dropped")
    if music and not http_ok(f"{ACE_URL}/health"):   # 10-27: the music job brings up what it needs
        subprocess.run(["bash", str(STACK), "up", "--music"], capture_output=True)
        for _ in range(60):
            if http_ok(f"{ACE_URL}/health"):
                break
            time.sleep(5)
    if music and not http_ok(f"{ACE_URL}/health"):
        if music_only:                  # asked for the music alone: no music is a failure, not voices "as the mix"
            _set_status(book, state="failed", step="the music server didn't come up (tools/fish_stack.sh up --music)")
            return 1
        music = False                   # a degrade, said in the final status (10-27: it reported plain "done")
        degrade(book, "recorded WITHOUT music: the music server didn't come up (`bookcaster make "
                f"{book.name} --music-only` adds it)")
    nomusic = at_least(level, "music") and not music     # wanted music, got none: the finals are marked
    if music:                           # the score is planned by the language model (10-27: down, so this morning's
        from . import animate           # --music-only "mixed" the voices alone and reported done)
        animate.igpu("strata", _logger(book))
    _set_status(book, state="running", step="reading the cast", chapters=len(files),
                done=0, outputs=[], started=time.strftime("%Y-%m-%d %H:%M"), music=music)
    vm = voice_map(book)
    common = ["--engine", "fish", "--voice-map", vm, "--emote", "--chapters", "off",
              "--llm-url", LLM_URL, "--llm-model", LLM_MODEL, "--bitrate", "192",
              "--cache-stem", stem(book)]
    renders = [work / (f.stem + ".mp3") for f in files]
    scores = [work / "score" / f.stem for f in files]
    style = ["--style", music_style(book)]

    if music_only:
        missing = [r.name for r in renders
                   if not (r.exists() and r.with_name(r.stem + ".timeline.json").exists())]
        if missing or not music:
            _set_status(book, state="failed", step="nothing to redo the music on: "
                        + (f"not recorded yet ({', '.join(missing)})" if missing else "music server down"))
            return 1
    for n, f in enumerate(files, 1):
        if music_only:
            _set_status(book, step=f"scene plan {n}/{len(files)}: {f.stem}")
            tts("score", f, "--audio", renders[n - 1], "--work-dir", scores[n - 1],
                "--llm-url", LLM_URL, "--llm-model", LLM_MODEL, "--plan-only", *style, log=log)
            continue
        _set_status(book, step=f"delivery cues {n}/{len(files)}: {f.stem}")
        if tts("convert", f, *common, "--prepare-only", log=log).returncode:
            _set_status(book, state="failed", step=f"tagging {f.stem} (see work/job.log)")
            return 1
        if music:
            _set_status(book, step=f"scene plan {n}/{len(files)}: {f.stem}")
            tts("score", f, "--audio", renders[n - 1], "--work-dir", scores[n - 1],
                "--llm-url", LLM_URL, "--llm-model", LLM_MODEL, "--plan-only", *style, log=log)
        if video:
            _set_status(book, step=f"picture plan {n}/{len(files)}: {f.stem}")
            try:
                plan_pictures_for(book, f, _logger(book))
            except Exception as exc:
                degrade(book, f"picture plan failed for {f.stem}: {exc}"[:300])

    composer = None
    if music or video:
        # Music, then pictures, on the music GPU while Fish renders on its own.
        def compose_all():
            if music:
                for f, r, sc in zip(files, renders, scores):
                    tts("score", f, "--audio", r, "--work-dir", sc, "--llm-url", LLM_URL,
                        "--llm-model", LLM_MODEL, "--ace-url", ACE_URL, "--ahead", *style, log=log)
            if video:
                for f in files:
                    try:
                        draw_pictures_for(book, f, _logger(book))
                    except Exception as exc:
                        degrade(book, f"drawing failed for {f.stem}: {exc}"[:300])
        composer = threading.Thread(target=compose_all, daemon=True)
        composer.start()

    outputs = []
    for n, (f, r) in enumerate(zip(files, renders), 1):
        if music_only:
            break
        _set_status(book, step=f"recording {n}/{len(files)}: {f.stem}"
                    + (" (music composing alongside)" if music else ""))
        key, key_f = voices_key(f, common), r.with_suffix(".voices")
        if r.exists() and key_f.exists() and key_f.read_text() == key:
            # recorded already with this text and cast (a restarted job): Fish samples afresh every run,
            # so recording again moved every line's timing, and the music and animation plan built on
            # the old timings were thrown away (10-18: the knight's fixed keyframes were lost that way)
            _logger(book)(f"  {f.stem}: voices already recorded with this cast, kept")
        else:
            key_f.unlink(missing_ok=True)
            was = _line_map(book / "work", f.stem)      # where the recording being replaced has each line
            if tts("convert", f, *common, "-o", r, log=log).returncode or not r.exists():
                _set_status(book, state="failed", step=f"recording {f.stem} (see work/job.log)")
                return 1
            apply_pace(book, f, _logger(book), fresh=True, was=was)
            key_f.write_text(key)
        if not music:
            final = final_path(book, f)
            shutil.copyfile(r, final)
            mark_nomusic(book, f.stem, nomusic)
            if sfx:
                _set_status(book, step=f"sound effects {n}/{len(files)}: {f.stem}")
                try:
                    sfx_for(book, f, final, _logger(book))
                except Exception as exc:
                    degrade(book, f"{f.stem} WITHOUT sound effects: {exc}"[:300])
            outputs.append(str(publish(book, final)))
            _set_status(book, done=n, outputs=outputs)
    if composer is not None:
        _set_status(book, step="waiting for the music" + (" and pictures" if video else "")
                    + " to finish")
        composer.join()
    if music:
        for n, (f, r, sc) in enumerate(zip(files, renders, scores), 1):
            _set_status(book, step=f"mixing music {n}/{len(files)}: {f.stem}")
            final = final_path(book, f)
            if tts("score", f, "--audio", r, "--work-dir", sc, "-o", final,
                   "--llm-url", LLM_URL, "--llm-model", LLM_MODEL, "--ace-url", ACE_URL,
                   *style, log=log).returncode or not final.exists():
                if music_only:                   # the old mix stays; the job fails loudly
                    _set_status(book, state="failed", step=f"music mix failed for {f.stem} (see work/job.log)")
                    return 1
                # the voices without music beat nothing - marked (work/final/<stem>.nomusic) so no video is built
                # on it as if it were the mix (10-27: same length as the voices, it passed the video's mix guard)
                shutil.copyfile(r, final)
                mark_nomusic(book, f.stem, True)
                degrade(book, f"{f.stem} saved WITHOUT music: the music mix failed (see work/job.log; "
                        f"`bookcaster make {book.name} --music-only` retries)")
            else:
                mark_nomusic(book, f.stem, False)
            # (redoing the music writes the mix anew: a chapter that had effects gets them back, 11-26)
            if (sfx or (music_only and had_sfx(book, f))) and not video:   # a video's effects come after its animation (below)
                _set_status(book, step=f"sound effects {n}/{len(files)}: {f.stem}")
                try:
                    sfx_for(book, f, final, _logger(book))
                except Exception as exc:
                    degrade(book, f"{f.stem} WITHOUT sound effects: {exc}"[:300])
            outputs.append(str(publish(book, final)))
            _set_status(book, done=n, outputs=outputs)
    if video:
        if level == "moments":
            try:
                animate_all(book, files, level, _logger(book), lambda **k: _set_status(book, **k))
            except Exception as exc:
                degrade(book, f"animation failed, the videos use the still pictures: {exc}"[:300])
        # sound effects by default for videos, made after the animation (the user's order: effects after
        # the video, not alongside it) and before the build, so the video carries them (10-18: the knight
        # video came out without any because --sfx was opt-in)
        if sfx:
            for n, f in enumerate(files, 1):
                _set_status(book, step=f"sound effects {n}/{len(files)}: {f.stem}")
                try:
                    final = final_path(book, f)
                    sfx_for(book, f, final, _logger(book))
                    outputs.append(str(publish(book, final)))
                except Exception as exc:
                    # said in the status, not only the log: the knight video went out without its effects (10-19)
                    degrade(book, f"{f.stem} WITHOUT sound effects: {exc} (`bookcaster sfx` retries)"[:300])
        for n, f in enumerate(files, 1):
            _set_status(book, step=f"building video {n}/{len(files)}: {f.stem}")
            if level == "animated":              # the shot flow (10-24 user: everything optimised is the default)
                if run_mannequin_job(book, f.stem, None, flow="shots"):   # its failure is in the job's failures
                    _logger(book)(f"video failed for {f.stem}: see the shots flow lines above")
                else:
                    outputs.append(str(book / "work" / "final" / f"{f.stem}.mp4"))
                _set_status(book, outputs=outputs)
                continue
            try:
                outputs.append(str(video_for(book, f, _logger(book), level)))
            except Exception as exc:
                fail_part(book, f"video {f.stem}: {exc}"[:300])
            _set_status(book, outputs=outputs)
    # "failed" / "done with problems" with the list when anything above went wrong (_set_status)
    _set_status(book, state="done", step="finished", outputs=outputs, finished=time.strftime("%Y-%m-%d %H:%M"))
    return 1 if read_status(book).get("failures") and _DEPTH[0] <= 1 else 0


def unit_name(book: Path) -> str:
    return "bookcaster-" + re.sub(r"[^A-Za-z0-9_-]", "-", book.name)[:40]


# `bookcaster video --flow 3d --rebuild [places|keys]`: the steps of the keys run asked for again
# `--rebuild staging`: the set is kept; the figures are checked (one found wrong is made again), everybody is placed
# again in the engine and the keys drawn from that. For a change to how people sit, lie or stand: `keys` only
# draws again over the staging as it stands, and `places` builds the whole set first (12-08: a `keys` run
# after a seating fix redrew 61 pictures of people still inside a bed)
REBUILD_REDO = {"places": ("spec",), "keys": ("redraw",), "sets": ("spec",), "sheet": ("spec", "sheet"),
                "staging": ("cast",)}
# `--rebuild sets`: the places built again as far as their sets and no further (no figures, staging or keys): a
# sheet of each set's own wide pictures in out/, to judge a place's world in minutes. `--place` names which.
# `--rebuild sheet`: as `sets`, and each place's drawing drawn again too (else a rebuilt place keeps the drawing its
# set is measured against: a rebuild that redrew it moved the target, 12-05)
REBUILD_UNTIL = {"sets": "set", "sheet": "set"}


@_runner
def run_mannequin_job(book: Path, chapter: str | None, span: str | None, keys_only: bool = False,
                      guide: str | None = None, flow: str = "mannequin", render: str | None = None,
                      review: str | None = None, rebuild: str | bool = False, place: str | None = None) -> int:
    """The mannequin flow (tools/mannequin_flow.py) over one chapter's stretch, as the book's job: needs the 3D plan
    + stage (the moments' shots and motion); draws the hero images and keys, runs LTX, assembles out/*_mannequin.mp4."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import flow3d
    import mannequin_flow as MF
    if flow == "shots":                                       # the shot-list flow (tools/shot_flow.py, 10-23)
        import shot_flow as MF                                # noqa: F811 - same run() contract
    elif flow == "3d":                                        # the same plan, keyed in the 3D engine (11-25)
        import engine_flow as MF                              # noqa: F811 - same run() contract
    planned = flow in ("shots", "3d")                         # the director's shot plan is theirs both
    from . import animate
    log = _logger(book)
    stem = flow3d.chapter_stem(book, chapter or "1")
    t0, t1 = (float(x) for x in (span or "0:1e9").split(":"))
    if not mix_matches_voices(book, stem):                  # the music again, on the paced voices, while the servers are up
        log(f"{stem}: " + ("the mix is the voices WITHOUT music" if has_nomusic(book, stem) else
                           "the mix doesn't match the voices (a pace change since?)") + ": mixing the music again first")
        run_job(book, "music", music_only=True)
        if not mix_matches_voices(book, stem):
            _set_status(book, state="failed", step=f"{flow} flow: the mix of {stem} "
                        + ("still has no music" if has_nomusic(book, stem) else "doesn't match its voices")
                        + " (`bookcaster make --music-only` failed: see work/job.log)")
            return 1
    _set_status(book, state="running", step=f"{flow} flow {stem} {t0:.0f}-{min(t1, 9999):.0f}s",
                started=time.strftime("%Y-%m-%d %H:%M"), outputs=[])
    resume = animate._servers("down", log)                   # keys + LTX use both cards
    try:
        mix = book / "work" / "final" / f"{stem}.mp3"
        if planned:
            shots_ready(book, stem, log, lambda **k: _set_status(book, **k))
        kw = {"render": tuple(float(x) for x in render.split(":"))} if render and planned else {}
        if review and planned:                                # 11-05: the action chains' review cards
            kw["review"] = review
        if rebuild and flow == "3d":                          # the stretch's places built again from their spec,
            kw["redo"] = REBUILD_REDO[rebuild if rebuild in REBUILD_REDO else "places"]   # or only their keys drawn
            if REBUILD_UNTIL.get(rebuild):
                kw["stop"] = REBUILD_UNTIL[rebuild]
            if place:
                kw["only"] = place
        out = MF.run(book, stem, t0, t1, None, mix, log, until="keys" if keys_only else None, guide=guide, **kw)
        if not keys_only and not render and (span is None or covers_chapter(book, stem, out)):  # a whole chapter is the chapter's video
            chapter_video(book, stem, out, log, send=span is None)   # a CLI span run is never sent on its own
        _set_status(book, state="done", step=f"{flow} flow finished: {out}", outputs=[str(out)],
                    finished=time.strftime("%Y-%m-%d %H:%M"))
        return 0
    except (Exception, SystemExit) as exc:                    # noqa: BLE001 - said in the status, not lost
        # (10-25: the LTX memory floor's sys.exit left the status "stopped", the reason only in the journal)
        log(f"{flow} flow failed: {exc!r}")
        import traceback                                       # (12-02: a bare KeyError 'lying' said nothing of where)
        for ln in traceback.format_exc().rstrip().splitlines()[-14:]:
            log(f"  {ln}")
        _set_status(book, state="failed", step=f"{flow} flow: {exc}"[:300])
        return 1
    finally:
        animate._servers("up", log, resume)


def nomusic_path(book: Path, stem: str) -> Path:
    return book / "work" / "final" / f"{stem}.nomusic"


def has_nomusic(book: Path, stem: str) -> bool:
    return nomusic_path(book, stem).exists()


def mark_nomusic(book: Path, stem: str, on: bool) -> None:
    """work/final/<stem>.nomusic: the chapter's finished file is its voices without the music it should have."""
    m = nomusic_path(book, stem)
    if on:
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(time.strftime("%Y-%m-%d %H:%M") + "\n")
    else:
        m.unlink(missing_ok=True)


def mix_matches_voices(book: Path, stem: str) -> bool:
    """True when the chapter's mix (work/final) is as long as its voices (work/<stem>.mp3) and has its music. 10-27
    Speckled Band: the 1.25x pace re-timed the voices and the timeline (57.4 -> 45.9 min) but the mix stayed the 1.0x
    one, so the shot video, timed from the timeline, played over audio that ran 25% slower ("completely out of
    sync"). A voices-only fallback is as long as the voices: its .nomusic marker says it isn't a mix."""
    from .score import audio_seconds
    mix, voices = book / "work" / "final" / f"{stem}.mp3", book / "work" / f"{stem}.mp3"
    if not (mix.exists() and voices.exists()) or has_nomusic(book, stem):
        return False
    v = audio_seconds(voices)
    return abs(audio_seconds(mix) - v) <= max(2.0, 0.01 * v)


def covers_chapter(book: Path, stem: str, mp4: Path) -> bool:
    """True when a video runs the whole chapter's mix (a --from 0 --to <past the end> span is the whole chapter)."""
    from .score import audio_seconds
    mix = book / "work" / "final" / f"{stem}.mp3"
    # (10-25: the Acts cut ends 1.3 s before its mix, the narration's closing silence; 1 s missed it)
    return mix.exists() and audio_seconds(mp4) >= audio_seconds(mix) - max(3.0, 0.02 * audio_seconds(mix))


def stale_sheets(book: Path) -> list:
    """Character and outfit sheets in work/video/refs that no chapter's current looks or wardrobe point to (10-27:
    the 10-15 'two Watsons' sheets and last night's revolver look still sat there - a trap for any lookup by name
    pattern). Pointed-to = the sheet paths the chapter plans' own reference and outfit jobs would draw."""
    from . import video
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import registry as RG
    vd = book / "work" / "video"
    refs = vd / "refs"
    if not refs.exists():
        return []
    R, keep = RG.Book(book), set()
    for pj in vd.glob("[0-9][0-9]_*/plan.json"):
        plan = json.loads(pj.read_text())
        st = R.ref_style(pj.parent.name)
        for j in video.reference_jobs(plan, st, refs) + video.outfit_jobs(plan, st, refs):
            keep.add(Path(j["path"]).name)
    return sorted(f for f in refs.glob("*.png") if f.name not in keep)


def whole_timeline(book: Path, stem: str, log=print) -> int:
    """A chapter's timeline with every line's WHOLE text, restored from the chapter where an older recording cut it
    (10-27: timelines recorded before the engine wrote whole lines kept 160 characters of each - the Speckled Band's
    held 4,952 of 9,812 words, so the director saw "I find many tra" for a 63 s paragraph and looped its desk shots,
    and never heard of the mantel clock). Each line is found in order in the chapter as it was spoken
    (prepare_for_speech), and runs to the next line's start; a line is replaced only when the chapter's text starts
    with it. Rewritten in place (atomically); -> the number of lines restored."""
    from .textprep import prepare_for_speech
    tp, cp = book / "work" / f"{stem}.timeline.json", book / "chapters" / f"{stem}.txt"
    if not tp.exists() or not cp.exists() or (book / "song.json").exists():   # (a song's lines are whole: song.py;
        return 0                        # 11-08: its next [section] label was appended to each section's last line)
    tl = json.loads(tp.read_text())
    prep = re.sub(r"\s+", " ", prepare_for_speech(cp.read_text(encoding="utf-8")))
    norm = lambda z: re.sub(r"\s+", " ", re.sub(r"^<[^>]+>\s*", "", str(z or ""))).strip()
    pos, cur = [], 0
    for x in tl:
        k = norm(x.get("text"))[:40]
        i = prep.find(k, cur) if k else -1
        pos.append(i if 0 <= i <= cur + 4000 else None)
        if pos[-1] is not None:
            cur = i + len(k)
    fixed = 0
    for j, x in enumerate(tl):
        if pos[j] is None:
            continue
        nxt = next((q for q in pos[j + 1:] if q is not None), len(prep))
        full = prep[pos[j]:nxt].strip().strip("\u201c\u201d\"' ").strip()
        old = norm(x.get("text"))
        if len(full) > len(old) + 3 and full.startswith(old[:-3].rstrip()):
            x["text"] = full
            fixed += 1
    if fixed:
        tmp = tp.with_suffix(".tmp")
        tmp.write_text(json.dumps(tl, indent=1, ensure_ascii=False))
        os.replace(tmp, tp)
        log(f"timeline: {fixed} cut line(s) restored to their whole text from the chapter")
    return fixed


def shots_ready(book: Path, stem: str, log=print, status=lambda **k: None) -> None:
    """What the shot flow reads, made first when a chapter has none yet (10-24 user: one bookcaster run from a
    recorded chapter to its video): the chapter plan (pictures, looks, wardrobe, moments, sheets: flow3d plan),
    the moment list (flow3d/plan.json, CPU) and the outfits and sheets the LoRAs learn from (the LoRAs themselves:
    shot_flow.run, on both XTXs while the director plans). No LoRA = no keys."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import flow3d
    vd = book / "work" / "video" / stem
    whole_timeline(book, stem, log)          # every line whole before anything reads it (10-27)
    if not (vd / "plan.json").exists() or not (vd / "anim" / "manifest.json").exists():
        status(step=f"shots: planning {stem} (looks, moments, sheets)")
        flow3d.plan(book, stem, log=log, shot_flow=True)
    if not (vd / "flow3d" / "plan.json").exists():
        R, cx = flow3d._ctx(book, stem)
        try:
            R.plan(cx)
        finally:                                 # only the moment routing reads it; the shot flow runs without
            os.environ.pop("REMAKE_FULL3D", None)
    import shot_flow                         # the outfits first: each LoRA learns its person's outfits (10-25: a
    shot_flow.wardrobe(book, stem, log)      # wardrobe planned after the LoRAs made them stale at the keys)
    from . import video
    plan = json.loads((vd / "plan.json").read_text())   # then any sheet a changed look or outfit needs: each LoRA
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))   # learns from its sheet (10-25: one
    import registry as RG                                # trained on an old sheet); in the REFERENCE style, the
    st = RG.Book(book).ref_style(vd.name)
    video.draw([], vd / "img", log=log, plan=plan,       # registry's (photographic when nobody chose one)
               style=st)
    # every sheet checked against its look (age, gender, outfit, a cartoon face) before a LoRA or figure learns
    # from it: a book planned before a question was added is asked it once here (12-11: Elsie's doll face was never
    # caught, the plan's check had run before the question existed); a redrawn sheet retrains its LoRA and figure
    bad = flow3d.check_sheets(plan, st, book / "work" / "video" / "refs", log)
    if bad:
        log(f"!!! shots: {len(bad)} sheet(s) still fail after their redraws (refs/sheet_checks.json): {bad}")
    # the LoRAs: shot_flow.run trains them on both cards beside the director (11-06, loras_beside)


def chapter_video(book: Path, stem: str, mp4: Path, log=print, send: bool = True) -> None:
    """Make a finished whole-chapter video the chapter's video (work/final/<stem>.mp4, what `bookcaster jellyfin`
    sends) and send it to Jellyfin when a server is set up (send=False: only the first)."""
    final = book / "work" / "final" / f"{stem}.mp4"
    tmp = final.with_name(f".{final.name}.{os.getpid()}")        # swapped in whole (10-27: unlink + link left a gap)
    tmp.unlink(missing_ok=True)
    os.link(mp4, tmp)
    os.replace(tmp, final)
    log(f"{stem}: chapter video is now {mp4.name}")
    if send and to_jellyfin(book, book / "chapters" / f"{stem}.txt", log):
        from . import jellyfin
        jellyfin.rescan(log)


@_runner
def run_flow3d_job(book: Path, stage: str, chapter: str | None = None, auto: bool = False,
                   jellyfin: bool = False, keys_only: bool = False, span: str | None = None) -> int:
    """The assets and stage steps draw on both XTX cards too: the voice and music servers are paused for them as
    for video (10-21: `bookcaster stop` brought the servers back onto card 05 and the stage step's prop drawing
    ran out of memory there), and come back after. assets pauses them only around its GPU steps (10-27: its CPU
    planning kept them down for nothing)."""
    from . import animate
    paused: list = []

    def gpu_on():
        if not paused:
            paused.extend(animate._servers("down", _logger(book)) or ["none"])

    def gpu_off():
        if paused:
            animate._servers("up", _logger(book), [k for k in paused if k != "none"])
            paused.clear()
    if stage == "stage":
        gpu_on()
    try:
        return _run_flow3d_job(book, stage, chapter, auto, jellyfin, keys_only, gpu_on, gpu_off, span)
    finally:
        gpu_off()


def _run_flow3d_job(book: Path, stage: str, chapter: str | None = None, auto: bool = False,
                    jellyfin: bool = False, keys_only: bool = False, gpu_on=None, gpu_off=None,
                    span: str | None = None) -> int:
    """A full-3D stage as the book's job (tools/flow3d.py): plan | assets | stage | video, per chapter.
    span "t0:t1" (11-24): assets | stage | video for the moments of that stretch of ONE chapter only."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import flow3d
    log = _logger(book)
    chapters = [chapter] if chapter else [f.stem for f in chapter_files(book) if final_path(book, f).exists()]
    _set_status(book, state="running", step=f"3d {stage}" + (f" {span.replace(':', '-')} s" if span else ""),
                chapters=len(chapters), done=0, outputs=[],
                started=time.strftime("%Y-%m-%d %H:%M"))
    outputs = []
    try:
        if stage == "plan":                                   # stage 0: from the text (no animation)
            for n, c in enumerate(chapters, 1):
                r = flow3d.plan(book, c, log=log)
                outputs.append(r["manifest"])
                _set_status(book, done=n, outputs=outputs)
            _set_status(book, state="done", step=f"3d plan finished: next `bookcaster assets {book.name}`",
                        outputs=outputs, finished=time.strftime("%Y-%m-%d %H:%M"))
            return 0
        if stage == "assets":
            r = flow3d.assets(book, chapter, log=log, gpu_on=gpu_on, gpu_off=gpu_off, span=span)
            _set_status(book, state="done", step=f"3d assets: {len(r['pending'])} item(s) wait for review "
                        f"(`bookcaster review {book.name}`)", finished=time.strftime("%Y-%m-%d %H:%M"))
            return 0
        for n, c in enumerate(chapters, 1):
            if stage == "stage":
                flow3d.stage(book, c, log=log, span=span)
            else:
                resume = None
                from . import animate
                resume = animate._servers("down", log)        # LTX needs both cards (voice + music paused)
                try:
                    mp4 = flow3d.video(book, c, log=log, status=lambda **k: _set_status(book, **k), auto=auto,
                                       jellyfin=jellyfin, keys_only=keys_only, span=span)
                finally:
                    animate._servers("up", log, resume)
                if mp4 is None:                               # waiting for review / nothing ready: say so
                    _set_status(book, state="waiting", step=f"3d {stage}: waiting (see the log: review, holds or blocked)",
                                finished=time.strftime("%Y-%m-%d %H:%M"))
                    return 2
                outputs.append(str(mp4))
            _set_status(book, done=n, outputs=outputs)
    except SystemExit as exc:                                 # the preflight / a stage refused: say why
        log(f"3d {stage} stopped: {exc}")
        _set_status(book, state="failed", step=f"3d {stage}: {exc}"[:300])
        return 1
    except Exception as exc:
        log(f"3d {stage} failed: {exc}")
        _set_status(book, state="failed", step=f"3d {stage}: {exc}"[:300])
        return 1
    _set_status(book, state="done", step=f"3d {stage} finished", outputs=outputs, finished=time.strftime("%Y-%m-%d %H:%M"))
    return 0


def _book_lock_path(book: Path) -> Path:
    return book / "work" / ".book.lock"


@contextmanager
def book_lock(book: Path, what: str, wait: bool = True):
    """The book's own lock (work/.book.lock): its job holds it for the whole run, a foreground command for its own;
    10-27: `keyframes`, `art --sample` and `assets --plan-only` wrote the book's files beside its running job."""
    p = _book_lock_path(book)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.seek(0)
            if not wait:
                sys.exit(f"{book.name} is busy: {f.read().strip() or 'another command'} is working on it")
            fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        f.truncate()
        f.write(f"{what} (pid {os.getpid()})")
        f.flush()
        try:
            yield
        finally:
            f.seek(0)
            f.truncate()
            f.flush()


def _book_busy(book: Path) -> str:
    p = _book_lock_path(book)
    if not p.exists():
        return ""
    with open(p, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.seek(0)
            return f.read().strip() or "another command"
        fcntl.flock(f, fcntl.LOCK_UN)
    return ""


@contextmanager
def foreground(book: Path, what: str, gpu: bool = True):
    """A command run in the terminal that writes the book's files (and, *gpu*, uses the cards / iGPU / servers):
    refused while the book's job runs, and while another job holds the box (it never waits: it says so and stops)."""
    from . import boxlease
    if _unit_active(unit_name(book)):
        sys.exit(f"{book.name}'s job is running: `{what}` would fight it for the book's files"
                 + (" and the GPUs" if gpu else "") + f" - wait for it (`bookcaster status {book.name}`) "
                 f"or `bookcaster stop {book.name}` first")
    with ExitStack() as es:
        es.enter_context(book_lock(book, what, wait=False))
        if gpu:
            try:
                es.enter_context(boxlease.lease(book.name, what, wait=False))
            except BlockingIOError as exc:
                sys.exit(f"the box is busy: {exc} is using the GPUs; `{what}` needs them too - try again when it's "
                         "done (`bookcaster status`)")
        yield


def run_held(book: Path, fn) -> int:
    """A job's whole run: the book's lock, then the box lease (one GPU job at a time on the box; a second one waits,
    saying for whom). What was up when it took the box goes in job.json "box_before": `stop` gives back exactly that."""
    from . import boxlease

    def waiting(h):
        _set_status(book, state="waiting", step=f"waiting for {boxlease.who(h)} to finish (the box runs one GPU "
                    "job at a time; this one starts by itself after it)")
    with book_lock(book, "its job"):
        with boxlease.lease(book.name, "job", on_wait=waiting):
            _set_status(book, state="running", step="starting", box_before=box_state())
            return fn()


def _secs(v, dflt: float) -> float:
    """--from / --to: seconds or m:ss."""
    if not v:
        return dflt
    m_, _, s_ = v.rpartition(":")
    return float(m_ or 0) * 60 + float(s_)


def _span(a) -> str | None:
    """--from/--to as the job's span "t0:t1" (s); None without either = the whole chapter."""
    return f"{_secs(a.t_from, 0.0)}:{_secs(a.t_to, 1e9)}" if (a.t_from or a.t_to) else None


def _span_args(s, what: str) -> None:
    s.add_argument("--from", dest="t_from", help=f"{what}: its start (seconds or m:ss; default 0)")
    s.add_argument("--to", dest="t_to", help="its end (seconds or m:ss; default the chapter's end)")


def start_job(book: Path, level: str = "music", music_only: bool = False,
              video_only: bool = False, storyboard: bool = False, sfx: bool = False,
              sfx_only: bool = False, flow3d: str | None = None, chapter: str | None = None,
              auto_approve: bool = False, jellyfin: bool = False, keys_only: bool = False,
              span: str | None = None, guide: str | None = None, render: str | None = None,
              review: str | None = None, rebuild: str | bool = False, place: str | None = None) -> None:
    from . import boxlease
    unit = unit_name(book)
    if _unit_active(unit):
        sys.exit(f"already recording {book.name} — `bookcaster status {book.name}`")
    busy = _book_busy(book)
    if busy:
        sys.exit(f"{book.name} is busy: {busy} is working on it; start the job when it's done")
    subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    (book / "work").mkdir(exist_ok=True)
    migrate_outputs(book)                # (was done by `status`: files moved by a status call, 10-27)
    p = _status_path(book)
    old = p.read_text() if p.exists() else None
    # a fresh status for the new job (its problems and failures start empty); the old one comes back if the job
    # can't start (10-27: it was left {})
    p.write_text(json.dumps({"state": "starting", "step": "starting", "problems": [], "failures": [],
                             "updated": time.strftime("%H:%M:%S")}, indent=1))
    # the 3D stages run Blender, Qwen-Image and LTX children (host RAM ~20-60 GB): the box's floor rules apply inside.
    # BOOKCASTER_JOB tags every process of the job, the renderers in scopes of their own too (`stop` ends just those)
    cmd = ["systemd-run", "--user", f"--unit={unit}", "-p", f"MemoryMax={'100G' if flow3d else '8G'}",
           "-p", "MemorySwapMax=0", f"--working-directory={book}", f"--setenv=BOOKCASTER_JOB={unit}",
           # the job runs the code it was started from (11-08: a branch's CLI started main's installed package)
           f"--setenv=PYTHONPATH={Path(__file__).resolve().parents[1]}",
           # the job directs with the model its caller named (a unit takes nothing from the caller's shell)
           *[f"--setenv={k}={os.environ[k]}" for k in JOB_ENV if os.environ.get(k)],
           sys.executable, "-m", "tts_reader.bookcaster", "_job", str(book)]
    cmd += ["--level", level]
    if storyboard:
        cmd.append("--storyboard")
    if sfx:
        cmd.append("--sfx")
    if sfx_only:
        cmd.append("--sfx-only")
    if music_only:
        cmd.append("--music-only")
        if chapter and not flow3d:
            cmd += ["--chapter", str(chapter)]
    if video_only:
        cmd.append("--video-only")
    if flow3d:
        cmd += ["--flow3d", flow3d] + (["--chapter", str(chapter)] if chapter else []) + \
            (["--auto-approve"] if auto_approve else []) + (["--jellyfin"] if jellyfin else []) + \
            (["--keys-only"] if keys_only else []) + (["--span", span] if span else []) + \
            (["--render", render] if render else []) + \
            (["--review", review] if review else []) + \
            (["--guide", guide] if guide else []) + \
            (["--rebuild", rebuild if rebuild in REBUILD_REDO else "places"] if rebuild else []) + \
            (["--place", place] if place else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        if old is None:
            p.unlink(missing_ok=True)
        else:
            p.write_text(old)
        sys.exit(f"couldn't start the job for {book.name}: {((r.stderr or '') + (r.stdout or '')).strip()[-400:]}")
    h = boxlease.holder()
    if h and h.get("book") != book.name:
        print(f"(the box is busy with {boxlease.who(h)}: this job waits for it, then starts by itself)")


def describe_status(book: Path) -> str:
    p = _status_path(book)
    if not p.exists():
        return f"{book.name}: not recorded yet"
    st = read_status(book)
    active = _unit_active(unit_name(book))
    state = st.get("state", "?")
    if state in ("running", "waiting", "starting") and not active:      # shown, never written (stop writes "stopped")
        state = "stopped (the job is no longer running)"
    lines = [f"{book.name}: {state} — {st.get('step', '')} "
             f"[{st.get('done', 0)}/{st.get('chapters', '?')} chapters, updated {st.get('updated', '?')}]"]
    for f in chapter_files(book):        # what's in out/ now (names change per recording)
        for ext in ("mp3", "mp4"):
            for o in published(book, f.stem, ext):
                lines.append(f"  ready: {o}" + ("  (WITHOUT music)" if ext == "mp3" and has_nomusic(book, f.stem) else ""))
    for x in st.get("failures") or []:
        lines.append(f"  FAILED: {x}")
    for x in st.get("problems") or []:
        lines.append(f"  problem: {x}")
    log = book / "work" / "job.log"
    if state not in ("done",) and log.exists():
        tail = [l for l in log.read_text(errors="replace").splitlines() if l.strip()][-4:]
        lines += ["  log: " + l[:160] for l in tail]
    return "\n".join(lines)


def stop_job(book: Path) -> int:
    """`bookcaster stop`: end this book's job - its unit and the processes it tagged, nothing of anyone else's - and give
    the box back what the job took (restore_idle). An inactive unit is left alone, status and all (10-27: stop
    overwrote a "done" with "stopped" and started servers when nothing was running)."""
    unit = unit_name(book)
    st = read_status(book)
    if not _unit_active(unit):
        print(f"{book.name}: no job running ({st.get('state', 'never run')}): nothing stopped, nothing changed")
        return 0
    pids = job_pids(unit)                       # before the unit goes: its renderers live in scopes of their own
    subprocess.run(["systemctl", "--user", "stop", unit])
    end_pids(pids, print)
    _set_status(book, state="stopped", step=f"cancelled by `bookcaster stop` (was: {st.get('step', '')})"[:300])
    print(f"stopped {book.name}")
    restore_idle(book, st, print)
    return 0


def pace_text(book: Path) -> str:
    pace, own = pace_spec(book)
    return f"{book.name}: pace {pace:g}x" + "".join(f", {k} {v:g}x" for k, v in sorted(own.items()))


def change_pace(book: Path, pace: float, who: str | None = None) -> int:
    """`bookcaster pace <book> <value>`: re-time the recorded chapters, then say - and only then start - the music
    remix. 10-27: it re-paced and deleted work under a running job, then start_job refused "already recording" after
    the damage, and it decided the remix from the last job's "music" flag."""
    if _unit_active(unit_name(book)):
        sys.exit(f"{book.name}'s job is running: a pace change would re-time the files under it - nothing changed. "
                 f"Wait for it (`bookcaster status {book.name}`) or `bookcaster stop {book.name}` first")
    with book_lock(book, "pace", wait=False):
        # the chapters whose finished file has its music now (a score, no .nomusic marker): they get it again
        scored = {f.stem for f in chapter_files(book) if (book / "work" / "final" / f"{f.stem}.mp3").exists()
                  and (book / "work" / "score" / f.stem).exists() and not has_nomusic(book, f.stem)}
        if who:                         # one voice's own pace; the book's stays
            own = dict(pace_spec(book)[1])
            own[pace_voice(book, who)] = pace
            set_pace(book, book_pace(book), own)
        else:
            set_pace(book, pace)
        changed = [f.stem for f in chapter_files(book) if apply_pace(book, f, print)]
    print(pace_text(book))
    if not changed:
        return 0
    remix = [c for c in changed if c in scored]
    if remix:
        print(f"starting a background job: `bookcaster make {book.name} --music-only` - the music of "
              f"{', '.join(remix)} mixed again at the new pace (it brings the music server up); "
              f"`bookcaster status {book.name}` follows it")
        start_job(book, level="music", music_only=True)
    else:
        print(f"re-paced {', '.join(changed)}; they had no music, so nothing was started "
              f"(`bookcaster make {book.name} --music-only` adds it)")
    print("then remake the video / effects if they had them")
    return 0


def book_flow(book: Path) -> str:
    """The book's video flow (flow.txt; set by `video --flow` and `assets/stage --flow`): "3d" unless set, the
    default since 12-03 (before it "shots", 10-24)."""
    f = book / "flow.txt"
    return f.read_text().strip() if f.exists() else "3d"


def set_book_flow(book: Path, flow: str | None) -> None:
    if flow and flow != "2d":
        (book / "flow.txt").write_text(flow + "\n")


# The 3D flow of October (figures shaped and staged outside the engine: `assets`, `stage`, `review`, `approve`, and
# `video --flow mannequin`) is retired (11-25): the 3D flow is `video --flow 3d`, which plans, builds, stages and
# keys in one job (tools/engine_flow.py). Its commands say so and start nothing.
RETIRED_CMDS = ("assets", "stage", "review", "approve")
RETIRED = ("{what} belongs to the 3D flow retired on 11-25 and starts nothing. The 3D flow is one command now: "
           "bookcaster video <book> --flow 3d [--chapter N] [--from T --to T] [--keys-only]")

# --- CLI ------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bookcaster", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="search Project Gutenberg")
    s.add_argument("query", nargs="+")
    s = sub.add_parser("fetch", help="download a Gutenberg book by id")
    s.add_argument("id", type=int)
    s.add_argument("--name", help="library folder name (default: from the title)")
    s.add_argument("--title", help="the book's title, when the downloaded file does not carry it")
    s.add_argument("--author")
    s = sub.add_parser("abridge", help="make a shorter version of a book, as a new book in the library")
    s.add_argument("book")
    s.add_argument("--minutes", type=float, required=True, help="listening time to aim for, at the book's pace")
    s.add_argument("--name", help="the new book's folder (default: <book>_<minutes>min)")
    s.add_argument("--outline-only", action="store_true", help="stop after the scene list and its word budgets")
    s.add_argument("--no-trim", action="store_true",
                   help="keep the scenes as first written when the whole comes out longer than --minutes")
    s.add_argument("--rate", nargs="*", default=[], metavar="S12=5",
                   help="set a scene's rating by hand (0 leave out, 2 one sentence, 3-5 shown: short to long)")
    s = sub.add_parser("chapters", help="list a book's chapters")
    s.add_argument("book")
    s = sub.add_parser("pick", help="choose chapters: numbers, ranges (3-5), title words, or all")
    s.add_argument("book")
    s.add_argument("selectors", nargs="+")
    s = sub.add_parser("cast", help="propose or direct the cast (no --do = show it)")
    s.add_argument("book")
    s.add_argument("--do", action="append", default=[], metavar="COMMAND",
                   help="direction in plain English, 'Name = voice', 'voices'... (repeatable)")
    s.add_argument("--fresh", action="store_true", help="start the cast over")
    s = sub.add_parser("voices", help="the voice library")
    s.add_argument("--filter", default="", help="only voices whose description has this text")
    s.add_argument("--mine", action="store_true", help="only voices made from your own recordings")
    s = sub.add_parser("voice-add", help="make a cast voice from your own recording")
    s.add_argument("recording", help="any audio/video file; 20 s to a few minutes of clear reading")
    s.add_argument("--name", required=True)
    s.add_argument("--gender", default="", help="Male / Female")
    s.add_argument("--description", default="", help="how it sounds (used when casting)")
    s.add_argument("--accent", default="")
    s.add_argument("--replace", action="store_true", help="overwrite an existing voice of that name")
    s = sub.add_parser("voice-remove", help="delete one of your recorded voices")
    s.add_argument("name")
    s = sub.add_parser("audition", help="render a character's line in their cast voice")
    s.add_argument("book")
    s.add_argument("who")
    s.add_argument("--text", help="the line to say (default: one of theirs from the book)")
    s = sub.add_parser("music", help="set or show the book's music style (no style = show it)")
    s.add_argument("book")
    s.add_argument("style", nargs="*", help="plain words, e.g. 'solo piano, romantic era'")
    s.add_argument("--clear", action="store_true", help="back to the default (the planner picks per scene)")
    s.add_argument("--sample", action="store_true", help="compose a 30 s sample in this style")
    s = sub.add_parser("mood", help="set or show the feeling you want in how the story's places are built and dressed")
    s.add_argument("book")
    s.add_argument("mood", nargs="*", help="plain words, e.g. 'warm and festive, lantern light'")
    s.add_argument("--clear", action="store_true")
    s = sub.add_parser("put", help="3d: put someone somewhere by hand (a baby in a manger, someone in a bed), whatever "
                                   "the shot plan says; no words = show what is put")
    s.add_argument("book")
    s.add_argument("who", nargs="?", help="the character's name, as `bookcaster look` lists it")
    s.add_argument("where", nargs="?", help="where, in plain words: 'in the manger', 'on the bench by the door'")
    s.add_argument("--pose", choices=["lying", "sitting", "standing"], default="lying")
    s.add_argument("--place", default="", help="only in the place whose name holds these words")
    s.add_argument("--from", dest="t0", help="only from this time (mm:ss)")
    s.add_argument("--to", dest="t1", help="only up to this time (mm:ss)")
    s.add_argument("--clear", action="store_true", help="take back what was put (all of it, or this person's)")
    s = sub.add_parser("dress", help="3d: say how a place is laid out and dressed (the desk on the other side, a chair "
                                     "by the fire); its drawing and set are made again by it. No words = show")
    s.add_argument("book")
    s.add_argument("place", nargs="?", help="words of the place's name, as the keys list it: 'Sitting Room'")
    s.add_argument("words", nargs="?", help="what you want there, in plain words")
    s.add_argument("--clear", action="store_true", help="take back what was asked (all of it, or this place's)")
    s = sub.add_parser("direct-beside", help="3d: have the director plan a stretch another way BESIDE the book's "
                                             "plan (nothing of the book changes) and list both sets of shots")
    s.add_argument("book")
    s.add_argument("--chapter", default="1")
    s.add_argument("--from", dest="t_from", help="start (mm:ss)")
    s.add_argument("--to", dest="t_to", help="end (mm:ss)")
    s.add_argument("--as", dest="as_", default="scene", help="the try's name (its folder: shots_as_<name>)")
    s.add_argument("--effort", default="medium", help="the director's thinking: off, low, medium, high")
    s.add_argument("--no-scene-plan", action="store_true", help="passage by passage only, as the book's plan is made")
    s.add_argument("--trim", action="store_true", help="the conversation trimmed as in the book's plan")
    s = sub.add_parser("shot", help="3d: direct one shot by hand: what is seen in the shot on screen at a time, and "
                                    "how it is framed; no words = show the shots directed")
    s.add_argument("book")
    s.add_argument("time", nargs="?", help="a time the shot is on screen (mm:ss)")
    s.add_argument("words", nargs="?", help="what is seen: who, doing what, where, in plain words")
    s.add_argument("--framing", choices=["close", "medium", "wide"])
    s.add_argument("--clear", action="store_true", help="take back the direction (all, or the one at this time)")
    s = sub.add_parser("period", help="set or show the story's time period (every picture is drawn in it)")
    s.add_argument("book")
    s.add_argument("period", nargs="*", help="plain words, e.g. 'early medieval Northern Europe, around 1000 AD'")
    s.add_argument("--clear", action="store_true")
    s = sub.add_parser("art", help="set or show the picture style for videos (no style = show it)")
    s.add_argument("book")
    s.add_argument("style", nargs="*", help="plain words, e.g. 'moody oil painting'")
    s.add_argument("--clear", action="store_true", help="back to the default style")
    s.add_argument("--auto", action="store_true",
                   help="the story chooses it again (the planner's language model); a chapter already planned keeps "
                        "its sheets in its own style until it is planned again")
    s.add_argument("--sample", action="store_true", help="draw one picture of the opening")
    s = sub.add_parser("video", help="make the picture video of the recorded chapters (background job)")
    s.add_argument("book")
    s.add_argument("--level", choices=LEVELS[2:], default="pictures",
                   help="pictures (stills, default) | moments (+ animated key moments) | animated")
    s.add_argument("--flow", choices=["2d", "3d", "mannequin", "shots"], default=None,
                   help="default 3d. shots: the director splits the narration into 2-5 s shots of one action each -> one opening "
                        "picture per shot (LoRAs + the place, no 3D) -> LTX two-stage for action (two takes), pipelined; "
                        "3d: the same shots, each staged in the 3D engine (a figure per person made from their sheet, "
                        "a set per place) and its still redrawn into the opening picture -> the same LTX render; "
                        "mannequin: retired")
    s.add_argument("--from", dest="t_from", help="mannequin, shots, 3d: the stretch's start (seconds or m:ss; default 0)")
    s.add_argument("--to", dest="t_to", help="mannequin, shots, 3d: the stretch's end (seconds or m:ss; default the "
                   "chapter's end)")
    s.add_argument("--render", default=None, help="shots: direct the whole --from/--to stretch but draw, render and "
                   "assemble only this window, e.g. 1:06-2:06 (10-27 user: a minute per learning cycle)")
    s.add_argument("--review", choices=["off", "agent", "user"], default=None,
                   help="shots: each action chain line's 3 takes wait on a review card (shots/review/<chain>/<line>/"
                        "card.json -> choice.json: pick, accept or override; 600 s, then the vision judge's pick). "
                        "Default: agent; off leaves every pick to the judge")
    s.add_argument("--chapter", help="3d: the chapter number (default: every recorded chapter)")
    s.add_argument("--auto-approve", action="store_true", help="3d: the automated QA gates instead of the review")
    s.add_argument("--jellyfin", action="store_true", help="3d: send the finished video to Jellyfin")
    s.add_argument("--keys-only", action="store_true",
                   help="3d: draw + check every keyframe and make the keyframe preview video (out/*_keys.mp4); no LTX")
    s.add_argument("--rebuild", nargs="?", const="places", choices=sorted(REBUILD_REDO),
                   help="3d: build the stretch's places again from their spec (set, crowd, staging, keys), though "
                        "they were finished; the cast's figures and the library's pieces are kept. `--rebuild sets`: "
                        "only as far as the sets, with a sheet of their wide pictures in out/. `--rebuild keys`: "
                        "only the keys are drawn again from the staging as it stands (a picture whose words did not "
                        "change is kept; nobody is moved). `--rebuild staging`: the set is kept, its people are placed "
                        "again in it and their keys drawn again. A place's drawing is kept through every rebuild; "
                        "`--rebuild sheet` draws it again too")
    s.add_argument("--place", help="3d, with --rebuild: only the place whose name holds these words")
    s.add_argument("--guide", choices=["depth", "full", "pins"],
                   help="mannequin: how a landing action's staging steers its clip - depth (the staged depth video, "
                        "light), full (the depth video at full strength), pins (start/hit/end keys drawn on the staging)")
    # the full-3D stages (tools/flow3d.py): each resumable, cached under work/video/
    s = sub.add_parser("song", help="make a song (audio + lyrics) into a one-chapter book for the shot flow's music video "
                       "(vocals separated, lyric lines timed); then `bookcaster video <dir> --level animated`")
    s.add_argument("dir", help="the song's book folder (made if missing)")
    s.add_argument("--audio", required=True, help="the song's recording (lossless preferred: the cut is muxed on it)")
    s.add_argument("--lyrics", required=True, help="the lyrics, sections marked [Verse 1], [Chorus], ...")
    s.add_argument("--title", default="")
    s.add_argument("--tags", default="", help="the recording's style notes (e.g. Suno's tags)")
    s.add_argument("--suno", default=None, help="a Suno clip.json: its title and metadata.tags")
    s.add_argument("--singer", default="", help="who sings lead on screen (default: the language model picks)")
    s.add_argument("--direction", default=None, help="the author's own direction for the video, verbatim (looks, "
                   "outfits, places, scenes and shots follow it; a change plans them again); default: the one stored")
    s.add_argument("--keep-looks", action="store_true", help="a changed --direction re-plans the scenes and shots only "
                   "(the style, looks, places and LoRAs stay)")
    s = sub.add_parser("plan", help="3d stage 0: plan a chapter from the text (pictures, looks, moments, ref sheets)")
    s.add_argument("book")
    s.add_argument("--chapter", required=True)
    # 10-27: `assets <book>` started a 35-min GPU job (servers paused) on a shots-flow book; now it lists, --do builds
    s = sub.add_parser("assets", help="3d: list what the book's 3D models would be (no --do), or build them "
                                      "(--do: background job, both cards)")
    s.add_argument("book")
    s.add_argument("--chapter")
    s.add_argument("--do", action="store_true", help="build them (a background job on both cards)")
    s.add_argument("--flow", choices=["3d", "mannequin"], help="the book's video flow is this (set once; the 3D "
                   "assets are only for the 3d / mannequin flows)")
    s.add_argument("--plan-only", action="store_true", help="(the default) plan and list, no GPU")
    _span_args(s, "only what the moments of this stretch of --chapter use (people, LoRAs, props, places)")
    s = sub.add_parser("stage", help="3d: list (no --do) or stage (--do: background job) every scene of a chapter")
    s.add_argument("book")
    s.add_argument("--chapter", required=True)
    s.add_argument("--do", action="store_true", help="stage them (a background job)")
    s.add_argument("--flow", choices=["3d", "mannequin"], help="the book's video flow is this (set once)")
    s.add_argument("--plan-only", action="store_true", help="(the default)")
    _span_args(s, "only the moments of this stretch of the chapter")
    s = sub.add_parser("review", help="3d: the QA sheets to look at and what still waits for approval")
    s.add_argument("book")
    s.add_argument("--chapter")
    s = sub.add_parser("approve", help="3d: approve assets/scenes (names from `bookcaster review`)")
    s.add_argument("book")
    s.add_argument("items", nargs="*")
    s.add_argument("--auto", action="store_true", help="approve whatever passed its automated checks")
    s.add_argument("--reject", action="store_true")
    s = sub.add_parser("estimate", help="rough box time for each level")
    s.add_argument("book")
    s = sub.add_parser("pace", help="set or show the listening speed (1.25 = a quarter faster, pitch kept)")
    s.add_argument("book")
    s.add_argument("value", nargs="?", type=float)
    s.add_argument("--who", help="one voice's own pace (its spoken lines), e.g. --who Helen 1.0; the book's stays")
    s = sub.add_parser("sfx", help="add sound effects to the recorded chapters (background job)")
    s.add_argument("book")
    s = sub.add_parser("storyboard", help="review pack before recording: voices, looks, music, art (background job)")
    s.add_argument("book")
    s = sub.add_parser("keyframes", help="preview the keyframe stage on a few frames (minutes)")
    s.add_argument("book")
    s.add_argument("--sample", type=int, default=8, help="how many key frames, spread through the chapter")
    s.add_argument("--replan", action="store_true", help="plan the sampled scenes afresh under the current rules")
    s.add_argument("--clips", action="store_true", help="also animate the sample (action engine)")
    s.add_argument("--chapter", type=int, default=1)
    s = sub.add_parser("sheets", help="list the character and outfit sheets no current look or outfit points to")
    s.add_argument("book")
    s.add_argument("--prune", action="store_true", help="move them to work/video/refs/old/ (kept, never deleted)")
    s = sub.add_parser("look", help="show or change how characters look in the pictures")
    s.add_argument("book")
    s.add_argument("--do", action="append", default=[], metavar="NAME = DESCRIPTION",
                   help='full new description of a character or a place, e.g. "Roylott = a man of about 60, clean-shaven, black hair, ..."')
    s.add_argument("--swap", nargs=2, metavar=("A", "B"), help="two characters trade looks (LoRAs + sheets too)")
    s.add_argument("--photo", nargs="+", metavar=("NAME", "FILE"),
                   help="draw a character from photographs of a real person (yourself, or someone who agreed): up to 8, "
                        "facing the camera and from the sides")
    s.add_argument("--photo-add", nargs="+", metavar=("NAME", "FILE"),
                   help="more photographs of someone already drawn from photographs, e.g. their face from each side "
                        "(NAME alone: the stored ones are read again, their view and the age they show)")
    s = sub.add_parser("redraw", help="redraw video pictures you don't like, then rebuild the video")
    s.add_argument("book")
    s.add_argument("which", nargs="+", help="when it's on screen (12:30) or its number (p021)")
    s.add_argument("--chapter", help="which chapter's video (a number or title words), if several")
    s = sub.add_parser("make", help="record the picked chapters (background job)")
    s.add_argument("book")
    s.add_argument("--level", choices=LEVELS, default=None,
                   help="audio | music (default) | pictures (+ still-picture video) | "
                        "moments (+ animated key moments) | animated (fully animated)")
    s.add_argument("--no-music", action="store_true", help="same as --level audio")
    s.add_argument("--music-only", action="store_true",
                   help="keep the recorded voices, redo only the music (after `music` changes the style)")
    s.add_argument("--chapter", default=None,
                   help="with --music-only: plan and compose this chapter's music afresh, the others untouched")
    s.add_argument("--video", action="store_true", help="same as --level pictures")
    s.add_argument("--sfx", action="store_true",
                   help="add sound effects (ambience + spot effects); on by default for the video levels")
    s.add_argument("--no-sfx", action="store_true", help="no sound effects, even for a video")
    s = sub.add_parser("status", help="recording progress (all books, or one)")
    s.add_argument("book", nargs="?")
    s = sub.add_parser("stop", help="cancel a recording job")
    s.add_argument("book")
    s = sub.add_parser("jellyfin", help="copy finished videos to the Jellyfin server (all books, or one)")
    s.add_argument("book", nargs="?")
    s.add_argument("--video", default=None, help="first make this finished whole-chapter video the chapter's video")
    s.add_argument("--chapter", default=None, help="only this chapter (default: every picked chapter)")
    s.add_argument("--tag", default="", help="send as a new version beside the old one: --tag v2")
    s.add_argument("--part", default=None, help="send this cut of a chapter (a --from/--to video in out/) as-is, "
                   "beside the chapter: \"09 The Speckled Band (0-10 min).mp4\"")
    s = sub.add_parser("tidy", help="list a book's waste (leftovers nothing reads any more); --do removes it")
    s.add_argument("book", nargs="?", help="default: every book")
    s.add_argument("--do", action="store_true", help="remove what is listed (the essentials always stay)")
    s = sub.add_parser("archive", help="copy a book's essentials (the book without its waste) to another disk")
    s.add_argument("book", nargs="?", help="default: every book")
    s.add_argument("--to", default=None, help=f"the folder the copies go in (default: {ARCHIVE})")
    sub.add_parser("library", help="books on this machine")
    sub.add_parser("services", help="voice / music / LLM server status")
    s = sub.add_parser("_job")
    s.add_argument("book")
    s.add_argument("--span", default=None)
    s.add_argument("--render", default=None)
    s.add_argument("--review", default=None)
    s.add_argument("--level", choices=LEVELS, default="music")
    s.add_argument("--music-only", action="store_true")
    s.add_argument("--video-only", action="store_true")
    s.add_argument("--storyboard", action="store_true")
    s.add_argument("--sfx", action="store_true")
    s.add_argument("--sfx-only", action="store_true")
    s.add_argument("--flow3d", choices=["plan", "assets", "stage", "video", "mannequin", "shots", "3d"], help="a full-3D stage (tools/flow3d.py)")
    s.add_argument("--chapter")
    s.add_argument("--plan-only", action="store_true")
    s.add_argument("--auto-approve", action="store_true")
    s.add_argument("--jellyfin", action="store_true")
    s.add_argument("--keys-only", action="store_true")
    s.add_argument("--guide")
    s.add_argument("--rebuild", nargs="?", const="places", choices=sorted(REBUILD_REDO))
    s.add_argument("--place")
    a = ap.parse_args(argv)
    if a.cmd in RETIRED_CMDS or (a.cmd == "video" and a.flow == "mannequin"):
        sys.exit(RETIRED.format(what=f"`bookcaster {a.cmd}`" + (" --flow mannequin" if a.cmd == "video" else "")))
    if a.cmd == "video" and a.flow is None:          # the 3D engine flow is the default (12-03 user); --flow 2d / shots ask
        a.flow = "3d"                                # for the older ones

    if a.cmd == "search":
        res = search(" ".join(a.query))
        if not res:
            print("no matches")
        for r in res:
            print(f"{r['id']:>6}  {r['title'][:70]}" + (f"  — {r['author']}" if r["author"] else ""))
    elif a.cmd == "fetch":
        d = fetch(a.id, a.name, a.title, a.author)
        meta = json.loads((d / "meta.json").read_text())
        chs = chapters_of(d)
        total = sum(len(c.text) for c in chs)
        print(f"saved {meta['title']} by {meta['author'] or 'unknown'} as '{d.name}' "
              f"({len(chs)} chapters, ~{minutes(total) / 60:.1f} h of narration)")
    elif a.cmd == "abridge":
        return abridge(book_dir(a.book), a.minutes, a.name, a.outline_only, a.rate, not a.no_trim)
    elif a.cmd == "chapters":
        d = book_dir(a.book)
        for i, c in enumerate(chapters_of(d), 1):
            print(f"{i:>3}. {c.title[:70]:<70} ~{minutes(len(c.text)):.0f} min")
    elif a.cmd == "pick":
        d = book_dir(a.book)
        files = pick(d, a.selectors)
        total = sum(len(f.read_text(encoding="utf-8")) for f in files)
        for f in files:
            print(f"  {f.stem}")
        print(f"picked {len(files)} chapter(s), ~{minutes(total):.0f} min of narration")
    elif a.cmd == "cast":
        d = book_dir(a.book)
        if not (d / "selection.txt").exists():
            sys.exit("pick chapters first: bookcaster pick <book> ...")
        args = cast_args(d) + (["--fresh-cast"] if a.fresh else [])
        for c in (a.do or ["cast"]):
            args += ["--do", c]
        return tts(*args).returncode
    elif a.cmd == "voices":
        with urlopen(FISH_URL.rsplit("/v1/", 1)[0] + "/voices", timeout=10) as r:
            vs = json.loads(r.read())
        mine = {k for k, v in voice_meta().items()
                if str(v.get("source", "")).startswith(USER_SOURCE)}
        for v in vs:
            if a.mine and v["name"] not in mine:
                continue
            desc = " ".join(str(v.get(k, "")) for k in ("gender", "age", "accent", "description") if v.get(k))
            if a.filter.lower() in (v["name"] + " " + desc).lower():
                print(f"{v['name']:<28} {desc[:110]}")
    elif a.cmd == "voice-add":
        return voice_add(Path(a.recording).expanduser(), a.name, a.gender, a.description,
                         a.accent, a.replace)
    elif a.cmd == "voice-remove":
        voice_remove(a.name)
    elif a.cmd == "audition":
        d = book_dir(a.book)
        with foreground(d, "audition"):
            print(audition(d, a.who, a.text))
    elif a.cmd == "music":
        d = book_dir(a.book)
        if a.clear or a.style:
            set_music_style(d, "" if a.clear else " ".join(a.style))
            if (d / "out").exists() and any((d / "out").glob("*.mp3")):
                print("(finished chapters keep their old music; `bookcaster make <book> "
                      "--music-only` redoes just the music in a few minutes, keeping the voices)")
        print(f"music style for {d.name}: {music_style(d) or 'default (chosen per scene)'}")
        if a.sample:
            if not http_ok(f"{ACE_URL}/health"):
                sys.exit("the music server isn't up: tools/fish_stack.sh up all")
            with foreground(d, "music --sample"):
                print(music_sample(d))
    elif a.cmd == "put":
        d = book_dir(a.book)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "assets" / "scenes"))
        import put as PUT
        puts = PUT.read(d)

        def secs(v):
            if not v:
                return None
            m = re.fullmatch(r"(?:(\d+):)?(\d+(?:\.\d+)?)", v.strip())
            if not m:
                sys.exit(f"'{v}' is not a time: write mm:ss")
            return int(m.group(1) or 0) * 60 + float(m.group(2))
        if a.clear:
            puts = [p for p in puts if a.who and p["who"].lower() != a.who.lower()]
            PUT.write(d, puts)
        elif a.who and a.where:
            cast = [c.get("name") for c in (json.loads((d / "book.cast.json").read_text()).get("characters") or [])
                    if isinstance(c, dict) and c.get("name")] if (d / "book.cast.json").exists() else []
            who = next((c for c in cast if c.lower() == a.who.lower()), None) \
                or next((c for c in cast if a.who.lower() in c.lower()), None)
            if cast and not who:
                sys.exit(f"no character '{a.who}' in {d.name}: {', '.join(cast)}")
            who = who or a.who
            new = {"who": who, "at": a.where.strip(), "pose": a.pose, "place": a.place.strip(),
                   "from": secs(a.t0), "to": secs(a.t1)}
            puts = [p for p in puts if not (p["who"] == who and (p.get("place") or "") == new["place"]
                                            and p.get("from") == new["from"] and p.get("to") == new["to"])] + [new]
            PUT.write(d, puts)
        elif a.who:
            sys.exit('say where too: bookcaster put <book> "<who>" "<where>" [--pose lying|sitting|standing]')
        if not puts:
            print(f"nobody is put by hand in {d.name}: the shot plan alone places people")
        for p in puts:
            when = "".join(f" {k} {int(v // 60)}:{int(v % 60):02d}" for k, v in (("from", p.get("from")), ("to", p.get("to"))) if v is not None)
            print(f"  {p['who']}: {p.get('pose', 'standing')} {p['at']}" + (f" (in {p['place']})" if p.get("place") else "") + when)
        if a.clear or (a.who and a.where):
            print("  used when the places are next built: `bookcaster video <book> --flow 3d --rebuild places`")
    elif a.cmd == "direct-beside":
        d = book_dir(a.book)
        if (st := read_status(d)) and st.get("state") == "running":
            sys.exit(f"{d.name} has a job running: the director serves one request at a time")
        os.environ.update(BOOKCASTER_SHOTS_AS=a.as_, BOOKCASTER_DIRECT_EFFORT="" if a.effort == "off" else a.effort,
                          BOOKCASTER_DIRECT_SCENE_PLAN="0" if a.no_scene_plan else "1",
                          BOOKCASTER_DIRECT_WHOLE_SCENE="0" if a.trim else "1")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import flow3d
        import shot_flow
        stem = flow3d.chapter_stem(d, a.chapter or "1")
        print(shot_flow.plan_beside(d, stem, _secs(a.t_from, 0.0), _secs(a.t_to, 1e9),
                                    log=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)))
    elif a.cmd == "dress":
        d = book_dir(a.book)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "assets" / "scenes"))
        import dress as DRESS
        places = DRESS.read(d)
        if a.clear:
            places = [p for p in places if a.place and p["place"].lower() != a.place.lower()]
            DRESS.write(d, places)
        elif a.place and a.words:
            places = [p for p in places if p["place"].lower() != a.place.lower()] + [
                {"place": a.place.strip(), "words": " ".join(a.words.split())}]
            DRESS.write(d, places)
        elif a.place:
            sys.exit('say what you want there: bookcaster dress <book> "<place>" "<words>"')
        for p in places:
            print(f"  {p['place']}: {p['words']}")
        print("  the place's drawing and set are made again by it when the place is next built: "
              f"`bookcaster video {d.name} --flow 3d --rebuild places --place \"<place>\"`" if places
              else "  nothing is asked of any place")
    elif a.cmd == "shot":
        d = book_dir(a.book)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "assets" / "scenes"))
        import put as PUT
        shots = PUT.read_shots(d)
        t = None
        if a.time:
            m = re.fullmatch(r"(?:(\d+):)?(\d+(?:\.\d+)?)", a.time.strip())
            if not m:
                sys.exit(f"'{a.time}' is not a time: write mm:ss")
            t = int(m.group(1) or 0) * 60 + float(m.group(2))
        if a.clear:
            shots = [s for s in shots if t is not None and abs(s["t"] - t) > 0.5]
            PUT.write(d, PUT.read(d), shots)
        elif t is not None and a.words:
            shots = [s for s in shots if abs(s["t"] - t) > 0.5] + [{"t": t, "words": a.words.strip(), "framing": a.framing}]
            PUT.write(d, PUT.read(d), sorted(shots, key=lambda s: s["t"]))
        elif a.time:
            sys.exit('say what is seen too: bookcaster shot <book> <mm:ss> "<what is seen>" [--framing close|medium|wide]')
        if not shots:
            print(f"no shot of {d.name} is directed by hand")
        for s in sorted(shots, key=lambda s: s["t"]):
            print(f"  {int(s['t'] // 60)}:{int(s['t'] % 60):02d}" + (f" ({s['framing']})" if s.get("framing") else "") + f": {s['words']}")
        if a.clear or (t is not None and a.words):
            print("  used when the places are next built: `bookcaster video <book> --flow 3d --rebuild places`")
    elif a.cmd == "period":
        d = book_dir(a.book)
        f = d / "period.txt"
        if a.clear and f.exists():
            f.unlink()
        elif a.period:
            f.write_text(" ".join(a.period).strip() + "\n", encoding="utf-8")
        print(f"time period for {d.name}: {f.read_text().strip() if f.exists() else '(not set: the 3D plan reads it from the text)'}")
    elif a.cmd == "mood":
        d = book_dir(a.book)
        f = d / "mood.txt"
        if a.clear and f.exists():
            f.unlink()
        elif a.mood:
            f.write_text(" ".join(a.mood).strip() + "\n", encoding="utf-8")
        print(f"mood of the places of {d.name}: {f.read_text().strip() if f.exists() else '(not set: the story alone decides)'}")
        if a.clear or a.mood:
            print("  used when a place in the open is next built: `bookcaster video <book> --flow 3d --rebuild places`")
    elif a.cmd == "art":
        d = book_dir(a.book)
        if a.clear or a.style:
            set_art_style(d, "" if a.clear else " ".join(a.style))
        if getattr(a, "auto", False):                # 11-05: the story chooses (the planner's language model)
            art_auto(d)
        print(f"picture style for {d.name}: {art_style(d) or book_style(d) + ' (none chosen: photographic)'}")
        if a.sample:
            with foreground(d, "art --sample"):
                print(art_sample(d))
    elif a.cmd == "video" and a.flow in ("shots", "3d"):
        d = book_dir(a.book)
        secs = _secs
        # no --from/--to is the whole chapter: no span, so the finished video is the chapter's and goes to Jellyfin
        # (11-05: a "0.0:1e9" span always went in, and a span run is never sent)
        span = _span(a)
        render = None
        if getattr(a, "render", None):
            r0, _, r1 = a.render.partition("-")
            w0, w1 = secs(r0, 0.0), secs(r1, 1e9)
            f0, f1 = secs(a.t_from, 0.0), secs(a.t_to, 1e9)
            if not r1 or not (f0 <= w0 < w1 <= f1):      # 10-28: "288.4:303.4" read as 288 min, 0 shots, a crash
                sys.exit(f"--render {a.render!r}: give START-END inside the --from/--to stretch "
                         f"({f0:g}-{f1:g} s), e.g. 1:06-2:06 or 288.4-303.4")
            render = f"{w0}:{w1}"
        set_book_flow(d, a.flow)
        start_job(d, flow3d=a.flow, chapter=a.chapter or "1", span=span, keys_only=a.keys_only, guide=a.guide,
                  render=render, review=getattr(a, "review", None), rebuild=getattr(a, "rebuild", False),
                  place=getattr(a, "place", None))
        print(f"making the {a.flow}-flow {'keyframes (stops before the video; review sheet in out/)' if a.keys_only else 'video'} "
              f"of {d.name} ({a.t_from or '0'}-{a.t_to or 'end'}) in the background — `bookcaster status {d.name}`")
    elif a.cmd == "song":
        from . import song
        title, tags = a.title, a.tags
        if a.suno:
            cj = json.loads(Path(a.suno).expanduser().read_text())
            title, tags = title or cj.get("title") or "", tags or (cj.get("metadata") or {}).get("tags") or ""
        d = Path(a.dir).expanduser()
        if HOME in d.resolve().parents:
            print(f"(a song book in {HOME} shows up in the library like any book)")
        song.make(d, Path(a.audio), Path(a.lyrics), title=title, tags=tags, singer=a.singer, direction=a.direction,
                  keep_looks=a.keep_looks)
        print(f"made {d}: now `bookcaster video {d} --level animated --flow shots`")
    elif a.cmd == "plan":
        d = book_dir(a.book)
        start_job(d, flow3d="plan", chapter=a.chapter)
        print(f"3d plan for {d.name} in the background — `bookcaster status {d.name}`, then `bookcaster assets {d.name}`")
    elif a.cmd in ("assets", "stage"):
        d = book_dir(a.book)
        if a.flow:
            set_book_flow(d, a.flow)
        if a.do and a.plan_only:
            sys.exit("--do builds, --plan-only lists: pick one")
        span = _span(a)
        if span and not a.chapter:
            sys.exit("--from/--to is a stretch of one chapter: give --chapter")
        if a.do and book_flow(d) not in ("3d", "mannequin"):
            sys.exit(f"{d.name}'s videos use the {book_flow(d)} flow, which needs no 3D {a.cmd}: nothing started. To "
                     f"build them for the 3D flow: bookcaster {a.cmd} {d.name} --do --flow 3d")
        if not a.do:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
            import flow3d
            with foreground(d, f"{a.cmd} (list)", gpu=False):
                r = (flow3d.assets(d, a.chapter, plan_only=True, span=span) if a.cmd == "assets"
                     else flow3d.stage(d, a.chapter, plan_only=True, span=span))
            print("\n".join(r.get("blocked", [])) or json.dumps(r.get("pending", r.get("rc", {})), indent=1))
            print(f"(a listing: nothing built. `bookcaster {a.cmd} {d.name} --do` builds them in a background job "
                  "on both cards, pausing the voice and music servers)")
        else:
            start_job(d, flow3d=a.cmd, chapter=a.chapter, span=span)
            print(f"3d {a.cmd} for {d.name}" + (f" ({a.t_from or '0'}-{a.t_to or 'end'})" if span else "")
                  + f" in the background — `bookcaster status {d.name}`, then `bookcaster review {d.name}`")
    elif a.cmd in ("review", "approve"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import flow3d
        d = book_dir(a.book)
        if a.cmd == "review":
            flow3d.review(d, a.chapter)
        else:
            done = flow3d.auto_approve(d) if a.auto else flow3d.approve(d, a.items, "rejected" if a.reject else "approved")
            print(f"{'rejected' if a.reject else 'approved'}: {', '.join(done)}" if done else "nothing matched")
    elif a.cmd == "video":
        d = book_dir(a.book)
        if not any(final_path(d, f).exists() for f in chapter_files(d)):
            sys.exit("nothing recorded yet: bookcaster make <book> (or make --video)")
        start_job(d, level=a.level, video_only=True)
        print(f"making the video ({a.level}) for {d.name} in the background — `bookcaster status {d.name}`; "
              f"the .mp4 appears in {d / 'out'}")
    elif a.cmd == "redraw":
        d = book_dir(a.book)
        files = [f for f in chapter_files(d) if final_path(d, f, "mp4").exists()]
        if a.chapter:
            files = [f for f in files if f.stem.startswith(a.chapter.zfill(2) + "_")
                     or a.chapter.lower() in f.stem.lower()]
        if len(files) != 1:
            sys.exit("which chapter? --chapter <number>: " + ", ".join(f.stem for f in files)
                     if files else "no finished video to redraw")
        f = files[0]
        print("rejected " + ", ".join(redraw_pictures(d, f, a.which)))
        start_job(d, level="pictures", video_only=True)
        print(f"redrawing and rebuilding in the background — `bookcaster status {d.name}`")
    elif a.cmd == "make":
        d = book_dir(a.book)
        if not chapter_files(d):
            sys.exit("pick chapters first: bookcaster pick <book> ...")
        # (10-27: --music-only keeps the recorded voices; it never needs the voice server)
        if not getattr(a, "music_only", False) and not http_ok(FISH_URL.rsplit("/v1/", 1)[0] + "/health"):
            sys.exit("the voice server isn't up: tools/fish_stack.sh up all")
        level = a.level or ("pictures" if a.video else "audio" if a.no_music else "music")
        if a.no_music and at_least(level, "music"):
            sys.exit("--no-music conflicts with --level " + level)
        # videos get sound effects unless told not to (user 10-18: "why didn't the sound effects go in
        # by default?"); audio-only levels keep them opt-in
        sfx = (a.sfx or at_least(level, "pictures")) and not a.no_sfx
        if a.chapter and not a.music_only:
            sys.exit("--chapter goes with --music-only (new music for one chapter)")
        if a.chapter and not chapter_named(chapter_files(d), a.chapter):
            sys.exit(f"no chapter {a.chapter} in {d.name}")
        start_job(d, level=level, music_only=a.music_only, sfx=sfx, chapter=a.chapter)
        if at_least(level, "moments"):
            print(estimate_text(d, only=level))
        print(f"recording {d.name} in the background — `bookcaster status {d.name}`; "
              f"finished files appear in {d / 'out'}")
    elif a.cmd == "status":
        books = [book_dir(a.book)] if a.book else [p.parent.parent for p in sorted(HOME.glob("*/work/job.json"))]
        print("\n".join(describe_status(b) for b in books) or "nothing recorded yet")
    elif a.cmd == "stop":
        return stop_job(book_dir(a.book))
    elif a.cmd == "jellyfin":
        from . import jellyfin
        if jellyfin.config() is None:
            sys.exit(f"no Jellyfin server set up ({jellyfin.CONFIG})")
        books = [book_dir(a.book)] if a.book else [p.parent for p in sorted(HOME.glob("*/book.txt"))]
        if a.part:
            if not a.book:
                sys.exit("--part needs the book")
            v = Path(a.part).expanduser().resolve()
            if not v.exists():
                sys.exit(f"{v} is missing")
            files = chapter_files(books[0])
            if a.chapter:
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
                import flow3d
                files = [f for f in files if f.stem == flow3d.chapter_stem(books[0], a.chapter)]
            if len(files) != 1:
                sys.exit("--part: say which chapter it is cut from (--chapter N)")
            if not a.tag:                       # "_0-600_shots.mp4" -> "(0-10 min)"
                m = re.search(r"_(\d+)-(\d+)_shots\.mp4$", v.name)
                a.tag = (f"({int(m.group(1)) // 60}-{int(m.group(2)) // 60} min)" if m else "(part)")
            if to_jellyfin(books[0], files[0], tag=a.tag, mp4=v):
                jellyfin.rescan()
            return 0
        if a.video:
            if not a.book:
                sys.exit("--video needs the book")
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
            import flow3d
            stem, v = flow3d.chapter_stem(books[0], a.chapter or "1"), Path(a.video).expanduser().resolve()
            if not v.exists() or not covers_chapter(books[0], stem, v):
                sys.exit(f"{v} is missing or doesn't run the whole of {stem}")
            chapter_video(books[0], stem, v, send=False)
        if a.chapter and not a.book:
            sys.exit("--chapter needs the book")
        if a.chapter:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
            import flow3d
        sent = [to_jellyfin(b, f, tag=a.tag) for b in books for f in chapter_files(b)
                if not a.chapter or f.stem == flow3d.chapter_stem(b, a.chapter)]
        if any(sent):
            jellyfin.rescan()
        elif not any((b / "work" / "final" / f"{f.stem}.mp4").exists()
                     for b in books for f in chapter_files(b)):
            print("no finished videos to send")
    elif a.cmd in ("tidy", "archive"):
        from . import tidy as TD
        ue_home = Path(os.environ.get("ASSETS_UE_HOME", "~/ue")).expanduser()
        if a.cmd == "tidy" and a.book == "3d":          # the 3D build area alone (shared by every book)
            TD.tidy_builds(ue_home, do=a.do)
            return 0
        books = [book_dir(a.book)] if a.book else [d.parent for d in sorted(HOME.glob("*/book.txt"))]
        total, bad = 0, 0
        if a.cmd == "tidy" and not a.book:
            total += TD.tidy_builds(ue_home, do=a.do)
        for d in books:
            if a.cmd == "archive":
                bad += bool(TD.archive(d, Path(a.to or ARCHIVE).expanduser()))
            elif a.do and _unit_active(unit_name(d)):
                print(f"{d.name}: a job is running; not touched")
            else:
                total += TD.tidy(d, do=a.do)
        if a.cmd == "tidy" and len(books) > 1:
            print(f"all books: {total / 2**30:.1f} GB of waste " + ("removed" if a.do else "found"))
        return 1 if bad else 0
    elif a.cmd == "library":
        for d in sorted(HOME.glob("*/book.txt")):
            meta = json.loads((d.parent / "meta.json").read_text()) if (d.parent / "meta.json").exists() else {}
            picked = len(chapter_files(d.parent))
            done = len(list((d.parent / "out").glob("*.mp3"))) if (d.parent / "out").exists() else 0
            print(f"{d.parent.name:<34} {meta.get('title', '')[:40]:<40} picked {picked}, finished {done}")
    elif a.cmd == "services":
        return subprocess.run(["bash", str(STACK), "status"]).returncode
    elif a.cmd == "_job":
        def job():
            if a.flow3d in ("shots", "3d"):
                return run_mannequin_job(Path(a.book), a.chapter, a.span, keys_only=a.keys_only, guide=a.guide,
                                         flow=a.flow3d, render=getattr(a, "render", None),
                                         review=getattr(a, "review", None), rebuild=getattr(a, "rebuild", False),
                                         place=getattr(a, "place", None))
            if a.flow3d:
                return run_flow3d_job(Path(a.book), a.flow3d, a.chapter, auto=a.auto_approve, jellyfin=a.jellyfin,
                                      keys_only=a.keys_only, span=a.span)
            if a.storyboard:
                return run_storyboard_job(Path(a.book))
            if a.sfx_only:
                return run_sfx_job(Path(a.book))
            if a.video_only:
                return run_video_job(Path(a.book), a.level)
            return run_job(Path(a.book), a.level, music_only=a.music_only, sfx=a.sfx,
                           chapter=a.chapter if a.music_only else None)
        def job_then_tidy():
            rc = job()
            if not rc:                  # a job that ended well clears what its LoRA picks prove unused (tidy.AUTO)
                from . import tidy as TD
                try:
                    TD.tidy(Path(a.book), do=True, kinds=TD.AUTO)
                    TD.tidy_builds(Path(os.environ.get("ASSETS_UE_HOME", "~/ue")).expanduser(), do=True)
                except OSError as e:
                    print(f"tidy: {e}")
            return rc
        return run_held(Path(a.book), job_then_tidy)
    elif a.cmd == "estimate":
        print(estimate_text(book_dir(a.book)))
    elif a.cmd == "pace":
        d = book_dir(a.book)
        if a.value is None:
            print(pace_text(d))
        else:
            return change_pace(d, a.value, a.who)
    elif a.cmd == "sfx":
        d = book_dir(a.book)
        if not any(final_path(d, f).exists() for f in chapter_files(d)):
            sys.exit("nothing recorded yet: bookcaster make <book>")
        start_job(d, sfx_only=True)
        print(f"adding sound effects to {d.name} in the background — `bookcaster status {d.name}`")
    elif a.cmd == "storyboard":
        d = book_dir(a.book)
        if not chapter_files(d):
            sys.exit("pick chapters first: bookcaster pick <book> ...")
        start_job(d, storyboard=True)
        print(f"making the storyboard for {d.name} in the background (a few minutes) — "
              f"`bookcaster status {d.name}`; files appear in {d / 'out' / 'storyboard'}")
    elif a.cmd == "keyframes":
        d = book_dir(a.book)
        with foreground(d, "keyframes"):
            print(keyframes_sample(d, a.sample, a.chapter, a.replan, a.clips))
    elif a.cmd == "sheets":
        d = book_dir(a.book)
        old = stale_sheets(d)
        print(f"{len(old)} sheet(s) no current look or outfit points to" + (":" if old else ""))
        for f in old:
            print(f"  {f.name}")
        if a.prune and old:
            dst = d / "work" / "video" / "refs" / "old"
            dst.mkdir(parents=True, exist_ok=True)
            for f in old:
                f.rename(dst / f.name)
            print(f"moved to {dst}")
    elif a.cmd == "look":
        d = book_dir(a.book)
        if a.swap:
            swap_looks(d, *a.swap)
            return 0
        if a.photo_add:
            with _llm_lent():
                who, redraw = add_photos(d, a.photo_add[0], a.photo_add[1:])
            print(f"{who}: photographs added. " + ("Their sheet is drawn again from them" if redraw else
                  "Their sheet stays; their LoRA is trained again with the side views") +
                  " at the next video job.")
            return 0
        if a.photo:
            if len(a.photo) < 2:
                sys.exit("use --photo NAME FILE [FILE ...]")
            with _llm_lent():
                who, desc = set_photo(d, a.photo[0], a.photo[1:])
            print(f"{who} now: {desc}\n(drawn from the photographs: their sheet and scenes are redrawn at the "
                  "next storyboard or video job)")
            return 0
        for cmd in a.do:
            if "=" not in cmd:
                sys.exit('use "Name = full new description"')
            name, desc = (x.strip() for x in cmd.split("=", 1))
            m = re.fullmatch(r"(.+?)\s*\((.+)\)", name)
            if m:                      # "Edric (star-iron armor) = ..." : one outfit from the wardrobe
                who = set_outfit(d, m.group(1).strip(), m.group(2).strip(), desc)
                if not who:
                    sys.exit(f"no outfit '{m.group(2)}' for {m.group(1)} (bookcaster look shows them)")
                print(f"{who} now: {desc}")
                continue
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
            import registry as RG
            if RG.Book(d).place_entry(name) is not None:     # a place: its one description (10-29 user: Watson
                slot = RG.write_place(d, RG.Book(d).place_entry(name), desc, overwrite=True)   # behind the desk)
                print(f"place {slot} now: {desc} (its picture is redrawn at the next video job)")
                continue
            print(f"{set_look(d, name, desc, pinned=True)} now: {desc} (pinned: the look audit keeps it)")
        if a.do:
            print("their character sheet and scenes are redrawn at the next storyboard or video job")
        else:
            print(show_looks(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
