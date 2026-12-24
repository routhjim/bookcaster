"""The director's own server for every request that sends words only (stdlib).

A book's box has one language model (BOOKCASTER_LLM_URL) that also reads pictures. Where the director has a server
of its own (BOOKCASTER_DIRECTOR_URL: a larger model on another machine), every request of words addressed to the
box's model is asked of that server instead: it is much faster and writes better. Pictures never go there: the
helpers that send one do not come through here, and a request that holds one is passed on as it is.

`words(fn, url, model, chars, max_tokens)` -> fn(url, model), on the director's server when the request was for
the box's model, the server is set and answers, and the request fits its context; one request at a time. A request
the server fails is asked of the box's model, and so is everything for DOWN_S after.
"""
from __future__ import annotations

import os
import threading
import time
from urllib.request import urlopen

BOX_URL = "http://127.0.0.1:18100/v1/chat/completions"
CONTEXT = 64000             # tokens the director's server holds, the answer's included
CHARS_PER_TOKEN = 3.0       # a prompt's size in tokens, taken on the safe side
ANSWER_S = 5.0              # how long the server may take to answer /v1/models
UP_S = 60.0                 # an answer is trusted this long
DOWN_S = 600.0              # after a failure the box's model is asked this long
LOCK = threading.Lock()     # the server takes one request at a time
_STATE = {"checked": 0.0, "up": False, "down_until": 0.0, "said": set()}


def box_url() -> str:
    return os.environ.get("BOOKCASTER_LLM_URL", BOX_URL)


def server() -> tuple:
    """(url, model or "") of the director's own server, ("", "") when none is set."""
    return (os.environ.get("BOOKCASTER_DIRECTOR_URL", "").strip(),
            os.environ.get("BOOKCASTER_DIRECTOR_MODEL", "").strip())


def named(body: dict, url: str) -> dict:
    """The request's body as `url` is to get it: one for the director's own server names no model unless
    BOOKCASTER_DIRECTOR_MODEL names one. (12-23 user: "as long as you didn't specify the model, the desktop server
    will route things correctly": it serves several models and picks by what a request holds; every request of
    words went there under the box's model's name.)"""
    durl, dmodel = server()
    if durl and url == durl and not dmodel:
        return {k: v for k, v in body.items() if k != "model"}
    return body


def _say(key: str, msg: str, log) -> None:
    if key not in _STATE["said"]:
        _STATE["said"].add(key)
        log(msg)


def answers(url: str, log=print, now=None) -> bool:
    now = time.time() if now is None else now
    if now < _STATE["down_until"]:
        return False
    if _STATE["up"] and now - _STATE["checked"] < UP_S:
        return True
    try:
        with urlopen(url.rsplit("/chat/", 1)[0] + "/models", timeout=ANSWER_S) as r:
            r.read(1)
        _STATE.update(checked=now, up=True)
        _say("up", f"director: words are asked of its own model at {url}", log)
        return True
    except Exception as e:                    # noqa: BLE001  (any failure to answer: the box's model)
        failed(url, e, log, now)
        return False


def failed(url: str, e: Exception, log=print, now=None) -> None:
    now = time.time() if now is None else now
    _STATE.update(up=False, down_until=now + DOWN_S)
    _STATE["said"].discard("up")
    log(f"!!! director: {url} failed ({e.__class__.__name__}): the box's model is asked for the next "
        f"{DOWN_S / 60:g} min")


def words(fn, url: str, model: str, chars: int, max_tokens: int, log=print):
    """fn(url, model) for a request of words only (see the module's words)."""
    durl, dmodel = server()
    if not durl or durl == url or url != box_url() or not answers(durl, log):
        return fn(url, model)
    need = int(chars / CHARS_PER_TOKEN) + int(max_tokens)
    if need > CONTEXT:
        log(f"director: a request of about {need} tokens with its answer is over the {CONTEXT} of {durl}: asked of "
            "the box's model")
        return fn(url, model)
    try:
        with LOCK:
            return fn(durl, dmodel or model)
    except OSError as e:                      # (refused, unreachable, timed out, an HTTP error)
        failed(durl, e, log)
        return fn(url, model)
