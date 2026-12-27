"""The box's model thinks before it answers, and its thinking is counted in a request's limit: a long answer came back
cut off in the middle, was kept, and a room's set was never built (12-27). The answer's room is the caller's limit;
a cut answer is not kept; a kept answer that does not read is asked again; a place with no plan stops at its plan."""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "assets" / "scenes"))
import llm_switch as S          # noqa: E402
import place_spec as P          # noqa: E402

fails = []


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name, why if not ok else "")
    if not ok:
        fails.append(name)


# the engine's own rule (serve/server.py lowered_think_budget, with an answer reserve): what is left for the answer
def answer_room(limit: int, budget: int) -> int:
    reserve = min(max(limit // 4, 512), 8192)
    b = max(1, min(budget, limit - reserve - 1))
    grace = max(0, min(512, (limit - b - 1) // 2))
    return limit - b - grace - 1


for asked in (40, 60, 600, 1200, 2500, 5000, 9000):
    check(f"an answer of {asked} tokens has its room", answer_room(S.nano_room(asked), S.NANO_THINK) >= asked,
          str(answer_room(S.nano_room(asked), S.NANO_THINK)))
check("the engine is told the budget", S.Nano().config(None).get("thinking_budget") == S.NANO_THINK)


class R:
    def __init__(self, txt, why):
        self.b = json.dumps({"choices": [{"message": {"content": txt}, "finish_reason": why}]}).encode()

    def read(self):
        return self.b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


with tempfile.TemporaryDirectory() as td:
    c = Path(td)
    said = []
    P.urlopen = lambda req, timeout=0: (said.append(1), R('{"room": "a', "length"))[1]
    check("a cut answer does not read", P.ask_read("http://x/", "the place", c) is None)
    check("a cut answer is not kept", not P._kept("the place", c).exists())
    P.urlopen = lambda req, timeout=0: (said.append(1), R('{"room": "a room"}', "stop"))[1]
    check("asked again, it reads", P.ask_read("http://x/", "the place", c) == {"room": "a room"})
    n = len(said)
    check("a whole answer is kept", P.ask_read("http://x/", "the place", c) == {"room": "a room"} and len(said) == n)
    # a cut answer an earlier run kept: asked again, once
    P._kept("an old one", c).write_text('{"room": "cut of')
    check("a kept cut answer is asked again", P.ask_read("http://x/", "an old one", c) == {"room": "a room"})
    P.urlopen = lambda req, timeout=0: (said.append(1), R("yes", "stop"))[1]
    check("a one-word answer is kept as before", P.ask("http://x/", "is it", c) == "yes" and P._kept("is it", c).exists())

sys.exit(print("all passed") if not fails else f"{len(fails)} failed")
