"""A job whose desktop model does not answer says so as a problem of the job, at its start (12-27)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tts_reader import animate, bookcaster as B     # noqa: E402

fails, said = [], []
B.degrade = lambda book, text: said.append(text)


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name, why if not ok else "")
    if not ok:
        fails.append(name)


B.DIRECTOR_URL = "http://desk:18100/v1/chat/completions"
animate.desktop_answers = lambda: False
check("down: said as a problem, with where it is", B.desktop_down(Path("/b")) is True and len(said) == 1
      and "http://desk:18100" in said[0] and "does not answer" in said[0], said)
said.clear()
animate.desktop_answers = lambda: True
check("up: nothing said", B.desktop_down(Path("/b")) is False and not said, said)
B.DIRECTOR_URL = ""
animate.desktop_answers = lambda: False
check("no desktop set: nothing said", B.desktop_down(Path("/b")) is False and not said, said)
sys.exit(print("all passed") if not fails else f"{len(fails)} failed")
