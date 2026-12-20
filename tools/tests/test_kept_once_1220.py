"""12-20: a ship's deck stood after five plans with 28 pieces, 18 of them carried from the plans before - three
masts, three tables, eight benches - because "the new spec has not got it" was read off the look's words and every
asking words its looks anew. Its layout was then searched for 97 minutes at one step and 37 at the next. A piece is
carried only when the new spec has nothing of its sort, and one room is searched once. CPU only.
    ~/tts_reader/.venv/bin/python3 tools/tests/test_kept_once_1220.py"""
import copy, sys, tempfile
from pathlib import Path
T = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T / "assets")); sys.path.insert(0, str(T / "assets" / "sets"))
import story_keys as SK
import place_layout as L
fails = []
def check(name, ok, got=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got {got}"))
    ok or fails.append(name)

P = lambda i, kind, look, **k: dict({"id": i, "kind": kind, "look": look, "phrases": []}, **k)
check("a landmark worded as a table is a table", L.same_sort(
    P("a", "landmark", "Wooden table with a flat top, set on the deck"), P("b", "table", "A sturdy table of dark oak")))
check("a mast 'rising from the deck' is the mast", L.same_sort(
    P("a", "landmark", "A tall wooden mast rising from the deck"), P("b", "work_piece", "Mast of seasoned oak")))
check("a set of doors is no set of shelves", L.same_sort(
    P("a", "landmark", "A set of wooden doors set in the wall"), P("b", "work_piece", "A set of doors, a pair")) and
    not L.same_sort(P("a", "landmark", "A set of doors"), P("b", "landmark", "A set of shelves")))
check("a bench is no table; a pen is no gate", not L.same_sort(P("a", "bench", "x"), P("b", "table", "y")) and
      not L.same_sort(P("a", "landmark", "Animal pen"), P("b", "landmark", "wooden gate")))

before = {"period_words": "1850", "_prompt_sha": "s2", "pieces": [
    P("p1", "landmark", "Tall wooden mast with rope rigging"), P("p2", "landmark", "Wooden table with a flat top"),
    P("p3", "bench", "Wooden bench with a flat seat"), P("p4", "bench", "Wooden bench with a back rest"),
    P("p5", "table", "A sturdy wooden table of dark oak", _kept=True),
    P("p6", "bench", "Long bench of tarred planks", _kept=True), P("p7", "bench", "Long bench of tarred planks", _kept=True),
    P("p8", "work_piece", "Mast of seasoned oak rising vertically", _kept=True),
    P("p9", "landmark", "A set of wooden doors set in the after structure", _kept=True),
    P("p10", "work_piece", "A set of doors, a pair of wooden doors in a frame", _kept=True),
    P("p11", "landmark", "Stone well with a wooden cover", _kept=True, _kept_of="s0"),
    P("p12", "landmark", "A stone well", _kept=True, _kept_of="s1")]}
new = {"period_words": "1850", "pieces": [
    P("p1", "landmark", "A mast of dark pine with rigging"), P("p2", "table", "Plain deck table"),
    P("p3", "bench", "A bench along the rail")]}
got = SK.keep_pieces(before, new)
looks = [p["look"] for p in new["pieces"][3:]]
check("the new spec's mast, table and bench: none of the old ones beside them",
      not any(w in " ".join(looks).lower() for w in ("mast", "table", "bench")), looks)
check("the doors of two askings are one set of doors; the well of two askings is one well",
      sum("doors" in x for x in looks) == 1 and sum("well" in x for x in looks) == 1 and len(got) == 2, looks)
check("a carried piece says which asking it is of", all(p.get("_kept_of") for p in new["pieces"][3:]), new["pieces"][3:])

b2 = {"period_words": "4 BC", "_prompt_sha": "a", "pieces": [P("p1", "bench", "Low bench"), P("p2", "bench", "Low bench")]}
n2 = {"period_words": "4 BC", "pieces": [P("p1", "landmark", "far village on the horizon", longest_m=80)]}
SK.keep_pieces(b2, n2)
n3 = {"period_words": "4 BC", "pieces": [P("p1", "landmark", "far village on the horizon", longest_m=80)]}
SK.keep_pieces(n2, n3)
check("two benches of one asking stay two, plan after plan", sum(p["kind"] == "bench" for p in n3["pieces"]) == 2,
      n3["pieces"])

# a thing of a kind that holds any thing has the name its look begins with, ended where the look describes it
N = lambda look: L.own_name({"kind": "landmark", "look": look})
check("the mast is named, not 'the landmark'", N("Tall wooden mast with rope rigging and blocks, standing upright")
      == "tall wooden mast" and N("Storage shed of rough split-plank timber walls") == "storage shed", N("x"))
check("a measure of things is named with them", N("A set of wooden doors set in the ship's after structure, dark")
      == "set of wooden doors", N("A set of wooden doors set in the ship's after structure, dark"))
check("a short name is as it was", N("Animal pen, of rough poles") == "animal pen" and N("Bell post: tall") == "bell post")

calls = []
real = L.solve_recover
L.solve_recover = lambda *a, **k: calls.append(1) or {"ok": True, "n": len(calls)}
try:
    with tempfile.TemporaryDirectory() as td:
        memo = Path(td) / "set" / "layout_memo.pkl"
        spec = {"kind": "outdoors", "pieces": [P("p1", "bench", "a bench")]}
        a = L.solve_once(spec, {}, {"x": 1}, memo)
        b = L.solve_once(copy.deepcopy(spec), {}, {"x": 1}, memo)
        c = L.solve_once(dict(spec, size="large"), {}, {"x": 1}, memo)
        check("the same room is searched once; another room is searched", len(calls) == 2 and a == b and c["n"] == 2,
              (calls, a, b, c))
finally:
    L.solve_recover = real
sys.exit(1 if fails else 0)
