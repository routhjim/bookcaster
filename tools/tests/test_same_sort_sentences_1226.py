"""12-25: the pieces a place carries from plan to plan had looks written as sentences, their names read as
"vertically" and "built", and none matched the new plan's own mast or cabin: a deck stood with four masts and three
cabins. The same sort of thing is also one whose plain name is among what the other's look says of it. CPU only.
    ~/tts_reader/.venv/bin/python3 tools/tests/test_same_sort_sentences_1226.py"""
import sys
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
mast = P("p2", "landmark", "tall mast, wooden spar rising from the deck with rigging, weathered brown wood")
ship = P("p16", "landmark", "A tall wooden mast rising vertically through the deck, with rigging and lines running "
                             "to the yardarms above; weathered grey-brown timber")
fore = P("p14", "landmark", "A shorter wooden mast standing forward of the mainmast on the deck, weathered")
cabin = P("p1", "landmark", "small wooden cabin, low wooden structure with a door, weathered brown wood")
cabin2 = P("p9", "landmark", "A small wooden cabin structure built on deck, planked and tarred dark brown")
cabin3 = P("p12", "landmark", "A small wooden cabin structure at the back left of the deck, built of dark planks")
coil = P("p5", "work_piece", "rope coil, coiled rope made of twisted natural fibre")
ropes = P("p7", "landmark", "coiled ropes, coils of rope lying on the deck, natural fibre rope")
capstan = P("p11", "landmark", "A capstan set into the deck planks, a vertical drum of dark oak")
lantern = P("p13", "landmark", "A lantern of brass and glass hanging from a hook on the rigging above the deck")
rail = P("p6", "landmark", "rail and bulwark, wooden ship rail and bulwark around the deck edge")

check("a mast told as a sentence is the plan's mast", L.same_sort(mast, ship) and L.same_sort(ship, mast))
check("and the shorter one standing forward of it", L.same_sort(mast, fore))
check("a cabin structure built on deck is the cabin", L.same_sort(cabin, cabin2) and L.same_sort(cabin3, cabin))
check("coiled ropes are the rope coil", L.same_sort(coil, ropes))
check("a capstan set into the deck is no mast, cabin or rail", not L.same_sort(capstan, mast)
      and not L.same_sort(capstan, cabin) and not L.same_sort(capstan, rail))
check("a lantern hanging above the deck is none of them", not any(L.same_sort(lantern, x) for x in (mast, cabin, coil, rail)))
check("what a sentence goes on to name is not what it is", not L.same_sort(
    P("a", "landmark", "deck"), ship) and not L.same_sort(P("a", "landmark", "wooden hook"), lantern))
check("a sentence's own last word is not taken for a name another look holds", not L.same_sort(
    cabin2, P("b", "landmark", "built stone wall, of rough blocks")) and not L.same_sort(
    P("b", "landmark", "stone wall, built of rough blocks"), cabin2))
check("a piece of a kind of its own is that kind only", not L.same_sort(P("a", "bench", "x"), ship)
      and L.same_sort(P("a", "table", "x"), P("b", "landmark", "Wooden table with a flat top")))
check("said_of: up to where the look leads on", L.said_of(cabin2) == {"a", "small", "wooden", "cabin", "structure", "built"},
      L.said_of(cabin2))
check("a bare name is plain, a sentence is not", L.named_plainly(mast) and not L.named_plainly(ship)
      and L.named_plainly(dict(ship, called="tall mast")))

before = {"period_words": "1820", "_prompt_sha": "s3", "pieces": [
    dict(mast), dict(cabin), dict(coil), dict(rail),
    dict(ropes, _kept=True, _kept_of="s0"), dict(cabin2, _kept=True, _kept_of="s1"), dict(capstan, _kept=True, _kept_of="s2"),
    dict(cabin3, _kept=True, _kept_of="s2"), dict(lantern, _kept=True, _kept_of="s2"),
    dict(fore, _kept=True, _kept_of="s2"), dict(ship, _kept=True, _kept_of="s2")]}
new = {"period_words": "1820", "pieces": [dict(mast), dict(cabin), dict(coil), dict(rail)]}
got = SK.keep_pieces(before, new)
looks = [p["look"][:22] for p in new["pieces"]]
check("the deck carries only what the new plan has nothing of", len(new["pieces"]) == 6 and len(got) == 2
      and any("capstan" in x for x in got) and any("lantern" in x for x in got), (got, looks))
check("one mast, one cabin", sum("mast" in p["look"] for p in new["pieces"]) == 1
      and sum("cabin" in p["look"] for p in new["pieces"]) == 1, looks)

print(f"{len(fails)} FAIL" if fails else "all passed")
sys.exit(1 if fails else 0)
