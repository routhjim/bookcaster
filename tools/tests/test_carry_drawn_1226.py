"""A place carries from plan to plan only what its drawing shows. (12-26: the shepherds' fields kept a
"straw-strewn ground patch" some earlier plan had named, shaped as a tower 4 m high at the front of its stage; the
stable a skin bag, a bucket, a barrel, brooms and two cups no plan names and its drawing does not have.)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "sets"))
sys.path.insert(0, str(HERE / "scenes"))
import story_keys as SK     # noqa: E402
import place_layout as PL   # noqa: E402

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def P(i, look, kind="work_piece", **kw):
    return {"id": f"p{i}", "kind": kind, "look": look, "phrases": [], **kw}


FIELDS = ["fire pit", "campfire", "wooden bench", "stone wall", "wooden gate", "wooden cart", "bundled straw",
          "stone building", "stone pot", "wooden post", "banner pole"]
STABLE = ["Wooden bench", "Lit oil lamp on bench", "Wooden stool", "Hanging cloth", "Coiled rope",
          "Wooden manger trough", "Metal barred gate", "Terracotta amphora", "Hanging oil lamps", "Open doorway"]

patch = P(1, "straw-strewn ground patch, dry pale straw scattered on earth, worn by feet", "landmark", longest_m=3.0)
check("a patch of ground is none of the drawing's things", PL.shown_as(patch, FIELDS) == "")
check("... though same_sort takes it for the drawing's straw (why shown_as is its own rule)",
      PL.same_sort(patch, {"look": "bundled straw", "kind": "work_piece"}))
check("a stool is the drawing's stool",
      PL.shown_as(P(2, "A simple three-legged wooden stool, unturned legs joined by stretchers"), STABLE) == "Wooden stool")
check("a look that is a sentence is read for the thing",
      PL.shown_as(P(3, "A tall wooden mast rising vertically through the deck, with rope rigging"), ["Wooden mast"]) == "Wooden mast")
check("nothing shown: nothing", PL.shown_as(patch, []) == "" and PL.shown_as(patch, None) == "")

before = {"period_words": "Roman Judea", "_prompt_sha": "aaa", "pieces": [
    P(1, "skin bag, a large pouch made of tanned hide"),
    P(2, "A simple three-legged wooden stool, unturned legs joined by stretchers"),
    P(3, "A bucket: a wooden pail staved and hooped"),
    P(4, "manger, a low wooden feeding trough", phrases=["in the manger"])]}


def asked():
    return {"period_words": "Roman Judea", "_prompt_sha": "bbb",
            "pieces": [P(1, "manger, a low wooden feeding trough filled with straw", phrases=["in the manger"])]}


sp = asked()
got = SK.keep_pieces(before, sp, STABLE)
looks = [p["look"] for p in sp["pieces"]]
check("the stool the drawing shows is carried", len(got) == 1 and any("stool" in x for x in looks))
check("the bag and the bucket it does not show are not", not any("bag" in x or "bucket" in x for x in looks))
check("the carried one is named by no phrase and marked", [p for p in sp["pieces"] if p.get("_kept")][0]["phrases"] == [])
sp = asked()
got = SK.keep_pieces(before, sp)
check("a place with no drawing yet carries as before", len(got) == 3)
sp = asked()
got = SK.keep_pieces(before, sp, [])
check("... an empty list of shown things too", len(got) == 3)
# carried once, a relic is dropped at the next asking
relic = {"period_words": "Roman Judea", "_prompt_sha": "ccc", "pieces": [
    P(1, "manger, a low wooden feeding trough"), dict(patch, id="p2", _kept=True, _kept_of="aaa")]}
sp = asked()
SK.keep_pieces(relic, sp, FIELDS)
check("a piece carried by an earlier asking is let go when the drawing does not show it",
      not any("patch" in p["look"] for p in sp["pieces"]))
sys.exit(0 if ok else 1)
