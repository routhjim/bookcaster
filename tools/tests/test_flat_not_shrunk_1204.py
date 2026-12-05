"""12-04: the study's rug was a model 3 cm across (scaled by its 2 cm height): a flat thing is sized by its
footprint, and a library record far smaller than the size it was made at is never placed but made again.
Run: python tools/tests/test_flat_not_shrunk_1204.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("places", "", "sets"):
    sys.path.insert(0, str(A / sub))
import pieces as P  # noqa: E402

rug = {"asset_id": "x", "size_m": [2.4, 1.6, 0.02], "dims_m": [0.026, 0.013, 0.02]}
assert P.shrunk(rug) and not P.shrunk(dict(rug, dims_m=[2.4, 1.6, 0.03])) and not P.shrunk({"size_m": [1, 1, 1]})

K = P.kinds()
piece = {"id": "p8", "kind": "rug", "look": "patterned wool rug", "source": "/x/p8.png"}
want = P.generation_request(piece, K)["asset_id"]
base = {"tags": [], "description": "rug", "look": "", "ok": True, "checks": False, "used_in_sets": [],
        "source": "generated", "placement": "floor"}
recs = [dict(base, asset_id=want, size_m=[2.4, 1.6, 0.02], dims_m=[0.026, 0.013, 0.02])]
r = P.resolve([piece], recs, K)["pieces"][0]
# the shrunk one is not placed: a new one is asked for, under another id
assert r["status"] == "generate" and r["request"]["asset_id"] != want, r
again = r["request"]["asset_id"]
# once remade (whole), the remade one serves
recs.append(dict(base, asset_id=again, size_m=[2.4, 1.6, 0.02], dims_m=[2.4, 1.6, 0.03], checks=True))
r2 = P.resolve([piece], recs, K)["pieces"][0]
assert r2["status"] == "library" and r2["asset_id"] == again, r2
# a whole one made from the picture serves as before
ok = [dict(base, asset_id=want, size_m=[2.4, 1.6, 0.02], dims_m=[2.3, 1.5, 0.02], checks=True)]
assert P.resolve([piece], ok, K)["pieces"][0]["asset_id"] == want
# and a shrunk record is no near match by words either
assert not P.lookup({"kind": "rug", "look": "rug"}, [dict(base, asset_id="r", size_m=[2.4, 1.6, 0.02],
                                                          dims_m=[0.03, 0.02, 0.02], tags=["rug"])], K, 0.0)
print("ok")
# the remake came out shrunk too: made a second time, under a third id
recs2 = [dict(base, asset_id=want, size_m=[2.4, 1.6, 0.02], dims_m=[0.026, 0.013, 0.02]),
         dict(base, asset_id=again, size_m=[2.4, 1.6, 0.02], dims_m=[0.024, 0.01, 0.02])]
r3 = P.resolve([piece], recs2, K)["pieces"][0]
assert r3["status"] == "generate" and r3["request"]["asset_id"] not in (want, again), r3
print("ok again")
# made at another height than it is wanted at now: made again at the wanted size, under another id
chair = {"id": "p2", "kind": "desk_chair", "look": "wooden chair", "source": "/x/p2.png", "_seen_size_m": [0.5, 0.5, 0.9]}
cw = P.generation_request(chair, K)
crecs = [dict(base, asset_id=cw["asset_id"], size_m=[0.62, 0.64, 1.115], dims_m=[0.73, 0.77, 1.115], checks=True)]
rc = P.resolve([chair], crecs, K)["pieces"][0]
assert rc["status"] == "generate" and rc["request"]["asset_id"] != cw["asset_id"], rc
assert abs(rc["request"]["size_m"][2] - 0.9) < 1e-6
# within the bounds: the made one serves
crecs[0]["dims_m"] = [0.5, 0.5, 0.95]
assert P.resolve([chair], crecs, K)["pieces"][0]["asset_id"] == cw["asset_id"]
print("ok size")
# a near match by words made far taller than wanted is no match
arm = {"id": "p7", "kind": "armchair", "look": "upholstered armchair", "_seen_size_m": [0.8, 0.8, 0.9]}
tall = dict(base, asset_id="armchair_x", tags=["armchair"], description="armchair: upholstered armchair",
            size_m=[1.37, 1.37, 1.16], dims_m=[0.78, 0.83, 1.16], checks=True)
assert not P.lookup(arm, [tall], K, 0.0)
assert P.lookup(arm, [dict(tall, dims_m=[0.8, 0.8, 0.95])], K, 0.0)
print("ok near size")
# a thing shaped from a place's drawn cut serves its own piece only, never another piece's near match by words
import tempfile as _t
_lib = Path(_t.mkdtemp())
(_lib / "_refs" / "writing_desk_gen_abc_01").mkdir(parents=True)
(_lib / "_refs" / "writing_desk_gen_abc_01" / "source_1_p1.png").write_bytes(b"x")
assert P.from_cut(_lib, "writing_desk_gen_abc_01_tr") and not P.from_cut(_lib, "writing_desk_gen_xyz_01_tr")
dk = dict(base, asset_id="writing_desk_gen_abc_01_tr", tags=["writing_desk"], description="writing desk: dark wood",
          size_m=[1.5, 0.8, 0.75], dims_m=[1.5, 0.8, 0.75], checks=True)
want_desk = {"id": "p1", "kind": "writing_desk", "look": "dark wood writing desk", "_seen_size_m": [1.5, 0.8, 0.75]}
assert P.lookup(want_desk, [dict(dk, from_cut=False)], K, 0.0)
assert not P.lookup(want_desk, [dict(dk, from_cut=True)], K, 0.0)
print("ok cut-made")
# a library desk of the right height but a third narrower than wanted is no match
narrow = dict(dk, asset_id="desk_x", from_cut=False, dims_m=[1.01, 0.62, 0.9], size_m=[1.4, 0.75, 0.9])
assert P.off_size(narrow, [1.5, 0.8, 0.75], 0.25) and not P.off_size(dict(narrow, dims_m=[1.45, 0.8, 0.78]), [1.5, 0.8, 0.75], 0.25)
print("ok footprint")
# a thing known by its longest side, made at another length: made again at the length wanted
fire = {"id": "w1", "kind": "work_piece", "look": "fireplace, of stone", "source": "/x/w1.png", "longest_m": 2.7}
fw = P.generation_request(fire, K)["asset_id"]
frs = [dict(base, asset_id=fw, size_m=[1.2, 1.2, 1.2], dims_m=[1.18, 0.64, 1.2], checks=True)]
rf = P.resolve([fire], frs, K)["pieces"][0]
assert rf["status"] == "generate" and rf["request"]["asset_id"] != fw, rf
frs[0]["dims_m"] = [2.65, 0.7, 1.6]
assert P.resolve([fire], frs, K)["pieces"][0]["asset_id"] == fw
print("ok longest")
# a thing of the picture measured every way is made at that box: to its height, stretched to its width
fm = dict(fire, _seen_size_m=[2.7, 1.2, 1.6], kind="work_piece")
rq = P.generation_request(fm, K)
sp_ = next(st for st in rq["plan"]["steps"] if st["step"] == "spec")["spec"]
assert sp_.get("fit_box") and "longest_m" not in sp_ and sp_["size_m"] == [2.7, 1.2, 1.6], sp_
print("ok box")
# a piece made from its drawing's words takes no near match of words: made as said
ow = {"id": "p7", "kind": "armchair", "look": "armchair, dark brown and patterned", "_own_words": True}
grey = dict(base, asset_id="armchair_grey", tags=["armchair"], description="armchair: armchair", size_m=[0.85, 0.85, 1.0],
            dims_m=[0.85, 0.85, 1.0], checks=True)
ro = P.resolve([ow], [grey], K)["pieces"][0]
assert ro["status"] == "generate", ro
assert P._srgb_lab((255, 255, 255))[0] > 99 and abs(P._srgb_lab((128, 128, 128))[1]) < 1
print("ok own words")
# a thing its drawing describes is made in the colour its words name (tinted), under its own id
tw_ = {"id": "p6", "kind": "bookcase", "look": "tall bookcase, wood, dark brown", "_own_words": True}
rq_ = P.generation_request(tw_, K)
sp2 = next(st for st in rq_["plan"]["steps"] if st["step"] == "spec")["spec"]
assert sp2["tint_rgb"] == P._lab_srgb(P.shade_of_words("dark brown")) and rq_["asset_id"] != P.generation_request(
    dict(tw_, _own_words=False), K)["asset_id"]
assert "tint_rgb" not in next(st for st in P.generation_request(dict(tw_, _own_words=False), K)["plan"]["steps"]
                              if st["step"] == "spec")["spec"]
print("ok tint")
# 12-04: a piece matched by words (no picture of its own) whose made model is under the bar once measured small: the
# set (made_serves) is built with the one made for exactly that request, not without it
lamp = {"id": "p5", "kind": "lamp", "look": "small amber-glowing wall fixture of dark metal"}
lid = P.generation_request(lamp, K)["asset_id"]
lrec = [dict(base, asset_id=lid, size_m=[0.2, 0.2, 0.5], dims_m=[0.2, 0.2, 0.5], checks=True, placement="surface",
             description="lamp: a thing of no match", tags=[])]
assert P.resolve([lamp], [], K, made_serves=True)["pieces"][0]["status"] == "generate"      # (none made: asked for)
r4 = P.resolve([lamp], lrec, K, made_serves=True)["pieces"][0]
assert r4["status"] == "library" and r4["asset_id"] == lid, r4
print("ok made for its words serves")
