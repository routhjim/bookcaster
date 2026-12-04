"""12-04: the Baker Street study's small things were black boxes and lay on the floor: the plan's lamp and clock
stood as iron boxes, the spec's papers and books lay on the floor before the desk the drawing had them on, the
books of the plan's bookshelf took the place of the books on the desk, the desk chair stood inside the desk and the
second bookcase was a bare board. Run: python tools/tests/test_world_things_on_1204.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "", "places", "scenes"):
    sys.path.insert(0, str(A / sub))
import place_build as PB  # noqa: E402
import place_layout as L  # noqa: E402

plan = {"stage_m": [8, 6.5, 3.2], "spots": {"p1": {"at": [0, -1.0]}, "p2": {"at": [0, -1.6]}, "p5": {"at": [0.2, -1.0]}},
        "parts": [{"kind": "room", "name": "study_shell", "at": [0, 0, 0], "size_m": [8, 6.5, 3.2]},
                  {"kind": "table", "name": "writing_desk", "at": [0.0, -1.8, 0], "size_m": [1.5, 0.8, 0.75]},
                  {"kind": "block", "name": "chair", "at": [0.0, -1.6, 0], "size_m": [0.5, 0.5, 0.9]},
                  {"kind": "block", "name": "bookshelf_west", "at": [-3.8, 2.5, 0], "size_m": [0.4, 2.0, 2.0]},
                  {"kind": "block", "name": "bookshelf_east", "at": [3.8, 2.5, 0], "size_m": [0.4, 2.0, 2.0],
                   "material": "planks"},
                  {"kind": "block", "name": "books_west", "at": [-3.6, 2.5, 0.5], "size_m": [0.2, 1.8, 1.5]},
                  {"kind": "block", "name": "mantelpiece", "at": [0, 3.0, 1.2], "size_m": [1.4, 0.7, 0.1]},
                  {"kind": "block", "name": "clock", "at": [0, 3.0, 1.3], "size_m": [0.3, 0.1, 0.3]},
                  {"kind": "block", "name": "lamp", "at": [0.77, -1.54, 0.75], "size_m": [0.2, 0.2, 0.4],
                   "material": "iron"}]}
sp = {"pieces": [{"id": "p1", "kind": "writing_desk"}, {"id": "p2", "kind": "desk_chair"},
                 {"id": "p3", "kind": "clock"}, {"id": "p5", "kind": "books"}, {"id": "p6", "kind": "bookcase"}]}

m = PB.same_things(sp, plan)
names = [p["name"] for p in m["parts"]]
# the books inside the bookshelf are the bookcase's: gone, and not taken for the books on the desk
assert "books_west" not in names, names
assert m["spots"]["p5"] == {"at": [0.2, -1.0]}, m["spots"]["p5"]
# the clock on the mantel is the spec's clock, at the mantel's height; the mantel stays a solid
assert m["spots"]["p3"]["z"] == 1.3 and "clock" not in names and "mantelpiece" in names
# the chair drawn inside the desk is drawn out to the desk's nearer long side, facing it
assert m["spots"]["p2"]["at"] == [0.0, -1.1] and m["spots"]["p2"]["facing"] == [0.0, -1.0], m["spots"]["p2"]
# a seat clear of the desk stays where it is
far = PB.seats_out({"pieces": [{"id": "s", "kind": "chair"}]}, {"s": {"at": [2.0, 2.0]}},
                   {"t": {"name": "desk", "at": [0, 0, 0], "size_m": [1.5, 0.8, 0.75]}})
assert far["s"] == {"at": [2.0, 2.0]}

# the plan's leftover lamp on the desk is a lamp piece at its height (its box gone); the thin long bookshelf
# against the east wall is a bookcase facing the room, not a board; the mantel stays a solid
props, rest = PB.world_props({"period_words": ""}, m, records=[])
by = {p["kind"]: p for p in props}
assert by["lamp"]["at_z"] == 0.75 and by["lamp"]["at_xy"] == [0.77, -1.54], by.get("lamp")
assert by["bookcase"]["at_xy"] == [3.8, 2.5] and by["bookcase"]["facing_xy"] == [-1.0, 0.0], by.get("bookcase")
assert by["bookcase"]["_seen_size_m"] == [2.0, 0.4, 2.0], by["bookcase"]          # (its own way round)
left = [p["name"] for p in rest["parts"]]
assert "lamp" not in left and "bookshelf_east" not in left and "mantelpiece" in left, left


# the layout: a small thing at a spot stands on the placed surface there; one with a plan height and nothing
# under it of that height stands at that height on the world's solid
class Ctx:
    def __init__(s, pieces):
        s.pieces = {p["id"]: p for p in pieces}
        s.names = {p["id"]: p["id"] for p in pieces}

    def size(s, pid):
        return {"desk": [1.5, 0.8, 0.76], "fire": [1.2, 0.6, 0.9]}.get(pid, [0.3, 0.2, 0.05])

    def rule(s, pid):
        return {}


desk = {"id": "desk", "name": "desk", "kind": "writing_desk", "c": (0.0, -1.8), "rect": (-0.75, -2.2, 0.75, -1.4),
        "size_m": [1.5, 0.8, 0.76], "flat": False, "seat": False, "facing": (0.0, 1.0)}
fire = {"id": "fire", "name": "fire", "kind": "work_piece", "c": (0.0, 3.0), "rect": (-0.6, 2.7, 0.6, 3.3),
        "size_m": [1.2, 0.6, 0.9], "flat": False, "seat": False, "facing": (0.0, -1.0)}
L.zones_of = lambda *a, **k: []                                     # (no clear floor asked in this check)
ctx = Ctx([{"id": "papers", "kind": "papers", "at_xy": [-0.2, -1.0]},
           {"id": "clock", "kind": "clock", "at_xy": [0.0, 3.0], "at_z": 1.3},
           {"id": "far", "kind": "papers", "at_xy": [3.0, 3.0]}])
on = L.pinned_on(ctx, "papers", (-0.2, -1.0), {"desk": desk, "fire": fire})
assert on["on"] == "desk" and abs(on["on_z_m"] - 0.76) < 1e-6, on
assert -2.2 < on["c"][1] < -1.4 and -0.75 < on["c"][0] < 0.75, on["c"]      # (inside the desk's top)
ck = L.pinned_on(ctx, "clock", (0.0, 3.0), {"desk": desk, "fire": fire})
assert ck["on"] == "world" and ck["on_z_m"] == 1.3, ck                       # (not on the low fireplace model)
assert L.pinned_on(ctx, "far", (3.0, 3.0), {"desk": desk}) is None           # (nothing under it: placed as usual)
# a second thing at the same spot stands beside the first on the desk, not through it
first = dict(on, rect=L.rect_at(on["c"], L.half_extents([0.3, 0.2, 0.05], (0.0, -1.0))))
again = L.pinned_on(ctx, "papers", (-0.2, -1.0), {"desk": desk, "fire": fire, "p0": first})
assert not L.overlap(L.rect_at(again["c"], L.half_extents([0.3, 0.2, 0.05], (0.0, -1.0))), first["rect"]), again["c"]
print("ok")

# a room seen through its open (south) side: its free-standing things move back together, the floor before the
# cameras clear for FRONT_CLEAR_M; what stands against a wall, and what is raised on a wall thing, stays
fr = PB.front_clear({"parts": [{"kind": "room", "name": "r", "at": [0, 0, 0], "size_m": [8, 6.5, 3.2]},
                               {"kind": "block", "name": "fireplace", "at": [0, 3.0, 0], "size_m": [1.2, 0.6, 1.2]},
                               {"kind": "block", "name": "rug", "at": [0, -0.5, 0.0], "size_m": [1.8, 1.8, 0.02]},
                               {"kind": "block", "name": "lamp", "at": [0.77, -1.54, 0.75], "size_m": [0.2, 0.2, 0.4]}],
                     "spots": {"p1": {"at": [0.0, -1.8], "size_m": [1.5, 0.8]}, "p6": {"at": [-3.8, 2.5]},
                               "p3": {"at": [0.0, 3.0], "z": 1.3}}})
d1 = fr["spots"]["p1"]["at"][1] - 0.4 - (-3.25)
assert abs(d1 - PB.FRONT_CLEAR_M) < 1e-6, fr["spots"]["p1"]
assert fr["spots"]["p6"]["at"] == [-3.8, 2.5] and fr["spots"]["p3"]["at"] == [0.0, 3.0]
by = {p["name"]: p for p in fr["parts"]}
assert by["fireplace"]["at"] == [0, 3.0, 0] and abs(by["rug"]["at"][1] - (-0.5 + 0.55)) < 1e-6, by["rug"]
assert abs(by["lamp"]["at"][1] - (-1.54 + 0.55)) < 1e-6, by["lamp"]          # (it stands on the desk: it moves)
# already clear: nothing moves
same = {"parts": [{"kind": "room", "name": "r", "at": [0, 0, 0], "size_m": [8, 6.5, 3.2]}],
        "spots": {"p1": {"at": [0.0, 0.0]}}}
assert PB.front_clear(same) == same
print("ok front")
# a plan part's size is the piece's own way round: a bookcase facing along x is 2 m wide, 0.4 deep
assert PB.own_frame([0.4, 2.0, 2.0], [1, 0]) == [2.0, 0.4, 2.0]
assert PB.own_frame([1.5, 0.8, 0.75], [0, 1]) == [1.5, 0.8, 0.75] and PB.own_frame([1, 2, 3], None) == [1, 2, 3]
print("ok frame")
# a raised thing with a plan height stands on a host up to 0.6 m taller than that (a mantel clock on its fireplace)
tallfire = dict(fire, size_m=[2.4, 0.9, 1.6])
ck2 = L.pinned_on(ctx, "clock", (0.0, 3.0), {"fire": tallfire})
assert ck2["on"] == "fire" and abs(ck2["on_z_m"] - 1.6) < 1e-6, ck2
# a plain solid the plan stands on a part made a piece goes with it (the plan's mantel shelf in the fireplace)
pp = {"stage_m": [5, 4, 3], "parts": [{"kind": "room", "name": "r", "at": [0, 0, 0], "size_m": [5, 4, 3]},
                                      {"kind": "block", "name": "fireplace", "at": [0, 1.7, 0], "size_m": [1.2, 0.6, 1.2]},
                                      {"kind": "block", "name": "mantelpiece", "at": [0, 1.7, 1.2], "size_m": [1.4, 0.7, 0.1]}]}
pr0, _ = PB.world_props({"period_words": ""}, pp, records=[])
fw_ = next(p for p in pr0 if "fireplace" in p["look"])
ready_ = [{"asset_id": PB.P.generation_request(fw_, PB.P.kinds())["asset_id"]}]
pr_, rest_ = PB.world_props({"period_words": ""}, pp, records=ready_)
names_ = [p["name"] for p in rest_["parts"]]
assert "fireplace" not in names_ and "mantelpiece" not in names_, names_   # (the made fireplace has its mantel)
print("ok mantel")
# a second thing of a kind the place already has is made as that one is: the same look, the same picture
tw_plan = {"stage_m": [5, 4, 3], "spots": {"p6": {"at": [-1.5, 1.7]}},
           "parts": [{"kind": "room", "name": "r", "at": [0, 0, 0], "size_m": [5, 4, 3]},
                     {"kind": "block", "name": "bookshelf_west", "at": [-1.5, 1.7, 0], "size_m": [1.2, 0.4, 2.0]},
                     {"kind": "block", "name": "bookshelf_east", "at": [1.5, 1.7, 0], "size_m": [1.2, 0.4, 2.0]},
                     {"kind": "block", "name": "side_table", "at": [1.0, -0.5, 0], "size_m": [0.6, 0.6, 0.7]}]}
tw_sp = {"period_words": "", "pieces": [{"id": "p6", "kind": "bookcase", "look": "glazed oak bookcase",
                                         "source": "/x/p6.png"}]}
w_ = PB.with_world(tw_sp, tw_plan)
bk = [p for p in w_["pieces"] if p["kind"] == "bookcase"]
assert len(bk) == 2 and bk[0]["look"] == bk[1]["look"] == "glazed oak bookcase", bk
assert all(p.get("source") == "/x/p6.png" for p in bk), bk
assert any(p["kind"] == "table" for p in w_["pieces"]), [p["kind"] for p in w_["pieces"]]   # (a known kind: itself)
print("ok twins")
# a work piece host is as tall as its own model (it has no kind's height): the clock on a 1.74 m fireplace
fire_wp = dict(fire, kind="work_piece", size_m=[2.1, 1.27, 1.74], rect=(-1.05, 2.13, 1.05, 3.4))
ck3 = L.pinned_on(ctx, "clock", (0.0, 2.87), {"fire": fire_wp})
assert ck3["on"] == "fire" and abs(ck3["on_z_m"] - 1.74) < 1e-6, ck3
print("ok work host")
# a plan part is a piece's thing by its head word, less words of place, or one of its kind's names
T_ = PB._thing_words
assert PB.same_head(T_("back bunk lower"), T_("bed"), "bed") and not PB.same_head(T_("blanket on back bunk"), T_("bed"), "bed")
assert not PB.same_head(T_("table bracket"), T_("table"), "table") and PB.same_head(T_("bookshelf_west"), T_("bookcase"), "bookcase")
print("ok same head")
