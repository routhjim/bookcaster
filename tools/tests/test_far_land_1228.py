"""12-28, Acts 3's temple court: the far right of its drawing stands behind the temple, was read "paving, level" and
built as level ground to the horizon; keys looking that way were painted with the sea. And a broad tree stood as a
ball on a post. Synthetic, no model, no book."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for d in ("tools", "tools/assets", "tools/assets/scenes", "tools/assets/sets"):
    sys.path.insert(0, str(ROOT / d))
import world_land as WL  # noqa: E402
import world_parts as WPA  # noqa: E402


def cell(row, col, cover, lies, thick="thick", also="nothing"):
    return {"row": row, "col": col, "cover": cover, "thick": thick, "lies": lies, "also": also}


land = [cell("far", "left", "bare earth", "low hills"), cell("far", "centre", "dry grass", "high hills"),
        cell("far", "right", "paving", "level", "none")]
land += [cell(r, c, "paving", "level") for r in ("middle", "near") for c in WL.COLS]
by = {(c["row"], c["col"]): c for c in land}
got = WL.far_seen(by)
assert got[("far", "right")]["lies"] == "high hills" and got[("far", "right")]["_from"] == "centre", got[("far", "right")]
assert got[("far", "left")] == by[("far", "left")] and got[("middle", "right")]["cover"] == "paving"
print("PASS a far part read as a made floor takes the land of the nearest far part that is land")

plan = {"schema": "world/1", "name": "court", "stage_m": [14, 14, 8], "ground": [{"material": "stone"}],
        "materials": {}, "parts": []}
cols = {(r, c): "#806040" for r in WL.ROWS for c in WL.COLS}
cols[("far", "right")] = "#ddd0b0"
out = WL.lay(plan, {"land": land, "ground": "stone, grey"}, cols=cols)
rises = [p for p in out["parts"] if p["kind"] == "rise"]
right = [p for p in rises if "far_right" in p["name"]]
assert len(right) >= 4, [p["name"] for p in rises]           # (before and behind)
assert all(out["materials"][p["material"]]["color"] == out["materials"][
    next(q for q in rises if "far_centre" in q["name"])["material"]]["color"] for p in right)
assert cols[("far", "right")] == "#ddd0b0"                   # (the caller's colours are not written over)
print("PASS ... and is built with its rises and its colour, before and behind")

sea = [cell("far", c, "water", "level") for c in WL.COLS] + [cell(r, c, "paving", "level") for r in ("middle", "near")
                                                              for c in WL.COLS]
by = {(c["row"], c["col"]): c for c in sea}
assert WL.far_seen(by) == by
town = {(c["row"], c["col"]): c for c in [cell(r, c, "paving", "level") for r in WL.ROWS for c in WL.COLS]}
assert WL.far_seen(town) == town
print("PASS a far part that is land or water, and a place paved all round, are left as read")


class O:
    def __init__(self):
        self.structure, self.solids = [], []

    def pole(self, name, a, b, d, mat):
        self.structure.append({"kind": "pole", "name": name, "a": a, "b": b})

    def ball(self, name, c, d, mat, size=None, up=None):
        self.structure.append({"kind": "ball", "name": name, "center": c, "d": d, "size": size or [d, d, d]})


o = O()
WPA._tree(o, "olive", [0.0, 0.0, 0.0], 6.0, "broad", WPA._rnd("olive"))
balls = [s for s in o.structure if s["kind"] == "ball"]
xs = [b["center"][0] + sx * b["size"][0] / 2 for b in balls for sx in (-1, 1)]
zs = [b["center"][2] + sz * b["size"][2] / 2 for b in balls for sz in (-1, 1)]
wide, high = max(xs) - min(xs), max(zs) - min(zs)
assert len(balls) >= 5 and wide > 1.3 * high, (len(balls), wide, high)
assert max(zs) <= 6.0 + 0.3 and min(zs) > 6.0 * 0.4, (min(zs), max(zs))
assert sum(1 for s in o.structure if s["kind"] == "pole" and s["name"].endswith("_limb")) >= 4
assert len(o.solids) == 1
print("PASS a broad tree's crown is wider than high, of masses on limbs, no ball on a post")
print("all passed")
