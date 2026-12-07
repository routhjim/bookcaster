"""12-04: the study's desk was cut from its sheet with its chair, candlestick and books inside the cut, and shaped
from it as one thing: the group fitted into a desk's box, the desk itself at two thirds of its size, its top at a
chair seat's height. A cut with another of the place's things inside it is not used: the piece is drawn from its
words. Run: python tools/tests/test_sheet_cut_alone_1204.py"""
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", ""):
    sys.path.insert(0, str(A / sub))
import concept as CO  # noqa: E402
from PIL import Image  # noqa: E402

d = Path(tempfile.mkdtemp())
pic = d / "sheet.png"
Image.new("RGB", (1000, 600), (120, 100, 80)).save(pic)
spec = {"pieces": [{"id": "p1", "kind": "writing_desk", "look": "a large mahogany desk"},
                   {"id": "p2", "kind": "desk_chair", "look": "a wooden chair"},
                   {"id": "p6", "kind": "bookcase", "look": "a tall bookcase"}]}
boxes = {"p1": "[300, 400, 650, 600]", "p2": "[420, 380, 520, 560]", "p6": "[50, 100, 250, 500]"}
ans = lambda asks: {a["id"]: {"seen": "yes" if a["id"] in boxes else "no", "box": boxes.get(a["id"], "")}  # noqa: E731
                    for a in asks}
got = CO.sheet_props(pic, spec, ans, d / "cuts")
# (12-05: a cut holding another thing is used all the same: the thing is drawn alone from it, ref_draw "cut")
assert "p1" in got and "p2" in got, got
assert "p6" in got, got                      # (the bookcase stands alone in its own)
assert CO.inside_share([420, 380, 520, 560], [300, 400, 650, 600]) > CO.HOLDS_K
# a thing barely touching the cut's edge does not spoil it
assert CO.inside_share([640, 100, 900, 600], [300, 400, 650, 600]) < CO.HOLDS_K
# the room's windows are asked for too, each once, kept for measuring
import json as _j
boxes.update({"_win_left": "[0, 50, 80, 500]", "_win_right": "[920, 50, 1000, 500]", "_win_back": "[0, 52, 80, 500]"})
CO.sheet_props(pic, spec, ans, d / "cuts2")
seen = _j.loads((d / "cuts2" / "boxes.json").read_text())["seen"]
assert len(seen) == 2 and all(w["kind"] == "window" for w in seen), seen     # (the back one is the left one again)
print("ok")
# a box inside another (a lamp on a desk, a desk on a rug) is no shared box: both are measured
boxes2 = {"p1": "[300, 400, 650, 600]", "w7": "[560, 380, 600, 460]", "p8": "[50, 380, 900, 990]",
          "p2": "[135, 497, 298, 822]", "p7": "[135, 497, 298, 820]"}
spec2 = {"pieces": [{"id": "p1", "kind": "writing_desk", "look": "desk"}, {"id": "w7", "kind": "lamp", "look": "lamp"},
                    {"id": "p8", "kind": "rug", "look": "rug"}, {"id": "p2", "kind": "desk_chair", "look": "chair"},
                    {"id": "p7", "kind": "armchair", "look": "armchair"}]}
ans2 = lambda asks: {a["id"]: {"seen": "yes" if a["id"] in boxes2 else "no", "box": boxes2.get(a["id"], "")}  # noqa: E731
                     for a in asks}
CO.sheet_props(pic, spec2, ans2, d / "cuts3")
kept2 = _j.loads((d / "cuts3" / "boxes.json").read_text())["spec"]
# (12-05: of two kinds in one box the bigger keeps it, the armchair, and the desk chair stands by the plan)
assert {"p1", "w7", "p8", "p7"} <= set(kept2) and "p2" not in kept2, sorted(kept2)
print("ok shared iou")
# a room's sheet is asked whether it is seen straight on
got_ = CO.read_sheet(pic, lambda asks: {a["id"]: ({"frontal": "No."} if a["id"] == "frontal" else
                                                  {"shows": "desk; 1; centre; 1.5; wood"} if a["id"] == "shows" else {})
                                        for a in asks}, inside=True)
assert got_["frontal"] is False and "frontal" not in CO.read_sheet(pic, lambda asks: {}, inside=False)
print("ok frontal")
# several of one name are each asked for by their place among them from the left, as the plan stands them
nm = CO.asked_names([{"id": "p6", "kind": "bookcase", "at_xy": [-1.5, 3]}, {"id": "w3", "kind": "bookcase", "at_xy": [1.5, 3]},
                     {"id": "p1", "kind": "writing_desk", "at_xy": [0, 1]}])
assert nm == {"p6": "bookcase furthest to the left", "w3": "bookcase furthest to the right", "p1": "writing desk"}, nm
n3 = CO.asked_names([{"id": f"c{i}", "kind": "chair", "at_xy": [float(i), 0]} for i in range(3)])
assert n3["c1"] == "second chair from the left"
print("ok ordinals")
# several of one name are asked for all at once, one box each, kept left to right as the plan stands them
spec4 = {"pieces": [{"id": "p6", "kind": "bookcase", "look": "bookcase", "at_xy": [-1.6, 1.2]},
                    {"id": "w4", "kind": "bookcase", "look": "bookcase", "at_xy": [-0.8, 3.0]}]}
def ans4(asks):
    out = {}
    for a in asks:
        if a["id"] == "_all_bookcase":
            out[a["id"]] = {"boxes": "[[150, 100, 350, 690], [0, 0, 110, 860]]"}
        elif a["id"] == "p6":
            out[a["id"]] = {"seen": "yes", "box": "[0, 0, 110, 860]"}
        else:
            out[a["id"]] = {"seen": "no"}
    return out
CO.sheet_props(pic, spec4, ans4, d / "cuts4")
k4 = _j.loads((d / "cuts4" / "boxes.json").read_text())["spec"]
assert k4["p6"]["box"] == [0.0, 0.0, 0.11, 0.86] and k4["w4"]["box"] == [0.15, 0.1, 0.35, 0.69], k4
assert CO.boxes_of_list("[[1,2,300,400],[500,500,900,990]]") == [[0.001, 0.002, 0.3, 0.4], [0.5, 0.5, 0.9, 0.99]]
print("ok all at once")
# a group answer short of the place's count is asked again at other sizes, the fullest kept
def ans5(asks):
    out = {}
    for a in asks:
        if a["id"] == "_all_bookcase":
            out[a["id"]] = {"boxes": "[[0, 0, 110, 860]]"}                      # (one of the two)
        elif a["id"] == "_all_bookcase@1600":
            out[a["id"]] = {"boxes": "[[0, 0, 110, 860], [150, 100, 350, 690]]"}
        elif a["id"].startswith("_all_"):
            out[a["id"]] = {"boxes": ""}
        elif a["id"] == "p6":
            out[a["id"]] = {"seen": "yes", "box": "[0, 0, 110, 860]"}
        else:
            out[a["id"]] = {"seen": "no"}
    return out
CO.sheet_props(pic, spec4, ans5, d / "cuts5")
k5 = _j.loads((d / "cuts5" / "boxes.json").read_text())["spec"]
assert k5["w4"]["box"] == [0.15, 0.1, 0.35, 0.69], k5
print("ok group retry")

# 12-04: a model answering in Qwen's grounding form: the "2" of "bbox_2d" is no number of the box
qa = '[\n\t{"bbox_2d": [152, 100, 356, 567], "label": "bookcase"},\n\t{"bbox_2d": [0, 45, 95, 857], "label": "bookcase"}\n]'
assert CO.boxes_of_list(qa) == [[0.152, 0.1, 0.356, 0.567], [0.0, 0.045, 0.095, 0.857]], CO.boxes_of_list(qa)
assert CO.box_of('{"bbox_2d": [152, 100, 356, 567]}') == [0.152, 0.1, 0.356, 0.567]
assert CO.boxes_of_list("[[10, 20, 300, 400], [500, 100, 900, 800]]") == [[0.01, 0.02, 0.3, 0.4], [0.5, 0.1, 0.9, 0.8]]
# a box of nearly the whole picture is no thing's (the study's "picture" boxed as the drawing itself)
d2 = Path(tempfile.mkdtemp())
spec2 = {"pieces": [{"id": "w7", "kind": "picture", "look": "a framed daguerreotype"},
                    {"id": "p6", "kind": "bookcase", "look": "a tall bookcase"}]}
b2 = {"w7": '{"bbox_2d": [0, 0, 1000, 999]}', "p6": "[50, 100, 250, 500]"}
CO.sheet_props(pic, spec2, lambda asks: {a["id"]: {"seen": "yes", "box": b2.get(a["id"], "")} for a in asks}, d2 / "cuts")
import json  # noqa: E402
kept = json.loads((d2 / "cuts" / "boxes.json").read_text())["spec"]
assert "w7" not in kept and "p6" in kept, kept
print("ok")
# a small wall lamp's box (0.028 of the picture wide) is still a box
assert CO.box_of("[185, 102, 213, 181], [729, 102, 758, 181]") == [0.185, 0.102, 0.213, 0.181]
assert CO.box_of("[185, 102, 190, 181]") is None
print("ok small")
# a piece the judge says the sheet does not show, with no box, is kept as unseen
d3 = Path(tempfile.mkdtemp())
spec3 = {"pieces": [{"id": "w4", "kind": "cabinet", "look": "a cabinet"}, {"id": "p6", "kind": "bookcase", "look": "x"}]}
CO.sheet_props(pic, spec3, lambda asks: {a["id"]: ({"seen": "Yes.", "box": ""} if a["id"] == "w4" else
                                                   {"seen": "Yes", "box": "[50, 100, 250, 500]"}) for a in asks}, d3 / "cuts")
assert json.loads((d3 / "cuts" / "boxes.json").read_text())["unseen"] == ["w4"]
print("ok unseen kept")
# 12-05: a thing given an earlier one of its kind's box is that one drawn (the forge's plan "stone hearth" boxed as
# its forge fire): unseen, not a second thing left for the plan to place; of two kinds, neither is unseen
d4 = Path(tempfile.mkdtemp())
spec5 = {"pieces": [{"id": "p2", "kind": "work_piece", "look": "a forge fire in a stone hearth"},
                    {"id": "w1", "kind": "work_piece", "look": "stone hearth"},
                    {"id": "p4", "kind": "bench", "look": "a bench"}, {"id": "p6", "kind": "table", "look": "a table"}]}
b5 = {"p2": "[400, 0, 750, 770]", "w1": "[405, 5, 750, 770]", "p4": "[50, 500, 300, 900]", "p6": "[52, 502, 300, 900]"}
CO.sheet_props(pic, spec5, lambda asks: {a["id"]: {"seen": "yes", "box": b5.get(a["id"], "")} for a in asks}, d4 / "cuts")
got5 = json.loads((d4 / "cuts" / "boxes.json").read_text())
assert got5["unseen"] == ["w1"] and "p2" in got5["spec"], got5
print("ok twin unseen")
# 12-05: of a table and a bench boxed as one, the table keeps the box; the bench is not unseen (it stands by the plan)
assert "p6" in got5["spec"] and "p4" not in got5["spec"] and "p4" not in got5["unseen"], got5
print("ok bigger keeps")
# 12-05: a work piece its words call a door or a hatch is a door to the measure (its scale)
assert CO._door_words("hatch door, steel, grey.; Far-future") and CO._door_words("door, of steel")
assert not CO._door_words("dark passage beyond, a door at its end") and not CO._door_words("door handle; brass")
print("ok hatch door")


def test_a_cut_is_drawn_again_with_no_other_thing_named():
    """Named as things not to draw, a desk's chair and rug were drawn with it three times of three (12-07)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "refs"))
    import ref_draw
    p = ref_draw.cut_prompt("desk", "", ["rug", "Wooden chair with a padded seat and back"])
    assert "chair" not in p and "rug" not in p and "desk" in p
