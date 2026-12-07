"""A drawing's things are boxed several times and the boxes voted on (concept.voted_boxes): the readings recorded of
six rooms on 12-06 (fixtures/box_reads_1206.json), where one reading in five boxed the study's fireplace as its grate
and the cases, lamps and swords of one name were given each other's boxes."""
import json
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets" / "scenes"))
sys.path.insert(0, str(ROOT / "tools" / "assets"))
import concept as C  # noqa: E402

FX = json.loads((Path(__file__).parent / "fixtures" / "box_reads_1206.json").read_text())


def voted(room):
    r = FX[room]
    return dict(zip(r["names"], C.voted_boxes(r["reads"], r["counts"])))


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def main():
    st = voted("baker_street_study")
    assert len(st["fireplace"]) == 1 and area(st["fireplace"][0]) > 0.08, st["fireplace"]     # (its surround, not its grate)
    assert len(st["bookcase"]) == 1 and len(st["cabinet"]) == 1, (st["bookcase"], st["cabinet"])
    assert C.box_iou(st["bookcase"][0], st["cabinet"][0]) < 0.1
    assert len(st["curtain"]) == 3, st["curtain"]                 # (the list says two: the readings agree on three)
    fo = voted("the_old_forge")
    assert fo["wooden bench"][0][0] > 0.5, fo["wooden bench"]     # (the near, right bench, not the table at the back)
    assert fo["wooden table"][0][2] < 0.5
    assert len(fo["hanging sword"]) == 1 and len(fo["sheathed sword"]) == 1
    assert C.box_iou(fo["hanging sword"][0], fo["sheathed sword"][0]) < 0.1     # (two swords, not one boxed twice)
    assert C.box_iou(fo["oil lamp"][0], fo["hanging lantern"][0]) < 0.1
    sb = voted("stable_inside")
    assert len(sb["hanging oil lamp"]) == 7 and len(sb["oil lamp"]) == 1
    assert sb["oil lamp"][0][1] > 0.5                             # (the one on the bench)
    assert len(sb["door"]) == 1 and C.box_iou(sb["door"][0], sb["doorway"][0]) < 0.5
    assert len(voted("the_king_s_hall")["platform"]) == 2         # (both steps of the dais)
    for room in FX:                                               # no place is two things'
        bs = [b for v in voted(room).values() for b in v]
        assert all(C.box_iou(a, b) < C.BOX_SAME for i, a in enumerate(bs) for b in bs[i + 1:]), room
    # one outlying reading changes nothing; two readings alone make no box
    assert C.voted_boxes([[[[0.1, 0.1, 0.3, 0.3]], [[0.1, 0.1, 0.3, 0.3]], [[0.11, 0.1, 0.3, 0.31]], [[0.18, 0.2, 0.25, 0.3]], []]]) \
        == [[[0.1, 0.1, 0.3, 0.3]]]
    assert C.voted_boxes([[[[0.1, 0.1, 0.3, 0.3]], [[0.1, 0.1, 0.3, 0.3]], [], [], []]]) == [[]]
    # drawn_things asks each thing BOX_READS times, keeps the vote beside the sheet and does not ask again
    with tempfile.TemporaryDirectory() as td:
        pic = Path(td) / "world_sheet.png"
        from PIL import Image
        Image.new("RGB", (64, 36)).save(pic)
        C.things_file(pic).write_text(json.dumps({"shows": [
            "Desk; 1; middle distance, centre; about 1.5 m long; wood, brown",
            "Chair; 1; middle distance, left; about 1 m tall; wood",
            "Lamp; 1; middle distance, centre; about 0.5 m tall; brass"]}))
        asked = []

        def ask(items):
            asked.append(len(items))
            out = {}
            for it in items:
                q = str(it["ask"])
                if "boxes" in it["ask"]:
                    n = 0 if "desk" in q.lower() else 1 if "chair" in q.lower() else 2
                    r = int(it["id"].split("@")[1])
                    box = [100 + 250 * n, 100, 300 + 250 * n, 400] if r != 4 else [130 + 250 * n, 300, 180 + 250 * n, 400]
                    out[it["id"]] = {"boxes": json.dumps([box])}
                else:
                    out[it["id"]] = {k: "" for k in it["ask"]}
            return out
        a = C.drawn_things(pic, ask, [], {})
        assert [t["box"] for t in a] == [[0.1, 0.1, 0.3, 0.4], [0.35, 0.1, 0.55, 0.4], [0.6, 0.1, 0.8, 0.4]], a
        assert asked[0] == 3 * len(C.BOX_READS), asked
        assert C.boxes_file(pic).exists()
        n = len(asked)
        b = C.drawn_things(pic, ask, [], {})
        assert [t["box"] for t in b] == [t["box"] for t in a] and (len(asked) == n or max(asked[n:]) < 3), asked
    print("ok a thing's box is the one its readings agree on")


if __name__ == "__main__":
    main()


def parts():
    """A story piece whose own box is made of drawn things' boxes is no thing of its own (the forge's anvil block);
    one lying on a bigger thing is (the study's books on its desk)."""
    import tempfile as tf
    from PIL import Image
    with tf.TemporaryDirectory() as td:
        pic = Path(td) / "world_sheet.png"
        Image.new("RGB", (64, 36)).save(pic)
        C.things_file(pic).write_text(json.dumps({"shows": [
            "Anvil; 1; near, centre; about 0.5 m long; iron", "Tree stump; 1; near, centre; about 0.5 m tall; wood",
            "Desk; 1; middle distance, right; about 1.5 m long; wood"]}))
        C.boxes_file(pic).write_text(json.dumps({"key": "x", "boxes": []}))      # (not this list's: read anew)
        where = {"anvil": [192, 606, 375, 762], "stump": [203, 722, 345, 951], "desk": [500, 500, 900, 900]}

        def ask(items):
            out = {}
            for it in items:
                q = str(it["ask"]).lower()
                if "boxes" in it["ask"]:
                    out[it["id"]] = {"boxes": json.dumps([next(v for k, v in where.items() if k in q)])}
                else:
                    out[it["id"]] = {k: "" for k in it["ask"]}
            return out
        pieces = [{"id": "w19", "kind": "work_piece", "look": "stone block"},
                  {"id": "p5", "kind": "books", "look": "notebooks and bound volumes"}]
        boxes = {"w19": [0.19, 0.6, 0.375, 0.965], "p5": [0.6, 0.52, 0.7, 0.6]}
        C.drawn_things(pic, ask, pieces, boxes)
        assert "w19" not in boxes and "p5" in boxes, boxes
    print("ok a box made of drawn things is no thing of its own")


if __name__ == "__main__":
    parts()


def stale():
    """A reading kept beside a drawing is that very drawing's: by the picture's mark, or by being no older."""
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pic, kept = Path(td) / "world_sheet.png", Path(td) / "world_sheet.things1.json"
        pic.write_bytes(b"first drawing")
        kept.write_text("{}")
        assert C.read_of({}, kept, pic)                                   # (kept after the drawing, no mark: its)
        assert C.read_of({"picture": C.picture_mark(pic)}, kept, pic)
        pic.write_bytes(b"drawn again")
        os.utime(pic, (kept.stat().st_mtime + 60,) * 2)
        assert not C.read_of({}, kept, pic)                               # (older than the drawing: another's)
        assert not C.read_of({"picture": "0" * 16}, kept, pic)
    print("ok a drawing drawn again is read again")


stale()
