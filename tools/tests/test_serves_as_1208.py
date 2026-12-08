"""A piece no drawn thing was found to be is asked for again by its use, among the things no piece is yet."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import concept as CO  # noqa: E402


def test_the_second_question_is_by_use_and_names_the_kind_alone():
    from PIL import Image
    seen = []

    def ask(jobs):
        seen.extend(jobs)
        return {j["id"]: {"which": "2"} for j in jobs}
    with tempfile.TemporaryDirectory() as td:
        pic = Path(td) / "sheet.png"
        Image.new("RGB", (64, 48), (80, 80, 80)).save(pic)
        things = [{"name": "stool", "box": [0.1, 0.6, 0.2, 0.9]}, {"name": "bench", "box": [0.15, 0.5, 0.3, 0.8]}]
        bed = {"id": "p2", "kind": "single_bed", "look": "A rectangular freestanding bed on short metal legs; far future"}
        wp = {"id": "s3", "kind": "work_piece", "look": "coiled rope, fibre, tan; Roman Judea"}
        assert CO.which_things(pic, ask, [bed], things) == {"p2": 2}
        q = seen[-1]["ask"]["which"]
        assert "Which numbered box marks the single bed (A rectangular freestanding bed" in q
        assert CO.which_things(pic, ask, [bed, wp], things, serves=True) == {"p2": 2, "s3": 2}
        q, q2 = seen[-2]["ask"]["which"], seen[-1]["ask"]["which"]
        assert "use a single bed in this place" in q and "would use as the single bed:" in q and "metal legs" not in q
        assert "use a coiled rope, fibre, tan in this place" in q2       # (a work piece has no kind but its look)


if __name__ == "__main__":
    test_the_second_question_is_by_use_and_names_the_kind_alone()
    print("ok")


def test_what_people_lie_or_sit_on_takes_the_free_thing_that_serves():
    import json
    kinds = json.loads((Path(__file__).resolve().parents[1] / "assets" / "places" / "piece_kinds.json").read_text())["kinds"]
    free = [{"name": "stool", "said_m": 0.5}, {"name": "bench", "said_m": 1.8}, {"name": "figurine", "said_m": 0.2},
            {"name": "wall lamp", "said_m": 0.4}, {"name": "bed", "said_m": 2.0, "of": "p1"}]
    assert CO.served_by({"id": "p2", "kind": "single_bed"}, free, kinds)["name"] == "bench"
    assert CO.served_by({"id": "p6", "kind": "chair"}, free, kinds)["name"] == "stool"
    assert CO.served_by({"id": "p7", "kind": "locker"}, free, kinds) is None          # (nothing people lie or sit on)
    short = [{"name": "stool", "said_m": 0.5}, {"name": "bench", "said_m": 1.1}]
    assert CO.served_by({"id": "p2", "kind": "single_bed"}, short, kinds) is None      # (too short to lie on)
    assert CO.served_by({"id": "p2", "kind": "single_bed"}, [{"name": "table", "said_m": 2.0}], kinds) is None
