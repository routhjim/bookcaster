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
