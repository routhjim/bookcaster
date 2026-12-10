"""A head cut at its top with the eyes and chin in the frame is a person in the shot, not clothes at the edge
(12-10: Holmes at a close shot's edge, eyes in, was said as clothes only and drawn as a second Helen)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "redraw"))
import redraw as RD  # noqa: E402


def _res(c):
    return {"shots": [{"name": "s26", "truth": {"a": 1, "b": 1, "c": 1},
                       "frame_check": {"head_top": [0.12, 0.45], "eyes": [0.12, 0.58], "chin": [0.13, 0.75]},
                       "others_check": {"b": {"head_top": [-0.17, -0.06], "eyes": [-0.16, 0.08], "chin": [-0.16, 0.2]},
                                        "c": c}}]}


def test_a_head_cut_at_the_top_with_its_face_in_is_in():
    c = {"head_top": [0.95, -0.044], "eyes": [0.947, 0.087], "chin": [0.945, 0.217]}
    assert RD.heads_out(_res(c), "s26") == {"b"}


def test_a_face_out_of_the_frame_is_out():
    c = {"head_top": [1.05, -0.2], "eyes": [1.04, -0.05], "chin": [1.03, 0.1]}
    assert RD.heads_out(_res(c), "s26") == {"b", "c"}


def test_without_eyes_recorded_the_head_top_still_counts():
    c = {"head_top": [0.95, -0.044], "chin": [0.945, 0.217]}
    assert RD.heads_out(_res(c), "s26") == {"b", "c"}
