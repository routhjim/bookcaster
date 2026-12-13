"""12-13 set gaps: a room as deep as its drawing shows; a fit off its drawing is no fit; far land stays off the
stage; built stone not in the firelight's colour; a re-asked spec keeps the pieces the place was built with."""
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parents[1] / "assets"
for p in ("img3d", "sets", "scenes", ""):
    sys.path.insert(0, str(T / p))
import concept_depth as CD
import place_build as PB
import world_land as WL
import world_parts as WP
import story_keys as SK


def test_the_room_starts_before_the_nearest_floor_seen():
    rng = np.random.default_rng(0)
    q = np.c_[rng.uniform(-2, 2, 4000), rng.uniform(2.7, 6.7, 4000), np.zeros(4000)]
    assert abs(CD.seen_front(q, -1.3, 6.7) - (2.7 - CD.FRONT_SEEN_M)) < 0.15
    q = np.c_[rng.uniform(-2, 2, 4000), rng.uniform(0.5, 4.0, 4000), np.zeros(4000)]
    assert CD.seen_front(q, -1.2, 4.0) == -1.2               # (seen from near the eye: as before)


def test_a_fit_off_its_drawing_is_no_fit_whatever_piece():
    fit = {"things": {"w15": {"iou": 0.0, "off_m": 0.75, "z": -2.5}, "w9": {"iou": 0.75, "off_m": 0.04, "z": 0.0},
                      "p1": {"iou": 0.36, "off_m": 0.21, "z": 0.0}}}
    assert set(PB.good_fits(fit)["things"]) == {"w9", "p1"}


def test_far_land_is_not_a_piece_on_the_stage():
    sp = {"kind": "outdoors", "pieces": [{"id": "p1", "kind": "landmark", "longest_m": 80,
                                          "look": "A stone village on the distant horizon"},
                                         {"id": "p2", "kind": "landmark", "longest_m": 4, "look": "An animal pen"}],
          "named_places": {"toward the village": "p1", "by the pen": "p2"}}
    o = WP.without_far(sp)
    assert [p["id"] for p in o["pieces"]] == ["p2"] and o["named_places"]["toward the village"] == "floor"


def test_built_stone_is_not_the_firelights_colour():
    c = WL._plain("#974932")
    r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
    assert max(r, g, b) - min(r, g, b) < 40


def test_a_respec_keeps_what_the_place_was_built_with():
    before = {"period_words": "4 BC", "pieces": [{"id": "p1", "kind": "landmark", "look": "Animal pen"},
                                                 {"id": "p2", "kind": "landmark", "look": "wooden gate"}]}
    new = {"period_words": "4 BC", "pieces": [{"id": "p1", "kind": "landmark", "look": "far village on the horizon",
                                               "longest_m": 80}]}
    assert SK.keep_pieces(before, new) == ["Animal pen", "wooden gate"]
    assert [p["id"] for p in new["pieces"]] == ["p1", "p2", "p3"] and new["pieces"][1]["phrases"] == []
