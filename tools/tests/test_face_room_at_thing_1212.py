"""Someone sent to work at a thing stands where their face, turned to it, is open to a camera (from_plan
face_room_cost): not at the stage's end with the floor's edge before them."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(ROOT / "scenes"))
sys.path.insert(0, str(ROOT))

import from_plan as F  # noqa: E402

TABLE = {"name": "table", "kind": "fixture", "center": [6.65, 1.4, 0.375], "half": [0.35, 0.81, 0.375]}
ROOM = [14.0, 7.4, 20.0]


def test_at_a_table_by_the_stages_end_they_stand_with_floor_before_their_face():
    F.STAGE_DIR[:] = []
    old = F.free_mark(TABLE["center"][:2], [[6.044, 1.05]], [TABLE], ROOM, (0.6, 1.6), walls=False)
    new = F.free_mark(TABLE["center"][:2], [[6.044, 1.05]], [TABLE], ROOM, (0.6, 1.6), walls=False, faces=True)
    assert F.face_room_cost(old, TABLE["center"][:2], ROOM) > 0          # (where she stood: facing the sea)
    assert F.face_room_cost(new, TABLE["center"][:2], ROOM) == 0.0
    assert F.clear_of_fixtures(new, [TABLE], 0.0)


def test_on_a_stage_of_one_picture_they_are_not_turned_from_its_cameras():
    F.STAGE_DIR[:] = [0.0, 1.0]
    try:
        p = F.free_mark([0.0, 0.0], [], [dict(TABLE, center=[0.0, 0.0, 0.375])], ROOM, (0.6, 1.6), walls=False,
                        faces=True)
        assert p[1] >= 0                    # never before the table with their back to the cameras
        assert F.face_room_cost(p, [0.0, 0.0], ROOM) == 0.0
    finally:
        F.STAGE_DIR[:] = []
