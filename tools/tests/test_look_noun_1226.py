"""describe() names anyone by their look's own noun, not from a list of animals (12-26)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shot_flow as SF  # noqa: E402

fails = []
for look, want in (("a man of about 35, clean-shaven, wearing a brown coat", "man"),
                   ("a tall, slim young woman with red hair", "woman"),
                   ("a maiden, a young girl, long dark hair", "girl"),
                   ("a large black bird with glossy plumage, a long beak", "bird"),
                   ("an old grey donkey, long ears", "donkey"),
                   ("a small striped cat that sleeps by the fire", "cat"),
                   ("the great red dragon of the north", "dragon"),
                   ("", "figure")):
    got = SF.look_noun(look)
    print(("PASS " if got == want else "FAIL ") + f"{look[:40]!r} -> {got}")
    if got != want:
        fails.append(look)
sys.exit(1 if fails else 0)
