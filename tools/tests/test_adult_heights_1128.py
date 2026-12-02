"""11-28: a grown person is staged at their own height where the look line speaks of it. Made-up looks only."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "scenes"))
import stature as S  # noqa: E402


def test_a_word_for_height_counts_only_when_said_of_the_person():
    assert S.scale("a tall man of about 40, short dark hair, a grey coat") == 1.05
    assert S.scale("a man of about 50, short and stout, in a brown apron") == 0.94
    assert S.scale("a woman of about 30, tall, lean, in a green dress") == 1.05
    assert S.scale("a very tall woman of about 60") == 1.08
    assert S.scale("a petite woman of about 25 with long red hair") == 0.93
    # (of a thing they wear or of their hair: nothing about their height)
    assert S.scale("a man of about 40 in a tall hat and tall boots, short grey beard") == 1.0
    assert S.scale("a woman of about 35, small round spectacles, short sleeves") == 1.0
    assert S.scale("a man of about 45, of middle height, tall collar") == 1.0
    assert S.scale("a man of about 45, broad build") == 1.0 and S.scale(None) == 1.0


def test_a_stated_measure_is_taken_as_it_is_against_the_figures_own_height():
    assert S.scale("a man of about 30, 6 ft 3, fair hair") == round(190.5 / 180, 3)
    assert S.scale("a woman of about 30, 152 cm tall") == round(152 / 165, 3)
    assert S.scale("a man of about 30, 1.71 m, slight") == 0.95
    assert S.scale("a man of about 30, 7 ft 6") == 1.15                      # (kept within a person's range)


def test_a_child_is_still_staged_by_age_alone():
    assert S.scale("a tall girl of about 7 in a blue smock") == S.scale("a girl of about 7 in a blue smock") < 0.8


def test_a_child_is_staged_at_the_median_height_of_its_age():
    # (12-02: a boy of 12 stood at 1.59 m beside men of 1.78 m and read as a short man; the median boy of 12 is 1.49 m)
    import stature as S
    assert S.scale("a boy of about 12, messy black hair") == round(0.845 * S.CHILD_DERATE, 3)
    assert S.scale("a girl of about 7") == round((0.66 + 0.73) / 2 * S.CHILD_DERATE, 3)
    assert S.scale("a man of about 30") == 1.0
