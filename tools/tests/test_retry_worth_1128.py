"""11-28: a picture is not drawn again for the neckwear comparison alone."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("redraw", ""):
    sys.path.insert(0, str(A / sub))
import accept as AC  # noqa: E402


def test_outfit_alone_is_not_worth_a_second_drawing():
    assert not AC.worth_again({"a": ["outfit"]})
    assert not AC.worth_again({"a": ["outfit"], "b": ["outfit"]})
    assert AC.worth_again({"a": ["outfit", "arms"]})
    assert AC.worth_again({"a": ["outfit"], "set": ["lit lamp"]})
    assert AC.worth_again({"b": ["human face"]})
