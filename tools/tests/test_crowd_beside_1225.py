"""12-24, the user: "Christmas has too many duplicates of the singer, like almost every shot". A deck's crew (the
set's own bystander figures) stood in the engine's frame, the drawing was told "One man, chr_old_finn, is in the
picture" with his LoRA over the whole frame, and the crew were drawn as him. The place's own people in a frame are
said as other people, and each named person's LoRA stays on their own box."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "redraw"))
import redraw as R  # noqa: E402

fails = []


def check(name, ok, got=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got {got}"))
    ok or fails.append(name)


res = {"shots": [{"name": "s01", "crowd": {"moved": ["bystander", "bystander_2"], "hidden": ["bystander_3"],
                                           "stay": ["bystander_4"], "floor": True}},
                 {"name": "s02", "crowd": {"moved": [], "hidden": ["bystander"], "stay": []}},
                 {"name": "s03"}]}
check("the crowd figures in a camera's view are counted", R.crowd_in_view(res, "s01") == 3, R.crowd_in_view(res, "s01"))
check("... hidden ones are not", R.crowd_in_view(res, "s02") == 0)
check("... and a shot with no crowd record has none", R.crowd_in_view(res, "s03") == 0 and R.crowd_in_view({}, "s01") == 0)
w = R.beside_words(3, "crew members in winter clothing.", 1)
check("they are said as other people, in the place's own dress",
      "not alone in the picture" in w and "crew members in winter clothing" in w and "a different person" in w
      and "none has the face" in w, w)
check("nothing is said with no crowd in view, or with nobody named", R.beside_words(0, "crew", 1) == ""
      and R.beside_words(3, "crew", 0) == "")
src = (Path(R.__file__)).read_text()
check("a named person's LoRA stays on their own box when the place's people are in the frame",
      "if beside:" in src and src.index("if beside:") < src.index("elif len(ppl) <= 1:"))
check("the words reach both ways of writing the prompt", src.count("beside_words(beside, run.get(\"crowd\"), len(ppl))") == 2)
sys.exit(1 if fails else 0)
