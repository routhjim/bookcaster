"""12-04: after the docks were plugged in again both XTXs had a 256 MiB BAR, and every Qwen-Image drawing died in a GPU
memory access fault under expandable segments (fine without). They are used only on a card the host sees whole.
Run: python tools/tests/test_small_bar_1204.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tts_reader.video as V  # noqa: E402

V.bar_gib = lambda bus: {"05": 0.25, "65": 32.0}.get(bus)
assert V.alloc_conf("05") == {}
assert V.alloc_conf("65") == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
assert V.alloc_conf("99") == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}      # (unreadable: as before)
assert V.alloc_conf("65", "PYTORCH_HIP_ALLOC_CONF") == {"PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"}
print("ok")
