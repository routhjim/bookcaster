#!/bin/bash
# people counted in drawn pictures under the image station's card lock: count_people.py on each COUNT file given.
# (The repo's own: the lab's copy ran from a worktree since removed, and every drawn-only shot failed, 12-14)
A="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$A"
for c in "$@"; do
  bash "$A/tools/assets/orbit/card.sh" 05 env DETECT_DEVICE=cuda "${ASSETS_QWEN_PY:-$HOME/tts-ab/.venv-qwenimage/bin/python}" \
    -I tools/assets/redraw/count_people.py "$c" || exit 1
done
