#!/usr/bin/env bash
# Starts the language model's address (:18100, unit strata-eval): tools/llm_switch.py, the desktop's model or
# NemoChonk Nano on this box. Returns once a model answers there.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# the login's settings, for a shell that began before they were written; a job's own win
C=~/.config/environment.d/50-bookcaster.conf
if [ -z "${BOOKCASTER_DIRECTOR_URL+x}" ] && [ -f "$C" ]; then set -a; . "$C"; set +a; fi
systemctl --user stop strata-eval 2>/dev/null; systemctl --user reset-failed strata-eval 2>/dev/null
systemd-run --user --unit=strata-eval -p MemoryMax=96G -p MemorySwapMax=0 -p OOMPolicy=kill -p KillMode=mixed \
  -p TimeoutStopSec=90 -E BOOKCASTER_DIRECTOR_URL="$BOOKCASTER_DIRECTOR_URL" \
  -E BOOKCASTER_DIRECTOR_CONTEXT="$BOOKCASTER_DIRECTOR_CONTEXT" --working-directory="$HERE" \
  /usr/bin/python3 -u "$HERE/llm_switch.py" >/dev/null 2>&1
for i in $(seq 1 60); do curl -sf -m 900 http://127.0.0.1:18100/v1/models >/dev/null && exit 0; sleep 2; done
exit 1
