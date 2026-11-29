#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
SWITCH_PY="${SWITCH_PY:-$HOME/needs-cohort-60-pilot/.venv/bin/python}"
SWITCH_WORKERS="${SWITCH_WORKERS:-64}"
if [[ -n "${SWITCH_OUT:-}" ]]; then
    printf '%s\n' "$SWITCH_OUT" > current-run.txt
elif [[ -f current-run.txt ]]; then
    SWITCH_OUT="$(cat current-run.txt)"
else
    SWITCH_OUT="$PWD/runs/switching-$(date -u +%Y%m%dT%H%M%SZ)"
    printf '%s\n' "$SWITCH_OUT" > current-run.txt
fi
if [[ ! -f "$SWITCH_OUT/manifest.json" ]]; then
    "$SWITCH_PY" -B scripts/switching_content_pilot.py --stage prepare --output-dir "$SWITCH_OUT"
fi
"$SWITCH_PY" -B -u scripts/switching_content_pilot.py --stage preflight --workers 4 --output-dir "$SWITCH_OUT"
"$SWITCH_PY" -B -u scripts/switching_content_pilot.py --stage run --workers "$SWITCH_WORKERS" --output-dir "$SWITCH_OUT"
"$SWITCH_PY" -B -u scripts/switching_content_pilot.py --stage summarize --output-dir "$SWITCH_OUT"
"$SWITCH_PY" -B -u scripts/switching_content_pilot.py --stage verify --workers "$SWITCH_WORKERS" --output-dir "$SWITCH_OUT"
cat "$SWITCH_OUT/status.json"
