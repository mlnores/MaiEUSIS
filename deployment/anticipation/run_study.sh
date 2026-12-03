#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
ANT_PY="${ANT_PY:-$HOME/needs-cohort-60-pilot/.venv/bin/python}"
ANT_WORKERS="${ANT_WORKERS:-64}"
if [[ -n "${ANT_OUT:-}" ]]; then
    printf '%s\n' "$ANT_OUT" > current-run.txt
elif [[ -f current-run.txt ]]; then
    ANT_OUT="$(cat current-run.txt)"
else
    ANT_OUT="$PWD/runs/anticipation-$(date -u +%Y%m%dT%H%M%SZ)"
    printf '%s\n' "$ANT_OUT" > current-run.txt
fi
if [[ ! -f "$ANT_OUT/manifest.json" ]]; then
    "$ANT_PY" -B scripts/anticipation_pilot.py --stage prepare --output-dir "$ANT_OUT"
fi
"$ANT_PY" -B -u scripts/anticipation_pilot.py --stage prediction --output-dir "$ANT_OUT"
"$ANT_PY" -B -u scripts/anticipation_pilot.py --stage preflight --output-dir "$ANT_OUT" --workers 4
"$ANT_PY" -B -u scripts/anticipation_pilot.py --stage run --output-dir "$ANT_OUT" --workers "$ANT_WORKERS"
"$ANT_PY" -B -u scripts/anticipation_pilot.py --stage summarize --output-dir "$ANT_OUT"
"$ANT_PY" -B -u scripts/anticipation_pilot.py --stage verify --output-dir "$ANT_OUT" --workers "$ANT_WORKERS"
cat "$ANT_OUT/status.json"
