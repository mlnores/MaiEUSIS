#!/usr/bin/env bash
# Run from the extracted bundle root, preferably inside tmux.
set -euo pipefail

DYN_PY="${DYN_PY:-$HOME/needs-cohort-60-pilot/.venv/bin/python}"
DYN_WORKERS="${DYN_WORKERS:-64}"
if [[ -n "${DYN_OUT:-}" ]]; then
    printf '%s\n' "$DYN_OUT" > current-run.txt
elif [[ -f current-run.txt ]]; then
    DYN_OUT="$(cat current-run.txt)"
else
    DYN_OUT="$PWD/runs/dynamic-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p runs
    printf '%s\n' "$DYN_OUT" > current-run.txt
fi

if [[ ! -f "$DYN_OUT/manifest.json" ]]; then
    "$DYN_PY" -B scripts/mab_dynamic_pilot.py --stage prepare --output-dir "$DYN_OUT"
fi
"$DYN_PY" -B -u scripts/mab_dynamic_pilot.py --stage preflight --output-dir "$DYN_OUT"
"$DYN_PY" -B -u scripts/mab_dynamic_pilot.py --stage fit --role train --workers "$DYN_WORKERS" --output-dir "$DYN_OUT"
"$DYN_PY" -B -u scripts/mab_dynamic_pilot.py --stage predict --output-dir "$DYN_OUT"
"$DYN_PY" -B -u scripts/mab_dynamic_pilot.py --stage fit --role full --workers "$DYN_WORKERS" --output-dir "$DYN_OUT"
"$DYN_PY" -B -u scripts/mab_dynamic_pilot.py --stage simulate --workers "$DYN_WORKERS" --output-dir "$DYN_OUT"
"$DYN_PY" -B -u scripts/mab_dynamic_pilot.py --stage recover --workers "$DYN_WORKERS" --output-dir "$DYN_OUT"
"$DYN_PY" -B -u scripts/mab_dynamic_pilot.py --stage verify --workers "$DYN_WORKERS" --output-dir "$DYN_OUT"
cat "$DYN_OUT/status.json"
