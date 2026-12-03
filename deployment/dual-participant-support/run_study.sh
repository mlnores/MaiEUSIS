#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
DUAL_PY="${DUAL_PY:-$PWD/.venv/bin/python}"
if [[ -z "${DUAL_OUT:-}" ]]; then
  if [[ ! -s current-run.txt ]]; then
    printf '%s\n' 'Set DUAL_OUT to a new run directory, or retain current-run.txt for resume.' >&2
    exit 1
  fi
  DUAL_OUT="$(cat current-run.txt)"
fi
"$DUAL_PY" -B -u scripts/dual_participant_support.py --stage all --output-dir "$DUAL_OUT" --workers "${DUAL_WORKERS:-4}" --repeats "${DUAL_REPEATS:-6}"
