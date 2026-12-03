#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
WINDOW_PY="${WINDOW_PY:-$PWD/.venv/bin/python}"
WINDOW_OUT="${WINDOW_OUT:-$PWD/reports/profile-fidelity-v2/mab-window-observer-20261202}"
"$WINDOW_PY" -B -u scripts/mab_window_study.py --output-dir "$WINDOW_OUT" --workers "${WINDOW_WORKERS:-4}"
