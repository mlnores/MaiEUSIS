#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
DURATION_PY="${DURATION_PY:-$PWD/.venv/bin/python}"
DURATION_OUT="${DURATION_OUT:-$PWD/reports/profile-fidelity-v2/mab-set-duration-20261202}"
"$DURATION_PY" -B -u scripts/mab_duration_study.py --output-dir "$DURATION_OUT" --workers "${DURATION_WORKERS:-4}"
