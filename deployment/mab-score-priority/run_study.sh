#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
SCORE_PY="${SCORE_PY:-$PWD/.venv/bin/python}"
SCORE_OUT="${SCORE_OUT:-$PWD/reports/profile-fidelity-v2/mab-score-priority-20261203}"
"$SCORE_PY" -B -u scripts/mab_score_priority_study.py --output-dir "$SCORE_OUT" --workers "${SCORE_WORKERS:-4}"
