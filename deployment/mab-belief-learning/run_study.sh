#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
BELIEF_PY="${BELIEF_PY:-$PWD/.venv/bin/python}"
BELIEF_OUT="${BELIEF_OUT:-$PWD/reports/profile-fidelity-v2/mab-belief-learning-20261202}"
"$BELIEF_PY" -B -u scripts/mab_belief_study.py --output-dir "$BELIEF_OUT" --workers "${BELIEF_WORKERS:-4}"
