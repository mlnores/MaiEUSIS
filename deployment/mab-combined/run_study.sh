#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
COMBINED_PY="${COMBINED_PY:-$PWD/.venv/bin/python}"
COMBINED_OUT="${COMBINED_OUT:-$PWD/reports/profile-fidelity-v2/mab-combined-20261202}"
"$COMBINED_PY" -B -u scripts/mab_combined_study.py --output-dir "$COMBINED_OUT" --workers "${COMBINED_WORKERS:-4}"
