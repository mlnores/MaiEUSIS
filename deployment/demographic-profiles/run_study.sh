#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
DEMOGRAPHIC_PY="${DEMOGRAPHIC_PY:-$PWD/.venv/bin/python}"
DEMOGRAPHIC_OUT="${DEMOGRAPHIC_OUT:-$PWD/reports/profile-fidelity-v2/demographic-profiles-20261202}"
"$DEMOGRAPHIC_PY" -B -u scripts/demographic_profile_study.py --output-dir "$DEMOGRAPHIC_OUT" --workers "${DEMOGRAPHIC_WORKERS:-4}"
