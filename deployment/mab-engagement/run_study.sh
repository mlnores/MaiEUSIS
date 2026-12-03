#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
ENGAGEMENT_PY="${ENGAGEMENT_PY:-$PWD/.venv/bin/python}"
ENGAGEMENT_OUT="${ENGAGEMENT_OUT:-$PWD/reports/profile-fidelity-v2/mab-engagement-20261202}"
"$ENGAGEMENT_PY" -B -u scripts/mab_engagement_study.py --output-dir "$ENGAGEMENT_OUT" --workers "${ENGAGEMENT_WORKERS:-4}"
