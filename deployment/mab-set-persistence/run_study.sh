#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
SET_PY="${SET_PY:-$PWD/.venv/bin/python}"
SET_OUT="${SET_OUT:-$PWD/reports/profile-fidelity-v2/mab-set-persistence-20261202}"
"$SET_PY" -B -u scripts/mab_set_study.py --output-dir "$SET_OUT" --workers "${SET_WORKERS:-4}"
