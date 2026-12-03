#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MAB_OMISSION_PY="${MAB_OMISSION_PY:-$PWD/.venv/bin/python}"
MAB_OMISSION_OUT="${MAB_OMISSION_OUT:-$PWD/reports/profile-fidelity-v2/mab-omission-calibration}"
MAB_OMISSION_WORKERS="${MAB_OMISSION_WORKERS:-4}"
"$MAB_OMISSION_PY" -B -u scripts/mab_omission_study.py --output-dir "$MAB_OMISSION_OUT" --workers "$MAB_OMISSION_WORKERS"
