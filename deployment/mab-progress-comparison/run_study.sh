#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MAB_PROGRESS_PY="${MAB_PROGRESS_PY:-$PWD/.venv/bin/python}"
MAB_PROGRESS_OUT="${MAB_PROGRESS_OUT:-$PWD/reports/profile-fidelity-v2/mab-progress-comparison}"
MAB_PROGRESS_WORKERS="${MAB_PROGRESS_WORKERS:-4}"
"$MAB_PROGRESS_PY" -B -u scripts/mab_trend_study.py --output-dir "$MAB_PROGRESS_OUT" --workers "$MAB_PROGRESS_WORKERS"
