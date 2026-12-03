#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MAB_REFIT_PY="${MAB_REFIT_PY:-$PWD/.venv/bin/python}"
MAB_REFIT_OUT="${MAB_REFIT_OUT:-$PWD/reports/profile-fidelity-v2/mab-refit-calibration}"
MAB_REFIT_WORKERS="${MAB_REFIT_WORKERS:-4}"
"$MAB_REFIT_PY" -B -u scripts/mab_refit_calibration.py --output-dir "$MAB_REFIT_OUT" --workers "$MAB_REFIT_WORKERS"
