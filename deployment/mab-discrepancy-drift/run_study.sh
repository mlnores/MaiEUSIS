#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MAB_DIAG_PY="${MAB_DIAG_PY:-$PWD/.venv/bin/python}"
MAB_DIAG_OUT="${MAB_DIAG_OUT:-$PWD/reports/profile-fidelity-v2/mab-discrepancy-drift}"
MAB_DIAG_WORKERS="${MAB_DIAG_WORKERS:-4}"
"$MAB_DIAG_PY" -B -u scripts/mab_discrepancy_study.py --output-dir "$MAB_DIAG_OUT" --workers "$MAB_DIAG_WORKERS"
