#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MAB_OBJ_PY="${MAB_OBJ_PY:-$PWD/.venv/bin/python}"
MAB_OBJ_OUT="${MAB_OBJ_OUT:-$PWD/reports/profile-fidelity-v2/mab-objective-comparison}"
MAB_OBJ_WORKERS="${MAB_OBJ_WORKERS:-4}"
"$MAB_OBJ_PY" -B -u scripts/mab_objective_study.py --output-dir "$MAB_OBJ_OUT" --workers "$MAB_OBJ_WORKERS"
