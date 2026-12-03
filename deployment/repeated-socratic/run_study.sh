#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
REP_PY="${REP_PY:-$PWD/.venv/bin/python}"
REP_OUT="${REP_OUT:-$PWD/reports/repeated-socratic/run-20261130}"
REP_WORKERS="${REP_WORKERS:-4}"
"$REP_PY" -B -u scripts/repeated_socratic_pilot.py --stage all --output-dir "$REP_OUT" --workers "$REP_WORKERS"
