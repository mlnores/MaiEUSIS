#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export DUAL_PY="$PWD/.venv/bin/python"
export DUAL_WORKERS="$(cat server-workers.txt)"
bash deployment/dual-participant-support/run_study.sh 2>&1 | tee -a runner.log
DUAL_RESULT=${PIPESTATUS[0]}
printf '%s\n' "$DUAL_RESULT" > runner.exit
exit "$DUAL_RESULT"
