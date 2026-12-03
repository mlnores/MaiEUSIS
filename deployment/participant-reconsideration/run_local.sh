#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
RECON_PY="${RECON_PY:-$PWD/.venv/bin/python}"
if [[ -z "${RECON_OUT:-}" ]]; then
  if [[ ! -s deployment/participant-reconsideration/local-run.txt ]]; then
    mkdir -p reports/participant-reconsideration
    printf '%s\n' "$PWD/reports/participant-reconsideration/local-$(date -u +%Y%m%dT%H%M%SZ)" > deployment/participant-reconsideration/local-run.txt
  fi
  RECON_OUT="$(cat deployment/participant-reconsideration/local-run.txt)"
fi
RECON_SCRIPT="$RECON_OUT/provenance/package/deployment/participant-reconsideration/reconsideration_study.py"
if [[ ! -f "$RECON_SCRIPT" ]]; then
  RECON_SCRIPT="$PWD/deployment/participant-reconsideration/reconsideration_study.py"
fi
"$RECON_PY" -B -u "$RECON_SCRIPT" --stage all --output-dir "$RECON_OUT" --workers "${RECON_WORKERS:-4}"
