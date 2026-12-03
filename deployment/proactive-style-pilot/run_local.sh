#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
STYLE_PY="${STYLE_PY:-$PWD/.venv/bin/python}"
if [[ -z "${STYLE_OUT:-}" ]]; then
  if [[ ! -s deployment/proactive-style-pilot/local-run.txt ]]; then
    mkdir -p reports/proactive-style-pilot
    printf '%s\n' "$PWD/reports/proactive-style-pilot/local-$(date -u +%Y%m%dT%H%M%SZ)" > deployment/proactive-style-pilot/local-run.txt
  fi
  STYLE_OUT="$(cat deployment/proactive-style-pilot/local-run.txt)"
fi
STYLE_DRIVER="$STYLE_OUT/provenance/package/deployment/proactive-style-pilot/style_study.py"
if [[ ! -f "$STYLE_OUT/manifest.json" ]]; then
  "$STYLE_PY" -B -u "$PWD/deployment/proactive-style-pilot/style_study.py" --stage prepare --output-dir "$STYLE_OUT"
fi
if [[ ! -f "$STYLE_DRIVER" ]]; then
  printf '%s\n' 'Prepared run is missing its archived driver; preserve it and inspect before resuming.' >&2
  exit 1
fi
"$STYLE_PY" -B -u "$STYLE_DRIVER" --stage all --output-dir "$STYLE_OUT" --workers "${STYLE_WORKERS:-4}"
