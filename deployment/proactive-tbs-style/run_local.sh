#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
TBS_STYLE_PY="${TBS_STYLE_PY:-$PWD/.venv/bin/python}"
if [[ -z "${TBS_STYLE_OUT:-}" ]]; then
  if [[ ! -s deployment/proactive-tbs-style/local-run.txt ]]; then
    mkdir -p reports/proactive-tbs-style
    printf '%s\n' "$PWD/reports/proactive-tbs-style/local-$(date -u +%Y%m%dT%H%M%SZ)" > deployment/proactive-tbs-style/local-run.txt
  fi
  TBS_STYLE_OUT="$(cat deployment/proactive-tbs-style/local-run.txt)"
fi
TBS_STYLE_DRIVER="$TBS_STYLE_OUT/provenance/package/deployment/proactive-tbs-style/tbs_style_study.py"
if [[ ! -f "$TBS_STYLE_OUT/manifest.json" ]]; then
  "$TBS_STYLE_PY" -B -u "$PWD/deployment/proactive-tbs-style/tbs_style_study.py" --stage prepare --output-dir "$TBS_STYLE_OUT"
fi
if [[ ! -f "$TBS_STYLE_DRIVER" ]]; then
  printf '%s\n' 'Prepared run is missing its archived driver; preserve it and inspect before resuming.' >&2
  exit 1
fi
"$TBS_STYLE_PY" -B -u "$TBS_STYLE_DRIVER" --stage all --output-dir "$TBS_STYLE_OUT" --workers "${TBS_STYLE_WORKERS:-4}"
