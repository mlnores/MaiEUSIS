#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
FID_PY="${FID_PY:-$HOME/needs-cohort-60-pilot/.venv/bin/python}"
FID_WORKERS="${FID_WORKERS:-64}"
if [[ -n "${FID_OUT:-}" ]]; then
    printf '%s\n' "$FID_OUT" > current-run.txt
elif [[ -f current-run.txt ]]; then
    FID_OUT="$(cat current-run.txt)"
else
    FID_OUT="$PWD/runs/fidelity-$(date -u +%Y%m%dT%H%M%SZ)"
    printf '%s\n' "$FID_OUT" > current-run.txt
fi
if [[ ! -f "$FID_OUT/MAB/manifest.json" ]]; then
    "$FID_PY" -B scripts/mab_fidelity_v2_pilot.py --stage prepare --output-dir "$FID_OUT/MAB" --starts 3 --maxiter 500 --pooling-rounds 2 --repeats 256 --recovery-repeats 4
fi
"$FID_PY" -B -u scripts/mab_fidelity_v2_pilot.py --stage preflight --output-dir "$FID_OUT/MAB" --workers 4
for FID_ROLE in train full; do
    "$FID_PY" -B -u scripts/mab_fidelity_v2_pilot.py --stage fit --role "$FID_ROLE" --output-dir "$FID_OUT/MAB" --workers "$FID_WORKERS"
done
for FID_STAGE in predict simulate recover verify; do
    "$FID_PY" -B -u scripts/mab_fidelity_v2_pilot.py --stage "$FID_STAGE" --output-dir "$FID_OUT/MAB" --workers "$FID_WORKERS"
done
if [[ ! -f "$FID_OUT/TBS/manifest.json" ]]; then
    "$FID_PY" -B scripts/tbs_fidelity_v2_pilot.py --stage prepare --output-dir "$FID_OUT/TBS" --repeats 256 --recovery-repeats 4
fi
for FID_STAGE in run summarize verify; do
    "$FID_PY" -B -u scripts/tbs_fidelity_v2_pilot.py --stage "$FID_STAGE" --output-dir "$FID_OUT/TBS" --workers "$FID_WORKERS"
done
cat "$FID_OUT/MAB/status.json"
cat "$FID_OUT/TBS/status.json"
