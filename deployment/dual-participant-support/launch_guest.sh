#!/usr/bin/env bash
# Invoked on compute-01 by launch_compute01.sh; safe to rerun unchanged.
set -euo pipefail
export LC_ALL=C
cd "$HOME"
command -v tmux >/dev/null || { echo 'tmux is required on compute-01; install it before relaunching.' >&2; exit 1; }
command -v flock >/dev/null
exec 9>"$HOME/.dual-support-20261203-deploy.lock"
flock -n 9 || { echo 'Another deployment is in progress.' >&2; exit 1; }
sha256sum -c dual-participant-support-bundle.tar.gz.sha256
DUAL_EXPECTED="$(cut -d ' ' -f 1 dual-participant-support-bundle.tar.gz.sha256)"
DUAL_DIRECTORY="$HOME/dual-participant-support-20261203"
if [[ ! -d "$DUAL_DIRECTORY" ]]; then
  mkdir "$DUAL_DIRECTORY"
  tar -xzf dual-participant-support-bundle.tar.gz -C "$DUAL_DIRECTORY"
  printf '%s\n' "$DUAL_EXPECTED" > "$DUAL_DIRECTORY/deployed-bundle.sha256"
else
  [[ -f "$DUAL_DIRECTORY/deployed-bundle.sha256" && "$(cat "$DUAL_DIRECTORY/deployed-bundle.sha256")" == "$DUAL_EXPECTED" ]] || {
    echo 'Existing directory belongs to another or incomplete deployment; preserved without changes.' >&2
    exit 1
  }
fi
cd "$DUAL_DIRECTORY"
sha256sum -c BUNDLE_SHA256SUMS > bundle-checks.log
if [[ -s current-run.txt ]]; then
  DUAL_OUT="$(cat current-run.txt)"
  case "$DUAL_OUT" in "$PWD"/runs/*) ;; *) echo 'Unexpected current-run.txt path.' >&2; exit 1;; esac
  if [[ -f "$DUAL_OUT/.runner.lock" ]] && ! flock -n "$DUAL_OUT/.runner.lock" true; then
    echo 'The experiment coordinator is already running.'
    cat "$DUAL_OUT/status.json"
    exit 0
  fi
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
export DUAL_PY="$PWD/.venv/bin/python"
if [[ ! -s current-run.txt ]]; then
  echo 'Installing the frozen environment; details are in install.log.'
  "$DUAL_PY" -m pip install -r deployment/dual-participant-support/requirements-vm.txt > install.log 2>&1
fi
echo 'Running the packaged tests.'
PYTHONPATH=runtime:scripts:tests "$DUAL_PY" -B -m unittest -v test_dual_participant_support > unit-tests.log 2>&1
tail -n 5 unit-tests.log
if [[ ! -s current-run.txt ]]; then
  DUAL_OUT="$PWD/runs/dual-support-$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s\n' "$DUAL_OUT" > current-run.txt
fi
if [[ ! -f "$DUAL_OUT/manifest.json" ]]; then
  "$DUAL_PY" -B -u scripts/dual_participant_support.py --stage prepare --output-dir "$DUAL_OUT"
fi
if [[ "$("$DUAL_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["verified"])' "$DUAL_OUT/status.json")" == True ]]; then
  "$DUAL_PY" -B scripts/dual_participant_support.py --stage all --output-dir "$DUAL_OUT" --workers 1
  echo 'Experiment already complete and verified.'
  exit 0
fi
echo 'Running the four-person preflight; details are in preflight.log.'
"$DUAL_PY" -B -u scripts/dual_participant_support.py --stage preflight --output-dir "$DUAL_OUT" --workers 4 > preflight.log 2>&1
DUAL_DONE="$("$DUAL_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["completed_jobs"])' "$DUAL_OUT/status.json")"
if (( DUAL_DONE < 2 )); then
  echo 'Running the two-job measured batch; details are in measured.log.'
  "$DUAL_PY" -B -u scripts/dual_participant_support.py --stage run --output-dir "$DUAL_OUT" --workers 2 --max-jobs "$((2-DUAL_DONE))" > measured.log 2>&1
fi
# Conservative resource guard:512 MiB/worker and room for raw jobs plus exports.
"$DUAL_PY" -B - "$DUAL_OUT" <<'PY'
import json,os,pathlib,shutil,sys
root=pathlib.Path(sys.argv[1]);s=json.load(open(root/'status.json'))
assert s['total_jobs']==360 and s['completed_jobs']>=2 and not s['engineering'],s
memory={line.split(':')[0]:int(line.split()[1])*1024 for line in open('/proc/meminfo')}
available=memory['MemAvailable'];workers=min(64,len(os.sched_getaffinity(0)),max(1,int(available*.75//(512*1024**2))))
assert workers>=1 and available>=1024**3,'Insufficient available memory'
files=list((root/'jobs').glob('*.json.gz'));maximum=max(p.stat().st_size for p in files)
needed=max(10*1024**3,4*maximum*360);free=shutil.disk_usage(root).free
assert free>=needed,('Insufficient disk space',free,needed)
pathlib.Path('server-workers.txt').write_text(str(workers)+'\n')
receipt={'workers':workers,'available_memory_bytes':available,'disk_free_bytes':free,
         'disk_required_with_headroom_bytes':needed,'largest_measured_job_bytes':maximum,'status':s}
pathlib.Path('resource-check.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
PY
DUAL_SESSION=dual-support-20261203
echo "Starting the full run with $(cat server-workers.txt) workers."
if tmux has-session -t "$DUAL_SESSION" 2>/dev/null; then
  echo "Existing tmux session $DUAL_SESSION was preserved. Inspect before restarting: tmux attach -t $DUAL_SESSION" >&2
  exit 1
fi
rm -f runner.exit
tmux new-session -d -s "$DUAL_SESSION" -c "$PWD"
tmux set-window-option -t "$DUAL_SESSION" remain-on-exit on >/dev/null
tmux send-keys -t "$DUAL_SESSION" 'bash deployment/dual-participant-support/tmux_entry.sh' Enter
for DUAL_CHECK in {1..10}; do
  sleep 1
  if [[ -f runner.exit ]]; then
    echo 'Runner exited during launch; inspect runner.log.' >&2
    tail -n 25 runner.log
    exit 1
  fi
  DUAL_STATE="$("$DUAL_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$DUAL_OUT/status.json")"
  [[ "$DUAL_STATE" == running || "$DUAL_STATE" == verifying || "$DUAL_STATE" == complete ]] && break
done
echo "Submitted to tmux session $DUAL_SESSION."
cat "$DUAL_OUT/status.json"
echo "Monitor: ssh mlnores@10.42.0.11 'cd ~/dual-participant-support-20261203; tail -n 15 runner.log'"
