# Run the dual-participant experiment on compute-01

Use a **new guest directory**. This bundle contains both retained MAB variants,
prefix-fitted public observers, the common TBS model and all selected inputs.
It does not need the earlier server runs, a compiler, Ollama or an API key.
Read [DESIGN.md](DESIGN.md) for the frozen comparisons and authored response
assumptions. This is preparation for a new run, not a continuation of fidelity v2.

## Automatic launch from the Mac

With WireGuard active, run this from a normal Mac terminal:

```bash
cd "/Users/martinlopeznores/Desktop/Irena Danilovska"
bash deployment/dual-participant-support/launch_compute01.sh
```

It transfers the checksum-verified bundle, creates a new server directory and
environment, runs tests/preflight and two measured jobs, checks resources, then
submits the remaining work to tmux. With the reported 64 CPUs and 124 GiB available,
it selects 64 workers. It preserves existing deployments and active coordinators;
rerunning the unchanged launcher resumes preparation, not a second experiment.
It requires tmux on the guest. The full run is in `dual-support-20261203` and
records `resource-check.json`, `runner.log` and, on exit, `runner.exit`.

The manual equivalent follows for inspection and recovery.

## Transfer from the Mac

From the project directory with WireGuard connected:

```bash
scp deployment/dual-participant-support/dual-participant-support-bundle.tar.gz deployment/dual-participant-support/dual-participant-support-bundle.tar.gz.sha256 mlnores@10.42.0.11:~/
ssh mlnores@10.42.0.11
```

## Unpack and check on the Linux guest

```bash
cd ~
sha256sum -c dual-participant-support-bundle.tar.gz.sha256
mkdir dual-participant-support-20261203
cd dual-participant-support-20261203
tar -xzf ../dual-participant-support-bundle.tar.gz
sha256sum -c BUNDLE_SHA256SUMS
python3 -m venv .venv
.venv/bin/python -m pip install -r deployment/dual-participant-support/requirements-vm.txt
export DUAL_PY="$PWD/.venv/bin/python"
PYTHONPATH=runtime:scripts:tests "$DUAL_PY" -B -m unittest -v test_dual_participant_support > unit-tests.log 2>&1
tail -n 8 unit-tests.log
```

Require every checksum/test to pass. Alternatively point `DUAL_PY` at an existing
environment **only if all five pinned package versions match**. If the pins are
unavailable, retain the input bundle and diagnose the environment; changing pins
would create a different experiment. Do not copy the Mac virtual environment.

## Preflight and measured start

```bash
export DUAL_OUT="$PWD/runs/dual-support-$(date -u +%Y%m%dT%H%M%SZ)"
printf '%s\n' "$DUAL_OUT" > current-run.txt
"$DUAL_PY" -B -u scripts/dual_participant_support.py --stage prepare --output-dir "$DUAL_OUT"
"$DUAL_PY" -B -u scripts/dual_participant_support.py --stage preflight --output-dir "$DUAL_OUT" --workers 4 > preflight.log 2>&1
cat "$DUAL_OUT/PREFLIGHT.json"
"$DUAL_PY" -B -u scripts/dual_participant_support.py --stage run --output-dir "$DUAL_OUT" --workers 2 --max-jobs 2 > measured.log 2>&1
cat "$DUAL_OUT/status.json"
tail -n 5 measured.log
free -h
df -h .
du -sh "$DUAL_OUT"
```

Require `PREFLIGHT.json` ready=true and an **incomplete 2/360** measured batch.
Each job executes 80 full sessions, so size the parallel run using measured wall
time, free RAM and result sizes. Preflight jobs are separate and do not count
toward 360. Six repetitions are paired Monte Carlo samples, not new people.

## Launch and resume

```bash
tmux new -s dual-support
cd ~/dual-participant-support-20261203
export DUAL_PY="$PWD/.venv/bin/python"
export DUAL_WORKERS=64
set -o pipefail
bash deployment/dual-participant-support/run_study.sh 2>&1 | tee -a runner.log
```

Use 64 workers only if the measured resource check supports it; otherwise lower
`DUAL_WORKERS`. Detach with Ctrl-B then D. The runner reads `current-run.txt`.
After interruption, run the **same command in the same directory**. Atomic
completed jobs are reused, unfinished jobs are recomputed. Never start a second
coordinator or edit code/inputs/packages within an existing run. Platform and
Python version are frozen when preparing, so an OS/Python upgrade also requires
a new run directory. Keep the original bundle alongside the results.

Monitor from another terminal:

```bash
cd ~/dual-participant-support-20261203
export DUAL_OUT="$(cat current-run.txt)"
cat "$DUAL_OUT/status.json"
tail -n 15 runner.log
free -h
df -h .
```

`run_complete` means calculation finished; it is followed by summarisation and
full replay, which can take roughly another run. Final success requires
**status=complete and verified=true**, with 360 replayed jobs in VERIFICATION.json.
Inspect REPORT.txt and summary.json. Interpret MAB participant/observer cells
separately and check interactions, human-vs-synthetic forecast performance and
the specificity controls before claiming progress.

## Export and return

After verified completion:

```bash
export DUAL_PY="$PWD/.venv/bin/python"
export DUAL_OUT="$(cat current-run.txt)"
"$DUAL_PY" -B scripts/dual_participant_support.py --stage export --output-dir "$DUAL_OUT" --archive "$HOME/dual-participant-support-results.tar.gz"
```

On the Mac, from the project directory:

```bash
scp mlnores@10.42.0.11:~/dual-participant-support-results.tar.gz mlnores@10.42.0.11:~/dual-participant-support-results.tar.gz.sha256 .
shasum -a 256 -c dual-participant-support-results.tar.gz.sha256
mkdir -p dual-participant-support-received
tar -xzf dual-participant-support-results.tar.gz -C dual-participant-support-received
```

The export contains inputs, the frozen manifest/protocol, preflight, every trial
and cue, summary, report and verification. Retain the shipped code bundle to
reproduce it. New file names are required when exporting again; no prior result
archive is overwritten.
