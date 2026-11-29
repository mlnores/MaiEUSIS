# Launch on compute-01

Use a new directory. This does not resume or alter an earlier pilot. The first
experiment uses matched single-prompt continuations, not repeated prompting.
See DESIGN.md for structural controls and interpretation limits.

On the Mac, with WireGuard connected, from the repository directory:

```bash
scp deployment/switching-content/switching-content-bundle.tar.gz deployment/switching-content/switching-content-bundle.tar.gz.sha256 mlnores@10.42.0.11:~/
ssh mlnores@10.42.0.11
```

On compute-01:

```bash
cd ~
sha256sum -c switching-content-bundle.tar.gz.sha256
mkdir switching-content-pilot
cd switching-content-pilot
tar -xzf ../switching-content-bundle.tar.gz
sha256sum -c BUNDLE_SHA256SUMS
export SWITCH_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
PYTHONPATH=runtime:tests "$SWITCH_PY" -B -m unittest -v test_switching_support test_switching_pilot > unit-tests.log 2>&1
tail -n 10 unit-tests.log
```

Require every checksum to pass and the tests to end with OK. The manifest pins
the existing environment versions; do not upgrade it during the experiment.

Measured start (after the independent preflight; this executes two scientific
work packages, then stops incomplete deliberately):

```bash
export SWITCH_OUT="$PWD/runs/switching-$(date -u +%Y%m%dT%H%M%SZ)"
printf '%s\n' "$SWITCH_OUT" > current-run.txt
"$SWITCH_PY" -B scripts/switching_content_pilot.py --stage prepare --output-dir "$SWITCH_OUT"
"$SWITCH_PY" -B -u scripts/switching_content_pilot.py --stage preflight --workers 4 --output-dir "$SWITCH_OUT" > preflight.log 2>&1
"$SWITCH_PY" -B -u scripts/switching_content_pilot.py --stage run --workers 2 --max-jobs 2 --output-dir "$SWITCH_OUT" > measured.log 2>&1
cat "$SWITCH_OUT/status.json"
free -h
df -h /
du -sh "$SWITCH_OUT"
```

Require PREFLIGHT.json to have ready=true. The measured batch should report
incomplete with 2/360 packages and no error. Then start/resume the full run:

```bash
tmux new -s switching-content
cd ~/switching-content-pilot
export SWITCH_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
export SWITCH_WORKERS=64
set -o pipefail
bash deployment/switching-content/run_study.sh 2>&1 | tee -a runner.log
```

Detach with Ctrl-B then D. The launcher reuses current-run.txt and sealed
completed packages. It runs replay verification after all 360 packages.
Do not start two coordinators or alter code, dependencies or configuration.

Monitor in another SSH shell:

```bash
cd ~/switching-content-pilot
export SWITCH_OUT="$(cat current-run.txt)"
cat "$SWITCH_OUT/status.json"
tail -n 15 runner.log
free -h
df -h /
```

The launcher writes summary.json before replay verification. It contains
person-first contrasts, separate immediate and final metrics, profile summaries,
exposure counts and cross-task interference classifications. Structural controls
are marked explicitly. Completion requires status complete AND verified true. Verification itself
replays the full experiment and can take substantial time. After it finishes:

```bash
export SWITCH_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
"$SWITCH_PY" -B scripts/switching_content_pilot.py --stage export --output-dir "$SWITCH_OUT" --archive "$HOME/switching-content-results.tar.gz"
```

On the Mac, from the repository directory:

```bash
scp mlnores@10.42.0.11:~/switching-content-results.tar.gz mlnores@10.42.0.11:~/switching-content-results.tar.gz.sha256 .
shasum -a 256 -c switching-content-results.tar.gz.sha256
mkdir -p switching-content-received
tar -xzf switching-content-results.tar.gz -C switching-content-received
cd switching-content-received/switching-content-results
shasum -a 256 -c SHA256SUMS
```

For a separate engineering run, prepare into another empty directory with
--engineering. It contains four development actors and one repetition, retains
full task lengths and is marked engineering throughout. Its results cannot be
mixed with the scientific common-60 experiment.
