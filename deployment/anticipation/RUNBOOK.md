# Launch on compute-01

**On hold while unassisted profile fidelity is improved.** Use the separate
`deployment/profile-fidelity-v2/RUNBOOK.md` first. Existing bundles remain frozen;
do not replace their actors or launch them as the next experiment.

Use a new directory and the existing environment. This never resumes an earlier
study. Read DESIGN.md for the single-cue scope, public-only observer, response
assumptions and offline dose control. The new study has 360 scientific packages.

On the Mac, from the repository with WireGuard connected:

```bash
scp deployment/anticipation/anticipation-bundle.tar.gz deployment/anticipation/anticipation-bundle.tar.gz.sha256 mlnores@10.42.0.11:~/
ssh mlnores@10.42.0.11
```

On compute-01:

```bash
cd ~
sha256sum -c anticipation-bundle.tar.gz.sha256
mkdir anticipation-pilot
cd anticipation-pilot
tar -xzf ../anticipation-bundle.tar.gz
sha256sum -c BUNDLE_SHA256SUMS
export ANT_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
PYTHONPATH=runtime:tests "$ANT_PY" -B -m unittest -v test_anticipation test_anticipation_pilot test_switching_support test_switching_pilot > unit-tests.log 2>&1
tail -n 8 unit-tests.log
```

Require every checksum and test to pass. Keep frozen dependency versions; do not
upgrade packages within a run. Start with a measured two-package batch:

```bash
export ANT_OUT="$PWD/runs/anticipation-$(date -u +%Y%m%dT%H%M%SZ)"
printf '%s\n' "$ANT_OUT" > current-run.txt
"$ANT_PY" -B scripts/anticipation_pilot.py --stage prepare --output-dir "$ANT_OUT"
"$ANT_PY" -B -u scripts/anticipation_pilot.py --stage prediction --output-dir "$ANT_OUT" > prediction.log 2>&1
"$ANT_PY" -B -u scripts/anticipation_pilot.py --stage preflight --workers 4 --output-dir "$ANT_OUT" > preflight.log 2>&1
"$ANT_PY" -B -u scripts/anticipation_pilot.py --stage run --workers 2 --max-jobs 2 --output-dir "$ANT_OUT" > measured.log 2>&1
cat "$ANT_OUT/status.json"
free -h
df -h /
du -sh "$ANT_OUT"
```

Require PREFLIGHT.json ready=true, and the measured batch incomplete at 2/360.
Then continue in tmux:

```bash
tmux new -s anticipation
cd ~/anticipation-pilot
export ANT_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
export ANT_WORKERS=64
set -o pipefail
bash deployment/anticipation/run_study.sh 2>&1 | tee -a runner.log
```

Detach Ctrl-B, then D. Resume the same command and current-run.txt; do not start
two coordinators or alter the frozen code, configuration or data. The final
replay verification repeats the calculation and can take substantial time.

Monitor from another shell:

```bash
cd ~/anticipation-pilot
export ANT_OUT="$(cat current-run.txt)"
cat "$ANT_OUT/status.json"
tail -n 15 runner.log
free -h
df -h /
```

Completion requires status complete AND verified true, not merely run_complete.
Then export:

```bash
export ANT_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
"$ANT_PY" -B scripts/anticipation_pilot.py --stage export --output-dir "$ANT_OUT" --archive "$HOME/anticipation-results.tar.gz"
```

On the Mac, from the repository:

```bash
scp mlnores@10.42.0.11:~/anticipation-results.tar.gz mlnores@10.42.0.11:~/anticipation-results.tar.gz.sha256 .
shasum -a 256 -c anticipation-results.tar.gz.sha256
mkdir -p anticipation-received
tar -xzf anticipation-results.tar.gz -C anticipation-received
cd anticipation-received/anticipation-results
shasum -a 256 -c SHA256SUMS
```

Preserve the entire export: prediction/calibration, paired person-first
contrasts, exposure, public reasoning graphs, native arguments, controls and
complete continuations are needed for the later report. Keep engineering and
scientific results separate. No local engineering output is human evidence.
