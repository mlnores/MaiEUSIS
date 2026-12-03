# Proactive A/C/D/E/F pilot

The portable bundle contains verified moderate MAB participants, prefix-fitted
combined observers, retained TBS actors, historical prefixes and code. Conditions
A/C/D/E/F, adaptive MAB E/F timing, own-half20 processing, direct-share
sensitivities and offline timing controls are frozen in DESIGN.md. Primary 3,600
full sessions; 18,000 including controls; 360 resumable jobs. No model/API service
or native compiler is required. Old experiments and run pointers are preserved.

## Run locally

Use a normal Mac Terminal and keep its window open. A background command started
through a short-lived tool session may not survive that session. From the project:

```bash
cd "/Users/martinlopeznores/Desktop/Irena Danilovska"
export STYLE_WORKERS=4
set -o pipefail
caffeinate -i bash deployment/proactive-style-pilot/run_local.sh 2>&1 | tee -a deployment/proactive-style-pilot/local-run.log
```

The same command resumes the recorded local run. The wrapper uses the archived
driver after preparation, so later working-tree changes do not silently alter
the run. Do not edit archived code or inputs. All phases, including full replay,
run automatically. Existing complete verified runs are hash-checked and reused.

In another terminal, from the project directory:

```bash
bash deployment/proactive-style-pilot/check_local.sh
tail -f deployment/proactive-style-pilot/local-run.log
```

The checker uses the coordinator lock and log timestamps; a saved running flag
alone is insufficient. During replay, completed_jobs stays 360 while Replayed
messages advance. Final success requires complete, verified=true and 360 full
replay jobs in VERIFICATION.json. Read REPORT.txt and summary.json, interpreting
primary policy differences separately from yokes and response sensitivities.

## Transfer to the Proxmox Linux guest

When WireGuard works, from the Mac:

```bash
scp deployment/proactive-style-pilot/proactive-style-pilot-bundle.tar.gz deployment/proactive-style-pilot/proactive-style-pilot-bundle.tar.gz.sha256 mlnores@10.42.0.11:~/
ssh mlnores@10.42.0.11
```

On compute-01, use a fresh directory, never an old fidelity/support run:

```bash
cd ~
sha256sum -c proactive-style-pilot-bundle.tar.gz.sha256
mkdir proactive-style-pilot-20261203
cd proactive-style-pilot-20261203
tar -xzf ../proactive-style-pilot-bundle.tar.gz
sha256sum -c BUNDLE_SHA256SUMS
python3 -m venv .venv
.venv/bin/python -m pip install -r deployment/proactive-style-pilot/requirements-vm.txt
.venv/bin/python -B -m unittest discover -s deployment/proactive-style-pilot -p 'test_*.py' -v > unit-tests.log 2>&1
tail -n 8 unit-tests.log
```

Prepare on Linux to create a platform-specific manifest. Do not resume a Mac
checkpoint on Linux. No original source run directories or workbooks are needed.
Check all hashes/tests before a measured start:

```bash
export STYLE_OUT="$PWD/runs/style-$(date -u +%Y%m%dT%H%M%SZ)"
printf '%s\n' "$STYLE_OUT" > deployment/proactive-style-pilot/local-run.txt
.venv/bin/python -B -u deployment/proactive-style-pilot/style_study.py --stage prepare --output-dir "$STYLE_OUT"
.venv/bin/python -B -u deployment/proactive-style-pilot/style_study.py --stage preflight --output-dir "$STYLE_OUT" --workers 4 > preflight.log 2>&1
.venv/bin/python -B -u deployment/proactive-style-pilot/style_study.py --stage run --output-dir "$STYLE_OUT" --workers 2 --max-jobs 2 > measured.log 2>&1
cat "$STYLE_OUT/status.json"
free -h
df -h .
du -sh "$STYLE_OUT"
```

Require ready preflight and incomplete 2/360. Gate coverage can be sparse; do not
retune thresholds after examining gains. Choose worker count from measured RAM,
CPU and output size. With the previously reported 64 CPUs / 124 GiB available,
up to 64 single-threaded workers is the initial resource plan, subject to measurement.

```bash
tmux new -s proactive-style
cd ~/proactive-style-pilot-20261203
export STYLE_WORKERS=64
set -o pipefail
bash deployment/proactive-style-pilot/run_local.sh 2>&1 | tee -a deployment/proactive-style-pilot/local-run.log
```

Detach Ctrl-B then D. Resume the same command/path after interruption; do not
launch two coordinators. Preserve the bundle, output manifest, inputs/provenance,
all jobs, PREFLIGHT.json, summary.json, REPORT.txt and VERIFICATION.json together.
No additional reading/deadline cost or human responsiveness has been estimated.

After verified completion, export from the archived driver (Mac or Linux):

```bash
export STYLE_OUT="$(cat deployment/proactive-style-pilot/local-run.txt)"
.venv/bin/python -B "$STYLE_OUT/provenance/package/deployment/proactive-style-pilot/style_study.py" --stage export --output-dir "$STYLE_OUT" --archive "$PWD/proactive-style-results.tar.gz"
```

The result archive includes the self-contained inputs/code snapshot, all jobs,
reports and verification, and has a SHA256 sidecar. Use a fresh archive name
when exporting again. Server results can be returned with scp once networking
works; do not overwrite or replace earlier study directories.
