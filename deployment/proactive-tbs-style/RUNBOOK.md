# Proactive A/C/D/E/F pilot

The portable bundle contains verified moderate MAB participants, prefix-fitted
combined observers, retained TBS actors, historical prefixes and code. Conditions
A/C/D/E/F, adaptive MAB and TBS E/F timing, own-half20 processing, direct-share
sensitivities and offline timing controls are frozen in DESIGN.md. Primary 3,600
full sessions; 18,720 including controls; 360 resumable jobs. No model/API service
or native compiler is required. The previous pilot’s seeds are reused for a
matched policy comparison, with scheduled TBS E/F controls and exact unchanged
trajectory checks. Old experiments and run pointers are preserved.

TBS E/F now check before every choice, after eight current trial positions and
at least 20 historical trials. Delivery requires forecast-weighted loss of at
least 0.015 in public target-attainment benchmark probability, ten-trial spacing
and fewer than ten previous prompts. Generic C/D keep the ten scheduled slots.
Own-evidence half-life20, uptake0.6, strength0.5 and instruction share0.5 remain
fixed. The public benchmark integrates future offers with ideal later actions;
it is not predicted human intervention benefit. See DESIGN.md for the full rule.

## Run locally

Use a normal Mac Terminal and keep its window open. A background command started
through a short-lived tool session may not survive that session. From the project:

```bash
cd "/Users/martinlopeznores/Desktop/Irena Danilovska"
export TBS_STYLE_WORKERS=4
set -o pipefail
caffeinate -i bash deployment/proactive-tbs-style/run_local.sh 2>&1 | tee -a deployment/proactive-tbs-style/local-run.log
```

The same command resumes the recorded local run. The wrapper uses the archived
driver after preparation, so later working-tree changes do not silently alter
the run. Do not edit archived code or inputs. All phases, including full replay,
run automatically. Existing complete verified runs are hash-checked and reused.

In another terminal, from the project directory:

```bash
bash deployment/proactive-tbs-style/check_local.sh
tail -f deployment/proactive-tbs-style/local-run.log
```

The checker uses the coordinator lock and log timestamps; a saved running flag
alone is insufficient. During replay, completed_jobs stays 360 while Replayed
messages advance. Final success requires complete, verified=true and 360 full
replay jobs in VERIFICATION.json. Read REPORT.txt and summary.json, interpreting
primary policy differences separately from yokes and response sensitivities.

## Transfer to the Proxmox Linux guest

When WireGuard works, from the Mac:

```bash
scp deployment/proactive-tbs-style/proactive-tbs-style-bundle.tar.gz deployment/proactive-tbs-style/proactive-tbs-style-bundle.tar.gz.sha256 mlnores@10.42.0.11:~/
ssh mlnores@10.42.0.11
```

On compute-01, use a fresh directory, never an old fidelity/support run:

```bash
cd ~
sha256sum -c proactive-tbs-style-bundle.tar.gz.sha256
mkdir proactive-tbs-style-20261203
cd proactive-tbs-style-20261203
tar -xzf ../proactive-tbs-style-bundle.tar.gz
sha256sum -c BUNDLE_SHA256SUMS
python3 -m venv .venv
.venv/bin/python -m pip install -r deployment/proactive-tbs-style/requirements-vm.txt
.venv/bin/python -B -m unittest discover -s deployment/proactive-tbs-style -p 'test_*.py' -v > unit-tests.log 2>&1
tail -n 8 unit-tests.log
```

Prepare on Linux to create a platform-specific manifest. Do not resume a Mac
checkpoint on Linux. No original source run directories or workbooks are needed.
Check all hashes/tests before a measured start:

```bash
export TBS_STYLE_OUT="$PWD/runs/tbs-style-$(date -u +%Y%m%dT%H%M%SZ)"
printf '%s\n' "$TBS_STYLE_OUT" > deployment/proactive-tbs-style/local-run.txt
.venv/bin/python -B -u deployment/proactive-tbs-style/tbs_style_study.py --stage prepare --output-dir "$TBS_STYLE_OUT"
.venv/bin/python -B -u deployment/proactive-tbs-style/tbs_style_study.py --stage preflight --output-dir "$TBS_STYLE_OUT" --workers 4 > preflight.log 2>&1
.venv/bin/python -B -u deployment/proactive-tbs-style/tbs_style_study.py --stage run --output-dir "$TBS_STYLE_OUT" --workers 2 --max-jobs 2 > measured.log 2>&1
cat "$TBS_STYLE_OUT/status.json"
free -h
df -h .
du -sh "$TBS_STYLE_OUT"
```

Require ready preflight and incomplete 2/360. Gate coverage can be sparse; do not
retune thresholds after examining gains. Choose worker count from measured RAM,
CPU and output size. With the previously reported 64 CPUs / 124 GiB available,
up to 64 single-threaded workers is the initial resource plan, subject to measurement.

```bash
tmux new -s proactive-tbs-style
cd ~/proactive-tbs-style-20261203
export TBS_STYLE_WORKERS=64
set -o pipefail
bash deployment/proactive-tbs-style/run_local.sh 2>&1 | tee -a deployment/proactive-tbs-style/local-run.log
```

Detach Ctrl-B then D. Resume the same command/path after interruption; do not
launch two coordinators. Preserve the bundle, output manifest, inputs/provenance,
all jobs, PREFLIGHT.json, summary.json, REPORT.txt and VERIFICATION.json together.
No additional reading/deadline cost or human responsiveness has been estimated.

The report includes paired TBS E-E_scheduled and F-F_scheduled contrasts, exact
timing generic/style controls, gate precision/sensitivity against the private
choice mix under the public normative benchmark, and immediate choice-probability
changes caused by prompts. These distinguish a delivery opportunity from a
beneficial recipient response. Engineering coverage is not evidence of efficacy.

## Rebuild engineering and bundle

These commands are for a deliberately new development checkout before freezing
a release, not to change a completed experiment. Frozen inputs are selected once
from the verified preceding full pilot. Preserve existing validation evidence;
the validator refuses to overwrite an existing engineering directory.

```bash
.venv/bin/python -B deployment/proactive-tbs-style/build_bundle.py --prepare-inputs
.venv/bin/python -B deployment/proactive-tbs-style/validate_release.py
.venv/bin/python -B deployment/proactive-tbs-style/build_bundle.py
```

After verified completion, export from the archived driver (Mac or Linux):

```bash
export TBS_STYLE_OUT="$(cat deployment/proactive-tbs-style/local-run.txt)"
.venv/bin/python -B "$TBS_STYLE_OUT/provenance/package/deployment/proactive-tbs-style/tbs_style_study.py" --stage export --output-dir "$TBS_STYLE_OUT" --archive "$PWD/proactive-tbs-results.tar.gz"
```

The result archive includes the self-contained inputs/code snapshot, all jobs,
reports and verification, and has a SHA256 sidecar. Use a fresh archive name
when exporting again. Server results can be returned with scp once networking
works; do not overwrite or replace earlier study directories.
