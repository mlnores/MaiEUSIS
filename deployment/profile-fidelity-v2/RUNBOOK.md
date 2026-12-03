# Unassisted profile-fidelity study on compute-01

Do not launch the anticipation bundle. Use a new directory for reconstruction.
This run contains no assistance. Read DESIGN.md for the model candidates,
chronological checks and the distinction between fresh and recorded targets.

From the Mac repository with WireGuard connected:

```bash
scp deployment/profile-fidelity-v2/profile-fidelity-v2-bundle.tar.gz deployment/profile-fidelity-v2/profile-fidelity-v2-bundle.tar.gz.sha256 mlnores@10.42.0.11:~/
ssh mlnores@10.42.0.11
```

On compute-01:

```bash
cd ~
sha256sum -c profile-fidelity-v2-bundle.tar.gz.sha256
mkdir profile-fidelity-v2
cd profile-fidelity-v2
tar -xzf ../profile-fidelity-v2-bundle.tar.gz
sha256sum -c BUNDLE_SHA256SUMS
export FID_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
PYTHONPATH=runtime:tests "$FID_PY" -B -m unittest -v test_profile_fidelity_v2 test_mab_dynamic test_mab_dynamic_pilot > unit-tests.log 2>&1
tail -n 8 unit-tests.log
```

Require all checksums and tests to pass. Keep dependency versions frozen. For
a short measured TBS batch before the full study:

```bash
export FID_OUT="$PWD/runs/fidelity-$(date -u +%Y%m%dT%H%M%SZ)"
printf '%s\n' "$FID_OUT" > current-run.txt
"$FID_PY" -B scripts/tbs_fidelity_v2_pilot.py --stage prepare --output-dir "$FID_OUT/TBS" --repeats 256 --recovery-repeats 4
"$FID_PY" -B -u scripts/tbs_fidelity_v2_pilot.py --stage run --output-dir "$FID_OUT/TBS" --workers 2 --max-jobs 2 > measured.log 2>&1
cat "$FID_OUT/TBS/status.json"
free -h
df -h /
du -sh "$FID_OUT"
```

Expect incomplete at 2/60 TBS person packages. This retains the scientific
configuration and can resume. Then launch both tasks:

```bash
tmux new -s profile-fidelity
cd ~/profile-fidelity-v2
export FID_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
export FID_WORKERS=64
set -o pipefail
bash deployment/profile-fidelity-v2/run_study.sh 2>&1 | tee -a runner.log
```

Detach with Ctrl-B then D. The MAB stage first checks gradients and four
development fits, then fits train/full models with sealed population-round
checkpoints. Simulation and recovery resume per package. TBS resumes per
person. Do not change settings or start two coordinators. MAB preflight may take
several minutes and fitting is more expensive than a support-only pilot.

Monitor using `tail -n 20 runner.log`, `free -h` and each task's status.json.
Both tasks must complete verification. Export into new filenames:

```bash
export FID_OUT="$(cat current-run.txt)"
"$FID_PY" -B scripts/mab_fidelity_v2_pilot.py --stage export --output-dir "$FID_OUT/MAB" --archive "$HOME/fidelity-v2-mab-results.tar.gz"
"$FID_PY" -B scripts/tbs_fidelity_v2_pilot.py --stage export --output-dir "$FID_OUT/TBS" --archive "$HOME/fidelity-v2-tbs-results.tar.gz"
```

From the Mac repository:

```bash
scp mlnores@10.42.0.11:~/fidelity-v2-mab-results.tar.gz mlnores@10.42.0.11:~/fidelity-v2-mab-results.tar.gz.sha256 mlnores@10.42.0.11:~/fidelity-v2-tbs-results.tar.gz mlnores@10.42.0.11:~/fidelity-v2-tbs-results.tar.gz.sha256 .
shasum -a 256 -c fidelity-v2-mab-results.tar.gz.sha256
shasum -a 256 -c fidelity-v2-tbs-results.tar.gz.sha256
mkdir -p profile-fidelity-v2-received
tar -xzf fidelity-v2-mab-results.tar.gz -C profile-fidelity-v2-received
tar -xzf fidelity-v2-tbs-results.tar.gz -C profile-fidelity-v2-received
```

Retain both complete exports. Compare prediction, individual/group behavioural
and outcome fidelity, conditional recovery, and target-condition sensitivity
before replacing any actor or launching assistance/anticipation experiments.
