# Dynamic MAB reconstruction on compute-01

This is a new eight-model reconstruction comparison. It does not rerun AI
assistance or replace any existing actor. Use a new directory and preserve the
previous studies. The bundle includes the checksum-bound common-60 MAB snapshot.

## Transfer from the Mac

With WireGuard connected, from the project directory:

```bash
scp deployment/mab-dynamic/mab-dynamic-bundle.tar.gz deployment/mab-dynamic/mab-dynamic-bundle.tar.gz.sha256 mlnores@10.42.0.11:~/
ssh mlnores@10.42.0.11
```

On compute-01:

```bash
cd ~
sha256sum -c mab-dynamic-bundle.tar.gz.sha256
mkdir mab-dynamic-pilot
cd mab-dynamic-pilot
tar -xzf ../mab-dynamic-bundle.tar.gz
sha256sum -c BUNDLE_SHA256SUMS
export DYN_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
PYTHONPATH=runtime:tests "$DYN_PY" -B -m unittest -v test_mab_dynamic test_mab_dynamic_pilot > unit-tests.log 2>&1
tail -n 8 unit-tests.log
```

Require all checksums to pass and the unit tests to end with `OK`. The existing
environment already has the pinned NumPy/SciPy versions; do not upgrade it.

## Launch the staged comparison

Start a persistent shell:

```bash
tmux new -s mab-dynamic
```

Inside tmux:

```bash
cd ~/mab-dynamic-pilot
export DYN_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
export DYN_WORKERS=64
set -o pipefail
bash deployment/mab-dynamic/run_study.sh 2>&1 | tee -a runner.log
```

The launcher creates a new frozen manifest, runs four full-mechanism development
preflight fits, then runs stages sequentially: training-prefix fits, prediction,
full reconstruction fits, fresh simulations, conditional recovery and numerical
verification. It stops on an error. Detach with Ctrl-B then D.

The defaults are 60 actors, eight candidates, three starts, two population
rounds plus a final refit, 256 fresh sessions per actor/model, and eight conditional
recovery repetitions per candidate for four development fixtures. This is a
substantial fitting run. Attention-population optimization is serial within a
candidate; not every stage will keep all 64 CPUs busy. No actual reversal labels
or profile ranking is given to the fitting objective.

Monitor from another SSH shell:

```bash
cd ~/mab-dynamic-pilot
export DYN_OUT="$(cat current-run.txt)"
cat "$DYN_OUT/status.json"
tail -n 20 runner.log
free -h
df -h /
```

`status: complete` means all required stages, including verification, finished.
`stage_status: complete` with overall `incomplete` means that only the named
stage finished. During fitting, the status also shows candidate, role and round.
An optimizer failure is recorded and stops the stage; it is not silently accepted.

To resume after an interruption, repeat the launcher command in tmux. It reuses
`current-run.txt`, sealed completed fits and stage jobs. The engineering preflight
is repeated. Do not start a second coordinator, move the runtime during the run,
edit frozen code or change dependencies. Configuration changes need a new run.

For a deliberately separate engineering-only run, use a different `DYN_OUT` and
prepare with `--engineering --starts 1 --pooling-rounds 1 --repeats 2 --recovery-repeats 1`.
It contains four development fixtures and is labeled engineering in all outputs;
it is not the scientific common-60 comparison.

## Results and export

The key files are `prediction.json`, `simulation.json`, `recovery.json` and
`VERIFICATION.json`. Per-person fits are under `fits/train` and `fits/full`.
Held-out prediction always uses the training fits. Full fits support fresh runs.
Conditional recovery fixes population parameters from the training fits; do not
describe it as population-parameter recovery or human validation.

After the whole workflow completes:

```bash
cd ~/mab-dynamic-pilot
export DYN_PY="$HOME/needs-cohort-60-pilot/.venv/bin/python"
export DYN_OUT="$(cat current-run.txt)"
"$DYN_PY" -B -u scripts/mab_dynamic_pilot.py --stage export --output-dir "$DYN_OUT" --archive "$HOME/mab-dynamic-results.tar.gz"
```

The exporter requires the completed replay verification, checks that verified
files have not changed and refuses existing archive names. On the Mac:

```bash
cd "/Users/martinlopeznores/Desktop/Irena Danilovska"
scp mlnores@10.42.0.11:~/mab-dynamic-results.tar.gz mlnores@10.42.0.11:~/mab-dynamic-results.tar.gz.sha256 .
shasum -a 256 -c mab-dynamic-results.tar.gz.sha256
mkdir mab-dynamic-received
tar -xzf mab-dynamic-results.tar.gz -C mab-dynamic-received
cd mab-dynamic-received/mab-dynamic-results
shasum -a 256 -c SHA256SUMS
```

Interpret predictive fit, behavioral reconstruction and conditional recovery
together. A more complex model or a restored group ordering alone is insufficient
evidence. No new model is automatically installed into an assistance experiment.
