# Paired assistant TBS outcome experiment

From the project directory, with the frozen `.venv` and verified retained inputs:

```bash
.venv/bin/python -B -m unittest discover -s deployment/tbs-observer-policy -p 'test_*.py' -v
.venv/bin/python -B -u deployment/tbs-observer-policy/policy_study.py --stage prepare --output-dir reports/tbs-observer-policy/run-20261204
.venv/bin/python -B -u reports/tbs-observer-policy/run-20261204/provenance/package/deployment/tbs-observer-policy/policy_study.py --output-dir reports/tbs-observer-policy/run-20261204 --workers 4
```

Preparation verifies the completed empirical observer study and retained actor
input receipt, then copies the frozen assistant export and participant inputs.
The archived driver performs preflight, all 360 jobs, summary and full replay.
Repeat its command to resume unchanged checkpoints. A verified completed run is
hash-checked and reused. Keep a normal Terminal open for a long local run;
tool-managed background processes may not survive the assistant turn.

For a separate engineering run, add `--engineering` to preparation and execution
and use `reports/tbs-observer-policy/engineering-20261204`. It covers four existing
profile fixtures and one repeat, with all controls. It does not estimate efficacy.

Inspect `status.json`, `REPORT.txt` and `summary.json`. Complete success requires
`status=complete`, `verified=true`, 360 jobs, and `full_jobs_replayed=360` in
`VERIFICATION.json`. During replay, completed_jobs remains 360. Coordinator locks
and advancing logs indicate activity; a saved running flag alone is insufficient.

Neither participant generators nor assistant coefficients are refitted. This
study changes the raw TBS observer only, retaining the existing proactive gate
and own-evidence response assumptions. See DESIGN.md for the comparisons,
duplicated-control interpretation, offline clocks and adverse-movement definition.
