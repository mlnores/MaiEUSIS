# Assistant-only empirical TBS observer test

Run from the repository root with the frozen `.venv`; no API or synthetic session
is needed. The source is the verified full TBS empirical cohort, not a workbook.

```bash
.venv/bin/python -B -m unittest discover -s deployment/tbs-observer-streak -p 'test_*.py' -v
.venv/bin/python -B -u deployment/tbs-observer-streak/observer_study.py --output-dir reports/tbs-observer-streak/run-20261204-v2 --workers 3
```

Preparation copies data and source, then fits/evaluates the three fixed temporal
windows and numerically replays every result. Resuming requires unchanged code,
inputs, design and numerical environment. Keep the output manifest and snapshots.
After preparation, the archived driver may be used for a later unchanged resume:

```bash
.venv/bin/python -B -u reports/tbs-observer-streak/run-20261204-v2/provenance/package/deployment/tbs-observer-streak/observer_study.py --output-dir reports/tbs-observer-streak/run-20261204-v2 --workers 3
```

For inspection, read status.json, REPORT.txt and summary.json. Verified completion
requires complete/verified=true and VERIFICATION.json with all three cutoffs
replayed. `assistant-observers.json` exports candidate assistant coefficients
for all60 people, with frozen prefix128 fits and other-fold population priors.
It does not replace a synthetic profile or select an intervention policy.

Synthetic actors, the moderate MAB score generator and prior support bundles
remain unchanged. Source data lack historical offers: this is a marginal
next-choice comparison, not evaluation of offer-specific predictions or support
efficacy. See DESIGN.md for estimands, missingness and chronological safeguards.
