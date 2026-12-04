# Consolidated paired support report

The main sources are the verified moderate/combined MAB pilot and the latest
TBS proactive current-observer study. No simulation or parameter fitting is run.
The historical TBS fixed-clock E/F and challenger are explicitly separate
sensitivities. Keep MAB reward and TBS attainment in separate native units.

From the project directory:

```bash
.venv/bin/python -B -m unittest discover -s deployment/paired-support-report -p 'test_*.py' -v
.venv/bin/python -B -u deployment/paired-support-report/build_report.py --stage all
```

Use a new `--output-dir` if an extraction already exists. To regenerate report
tables from an existing extraction, after verifying the same sources:

```bash
.venv/bin/python -B -u deployment/paired-support-report/build_report.py --stage report
```

Default output: `reports/paired-support-comparison/20261204/`. Open report.html
locally for profile/comparison filters and individual effects. REPORT.md and the
tracked deployment RESULTS.md contain complete primary/profile text tables;
results.json includes all ten paired contrasts, secondary raw TBS scores,
matched-clock/response controls, sensitivities and exploratory profile interactions.

DERIVATION.json binds source manifests, verification receipts, exact code and
generated-file hashes. It records that no new simulations were performed. The
integer endpoint extraction reproduces 120 available source group means and
checks TBS shared A/C/D signatures in 1,080 participant/repeat/condition worlds.
Bootstrap intervals are regenerated using common report resamples; small changes
from an earlier study's interval endpoints are expected when its seed differed.

The source studies and frozen protocols are read only. Full fitting/response
uncertainty and human intervention efficacy are outside this reconstruction.
