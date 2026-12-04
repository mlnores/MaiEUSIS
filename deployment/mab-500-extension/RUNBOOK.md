# Separate MAB continuation to 500 trials

This continues the same 60 participants and six paired repetitions in A/C/D/E/F.
It runs MAB only, using the retained moderate score participant and combined
observer. Generic support continues every 20 trials; personalised support keeps
the original risk gate and cooldown, a ten-prompt cap through 200 and a 25-prompt
full-session cap. See DESIGN.md for the explicit out-of-calibration assumptions.

The original pilot, numeric report and MAB/TBS visual report are unchanged.
Output is `reports/mab-500-extension/20261204/report.html`, a separate standalone
offline page. Plotly is embedded and no server or network is required.

## Numerical run and verification

From the project directory, with the frozen numerical environment:

```bash
.venv/bin/python -B -u deployment/mab-500-extension/study.py --stage all
```

The default scientific source is the verified original proactive-style pilot at
`reports/proactive-style-pilot/local-20261203 T 155026 Z`. A fresh output is prepared
once; rerunning the command resumes sealed checkpoints. Use a new empty
`--output-dir` for a new independent output, not the original source directory.
Default four single-threaded workers; `--workers` can adjust concurrency.

Preparation verifies the source and snapshots only explicit code and inputs,
excluding runtime data directories. Four predefined development fixtures run
first, including ignored-assistance controls. Scientific execution consists of
360 checkpoints, five 500-trial sessions per checkpoint. Every original first 200
row/forecast/cue is compared exactly; all 360 jobs are fully rerun numerically.
Only successful replay produces `verified: true` and a VERIFICATION.json receipt.

To inspect progress:

```bash
cat reports/mab-500-extension/20261204/status.json
tail reports/mab-500-extension/20261204/run.log
```

The log filename applies when stdout is redirected there. A completed simulation
has 360 jobs,1,800 sessions,500 trials per session and verified=true. This includes
900,000 primary trial positions, plus preflight and independent numerical replay.

## Paired analysis and offline page

```bash
.venv/bin/python -B -m unittest discover -s deployment/mab-500-extension -p 'test_*.py' -v
.venv/bin/python -B -u deployment/mab-500-extension/summarize.py
python 3 -B deployment/mab-500-extension/render_report.py
node deployment/mab-500-extension/test_html.cjs reports/mab-500-extension/20261204/report.html
python3 -B deployment/mab-500-extension/verify_report.py
```

Numerical preparation uses frozen numpy 2.5.4/scipy 1.18.1. Rendering uses the
separate installed reporting Python and Plotly 5.24.0, without recomputing the
research statistics. Summary analysis reads only verified saved trial data.
Results.json and ANALYSIS.json bind numeric outputs, code and simulation receipt;
HTML_DERIVATION.json binds the rendered page, its data and plotting version.
QUALITY.json records identical aggregation replay, controller and boundary tests,
and preservation of the earlier HTML page. Run summarize.py twice (rendering
between the two runs) before verify_report.py to check aggregation replay.

The page has 11 charts:500-trial cumulative and late-only curves; disjoint-window
gain per trial; final 100-trial paired intervals; profile endpoint and late-only
heatmaps; participant late-only heatmap; endpoint/late help–tie–loss bars; actual
delivery timing; and prompt dose. Profile, curve focus, absolute/paired view,
contrast and confidence-band controls are checked over 120 combinations. Numerical
values for the original 200-trial curves and bands are reproduced independently.
Browser screenshot verification was unavailable; controller tests are not a
substitute for a rendered browser inspection.

The six repetitions are averaged within each person before 20,000 paired
participant-bootstrap draws. All comparisons retain native MAB reward units.
Checkpoints 200/300/400/500, all post 200 gain, three late 100-trial intervals and
late-versus-early gain per trial are reported separately. Pointwise intervals
are exploratory, unadjusted and conditional on the fitted/assumed models.
Longer-task gains do not establish human fidelity or efficacy beyond 200 trials.
