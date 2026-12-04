# Longitudinal MAB participant calibration

Run the same 60 people through six successive 500-trial MAB sessions in each of
A/C/D/E/F. The participant and task reset as in the earlier experiment; the
assistant retains a small public participant calibration between sessions. See
DESIGN.md for the frozen coefficients, penalties, information boundary and
evaluation protocol. Original source code and prior reports are unchanged.

## Numerical execution

```bash
.venv/bin/python -B -m unittest discover -s deployment/mab-longitudinal -p 'test_*.py' -v
.venv/bin/python -B -u deployment/mab-longitudinal/study.py --stage all
```

Default source is the verified resetting-observer 500-trial experiment at
`reports/mab-500-extension/20261204`. Default output is the separate
`reports/mab-longitudinal/20261204`. Four single-threaded workers process whole
participant chains; sessions of one person/condition are strictly chronological.
Only different participants run concurrently. No network or LLM service is used.

Four predefined development chains precede the full run. There are 60 scientific
jobs, each containing 30 closed-loop sessions and 30 fixed-path forecast audits.
New closed-loop execution comprises 1,800 sessions and 900,000 trial positions.
Fixed-path audits regrade 1,800 original recorded sessions without generating
new choices or outcomes. All 60 chains, fits and audits are independently rerun.
Numerical verified=true is set only after every complete chain replays exactly.

Use the same command/output directory to resume complete atomic checkpoints.
Interrupted participant chains are recomputed from their first session; there
is no risk of starting session 6 before sessions 1–5. Do not edit frozen numeric
files or DESIGN.md after preparation. Use a fresh output directory for a new
protocol; never overwrite the resetting-observer source.

```bash
cat reports/mab-longitudinal/20261204/status.json
tail reports/mab-longitudinal/20261204/run.log
```

The log filename applies if stdout was redirected there. Final status has
completed_jobs=60, verified=true, 1,800 closed-loop sessions and 1,800 fixed-path
audits. The independent replays are additional verification, not new people.

## Analysis and the separate HTML report

```bash
.venv/bin/python -B -u deployment/mab-longitudinal/summarize.py
python3 -B deployment/mab-longitudinal/render_report.py
.venv/bin/python -B -u deployment/mab-longitudinal/summarize.py
python3 -B deployment/mab-longitudinal/verify_report.py
```

The second summary independently reproduces all numeric outputs after the first
render; verify_report.py compares their hashes and runs unit/controller checks.
Research calculations use the frozen `.venv`; rendering uses the separate
installed Python with Plotly 5.24.0. No plotting dependency is added to research
requirements. `results.json`, ANALYSIS.json, HTML_DERIVATION.json and QUALITY.json
record the provenance and checks.

Open `reports/mab-longitudinal/20261204/report.html` locally. Its 12 plots are
self-contained and offline: session-by-session policy effects, gains over A,
prompt dose, help/tie/loss, identical-choice forecast quality, profile and person
heatmaps, accumulated evidence and calibration coefficients. Profile, condition,
prediction measure and uncertainty controls are checked over 150 combinations.
Hover or export SVG from each chart. Browser screenshot verification was
unavailable; controller/numeric checks are not a rendered-browser inspection.

Primary reward outcomes are E/F persistent-minus-reset session reward averaged
within person over sessions 2–6. Fixed-path primary prediction outcome is NLL
change over sessions 2–6. Each person's full six-session chain stays intact in
20,000 paired participant-bootstrap draws. Accuracy is displayed in percentage
points; NLL and Brier retain their own units. Prediction gain alone is not reward
gain, and synthetic effects do not establish human efficacy or fidelity beyond
the original 200-trial calibration horizon.
