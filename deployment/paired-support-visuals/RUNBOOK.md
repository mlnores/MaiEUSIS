# Offline paired MAB and TBS visual report

Open `reports/paired-support-comparison/20261204/visual_report.html` locally.
It embeds Plotly and its data, needs no server or network connection, and has
seventeen charts in each selected view:

- Recorded task-progress lines, with paired change or absolute outcome views.
- Profile and participant effect heatmaps in separate task-native units.
- Paired confidence-interval plots and improvement/tie/loss bars.
- Proactive E/F delivery-timing maps and prompt-exposure bars.
- Within-participant mean-outcome ranks, splitting ties across occupied slots.
- A separate secondary TBS cumulative raw-score curve.

Profile selection updates cohort figures. Participant focus changes only the
progress lines and removes the cohort bootstrap band. Toolbar buttons export
individual figures as SVG. Hover reveals exact values, intervals and counts.

## Numerical preparation

From the project directory, after building the consolidated numeric report:

```bash
.venv/bin/python -B -m unittest discover -s deployment/paired-support-visuals -p 'test_*.py' -v
.venv/bin/python -B -u deployment/paired-support-visuals/prepare_visual_data.py
```

This verifies the original source receipts and reads the saved trials from
720 participant/repetition/task worlds: 3,600 retained primary sessions. It
never runs a task environment or refits a model. TRAJECTORIES.json.gz contains
the integer recorded progress and prompt positions. If that cache already
exists, preserve it and use `--reuse-trajectories` to regenerate the summaries.

The frozen research Python computes all means and bootstrap bands. TBS running
attainment starts at completed block1; block0 has no defined attainment rate.
The final multiplier applies only when the final gamble succeeds. All150
mean/interval endpoint checks reproduce the consolidated numeric report, with
maximum numerical difference below1e-7. Bands are pointwise participant-bootstrap
intervals, not simultaneous bands or uncertainty about fitted human behaviour.

## Rendering

Use the separate reporting Python that already has Plotly5.24.0 installed:

```bash
python3 -B deployment/paired-support-visuals/render_visual_report.py
```

The research `.venv` requires no additional plotting dependency. Rendering reads
the sealed VISUAL_DATA.json and results.json; it does not recompute the research
statistics. VISUAL_DERIVATION.json records source/data/code/output hashes,
renderer versions and the numerical audit. The original table report, its
derivation receipt and all simulation results remain unchanged.

Functional validation uses the installed Node runtime and no additional modules:

```bash
node deployment/paired-support-visuals/validation/test_controls.cjs reports/paired-support-comparison/20261204/visual_report.html
```

It compiles the bundled Plotly/controller scripts, tests160 control combinations,
checks all17 figure configurations, selected endpoints and separate task scales,
and confirms no external script dependency. Browser screenshot inspection was
unavailable during generation: the headless process did not start and the
computer-use browser host was unavailable. No visual browser inspection is claimed.
