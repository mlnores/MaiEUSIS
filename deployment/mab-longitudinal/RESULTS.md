# Persistent MAB observation: verified comparison

Same 60 people, six ordered 500-trial sessions in A/C/D/E/F. Moderate participant,
combined observer and own-evidence response retained. Only public participant
calibration persists; task values, streaks, beliefs, advice and warmup reset each
session. Uptake stays at .6. Original resetting-observer runs remain unchanged.

All 60 full participant chains replayed exactly, including 1,800 new closed-loop
sessions, 1,800 fixed-trajectory prediction audits and all calibration fits.
All 300 first sessions match their original trajectories/forecasts/cues, and all
1,080 A/C/D action/RT paths remain identical across sessions. Source endpoints
and all 20 original overall/profile paired mean/CI comparisons reproduce.

## The observer improves

Primary evaluation averages sessions 2–6 within person. On identical saved
silent-response choices:

| Condition | NLL change [95% CI] | Accuracy change, percentage points [95% CI] |
|---|---:|---:|
| E personalised direct | -0.1508 [-0.1998, -0.1072] | +7.16 [4.99, 9.54] |
| F personalised Socratic | -0.1514 [-0.2005, -0.1076] | +7.23 [5.06, 9.62] |

NLL also improves for A/C/D shadow calibrations (about -0.15 nats/response) and
Brier decreases in every condition (about -0.053). E/F NLL improves for 59/60
individual means; accuracy improves for 55/60 in E and 51/60 in F. These are
forward predictions from past completed sessions, not in-sample fit scores.
The fixed trajectories ensure this is not merely a change in evaluated choices.

Prediction gains appear by session 2 and remain present in later sessions;
performance is not strictly monotonic. For E, session-2 NLL change is -0.1325
and session-6 is -0.1687. Session number also changes prespecified task seeds,
so this is not a controlled dose-response estimate of additional observations.

All four profile groups have above-zero E/F accuracy intervals and below-zero
NLL intervals. E accuracy gains are approximately +1.77 pp in MAB-specialised,
+10.47 pp in TBS-specialised, +7.71 pp in Dual-regime and +10.85 pp in
Low-expression. These are exploratory subgroup results with sizes 20/23/10/7.

## A reward improvement is not established

Persistent minus resetting observer, reward points per session, sessions 2–6:

| Condition | Mean change | 95% paired participant-bootstrap CI |
|---|---:|---:|
| E personalised direct | +34.0 | [-113.675, 186.667] |
| F personalised Socratic | -4.0 | [-98.342, 88.000] |

Across all six sessions the changes are +28.33 [-94.73, 155.56] for E and
-3.33 [-81.95, 73.33] for F. No separate profile's primary E/F reward interval
excludes zero. E is positive for 33/60 individual means and negative for 27;
F is positive for 29, tied for 3 and negative for 28.

Net prompt changes are small: +0.070 per session for E and -0.020 for F over
sessions 2–6; both intervals include zero. Actual timing changes substantially
(roughly 10–13 trial positions per session have different prompt flags), so
similar counts do not imply identical intervention schedules.

The new all-six E-A mean is +333.61 [204.72, 462.23] points; F-A is +58.89
[-66.39, 180.28]. These show the policy outcomes, not the incremental value of
persistence. The latter requires the persistent-minus-reset comparison above.
Generic C/D and unassisted A outcomes remain unchanged.

## Interpretation

Keep this as a better forecasting candidate; do not claim a proven improvement
in intervention effectiveness or replace the resetting reference on that basis.
The calibration learns stable participant differences from public observations,
but selecting a useful prompt also depends on public value estimation, the gate
and the assumed response to advice. This experiment does not isolate which of
those limits reward improvement.

Intervals use 20,000 paired participant-bootstrap draws preserving whole chains.
They are exploratory/unadjusted and omit fitted-model/response uncertainty.
These are synthetic 500-trial projections, not human efficacy or empirical
validation beyond the original 200-trial calibration horizon.

Separate offline page: `reports/mab-longitudinal/20261204/report.html`.
DESIGN.md gives the frozen protocol; RUNBOOK.md gives execution and verification.
