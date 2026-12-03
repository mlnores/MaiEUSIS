# Recoverable engagement in the MAB actor

This experiment adds a recoverable latent response regime to the retained
member-specific actor. It tests random versus habitual lapse choices and
constant versus time-dependent entry into that regime. The purpose is to
measure whether these states help reconstruct choices, response times and
misses over 200 trials. **The states are model variables, not measured fatigue
or distraction labels.** The [frozen protocol](../deployment/mab-engagement/DESIGN.txt)
defines the full comparison. Earlier studies, TBS and application actors remain
unchanged.

## Conditions

| Condition | Added component |
| --- | --- |
| H | Archived reward-learning reference |
| `member` | Archived duration/member-specific persistence candidate |
| `status_timing` | One-state timing/status calibration control, no new choice policy |
| `random_constant` | Recoverable state with more uniform choices; constant entry rate |
| `random_time` | Same, with signed session-progress effect on entry |
| `habit_constant` | Recoverable state with greater previous-option repetition; constant entry rate |
| `habit_time` | Same, with signed session-progress effect on entry |

All new conditions retain the same H learning parameters and 36 member
coefficients. Reward feedback updates learning and set memory normally in both
states. This is a test of action/status/timing changes, **not reduced feedback
encoding or state-dependent learning rates**. The habitual regime adds
intermittent repetition beyond the existing reward learning and persistence.

## State dynamics and observations

There are engaged and lapse-prone regimes. With session progress
`x[t] = (t - 1) / 199 - 0.5`, transitions are:

```text
P(entry at t) = sigmoid(shared_onset + person_onset + time_slope * x[t])
P(recovery)   = sigmoid(shared_recovery + person_recovery)
```

The first-trial prior is `entry[1] / (entry[1] + recovery)`. Later priors
propagate the previous filtered posterior through these transitions. Constant
models fix `time_slope = 0`; time models permit either sign. Increasing fatigue
or deteriorating performance is never imposed. Trial index measures progress,
not physical elapsed time or cumulative fatigue across MAB and TBS sessions.

The engaged policy is the retained member policy. In the random regime,
`P_lapse = (1 - lambda) * P_member + lambda / 6`. In the habitual regime, replace
uniform choice with a point mass on the previous eligible response. After a
miss or unknown previous choice, that habitual component falls back to uniform.
All six probabilities remain normalised and positive.

The engaged timeout logit is the source shared-time head `a_i + b*x[t]` plus a
personal intercept adjustment. The lapse regime adds a nonnegative log-odds
shift. The personal adjustment lets the model recalibrate its marginal timeout
level rather than mechanically increasing it whenever a state is added.
Timeout masks can therefore differ between new models, while original H/member
arrays remain exact controls. Random uniforms are matched across conditions.

Recorded RT is lognormal. Its engaged log-mean is the existing H timing head
applied to **engaged member-policy entropy**; the lapse regime adds a signed
shift. Lapses may be faster or slower. The source log-scale stays fixed.
The one-state `status_timing` control estimates a shared RT mean shift and
personal timeout-intercept adjustments without a new choice mechanism.

The likelihood includes response status, an eligible choice and available RT.
Choice forecasts condition on responding and integrate both state probabilities
and state-specific response rates. Current RT is **not** an input to its own
choice forecast. After the decision, response status, choice and available RT
update the posterior used for the next trial. Missing RT is marginalised;
there is no future smoothing. Reward changes subsequent H/member values, but
is not an extra direct state emission.

## Parameters and fitting

Shared parameters are onset and recovery logits, lapse-mixture strength,
omission shift, RT shift and, when enabled, the time slope.

| Shared parameter | Prior mean | Prior SD | Bounds |
| --- | ---: | ---: | --- |
| Onset logit | `logit(0.02)` | 1 | −8 to 0 |
| Recovery logit | `logit(0.2)` | 1 | −5 to 2 |
| Lapse strength | 0 | 0.3 | 0 to 0.95 |
| Omission log-odds shift | 0 | 1 | 0 to 4 |
| RT log-mean shift | 0 | 0.35 | −1.5 to 1.5 |
| Onset time slope | 0 | 1 | −4 to 4; fixed zero in constant models |

Each participant has zero-centred onset, recovery and omission offsets, with
SDs 1, 1 and 0.5 and bounds −2.5 to 2.5. Transition logits sum shared and
personal terms. Nonnegative mixture/omission shifts anchor the lapse label;
the timing shift can have either sign. All-zero observable effects and omission
adjustment nest the original member policy.

Keep the original common 60 and five whole-person folds. At each cutoff, the
other 48 people supply population calibration. Their source H parameters and
timeout heads stay fixed. Their member coefficients adapt the archived pooled
member prior using the existing convex fitter and SD 0.25. Then fit shared
engagement parameters and all 48 personal offsets jointly under the stated
priors. The held-out target retains its source H/member parameters and adapts
only three engagement offsets with the other-fold globals fixed. No target-fold
record enters population learning, and profile labels never enter prediction.

The native C forward filter computes analytic sensitivities in nine local
coordinates and collects shared/personal gradients. A separate Python filter
uses direct probability-space recursion. Finite-difference gradient tests,
zero-effect nesting, prefix projection, and scalar/vector full samplers verify
the implementation. Source, compiler, flags, architecture and binary hashes
are frozen. The validated build uses macOS clang with `-O3 -dynamiclib
-Wl,-no_uuid`, without fast-math; another platform requires a corresponding
native build and a new manifest.

Attention fits use three fixed starts and L-BFGS-B, with a convergence-only
rescue and bounded numerical polishing. The nuisance control uses one start.
Projected gradient must be at most `1e-4`. At most 20 Newton polishing steps use
bounded finite differences of analytic gradients, eigenvalue damping and
backtracking. Numerical rescues never depend on downstream effect size.

## Validation and artifacts

Eight cutoffs, 25 through 200 in steps of 25, support primary forecasts 151–200
from prefix 150 and seven next-25 forecasts spanning 26–200. Choice, Brier,
RT, status, joint and expected-value diagnostics remain separate. Full-history
reconstruction uses full fits and is not future prediction.

There are 100 checkpoints: 40 training and 60 evaluation. The 4,520 new fitting
procedures comprise 1,920 training-member calibrations, 200 population state/
control fits and 2,400 target state/control fits. H and target member fits are
source reuse. Each of seven conditions generates 256 full tasks per person:
**107,520 condition trajectories** in 420 files.

Fresh tasks reset all states. A true latent Markov state is sampled, followed
by its joint state-specific status, choice and RT emissions. Observations
update the filter and ordinary feedback updates the fixed learner. All task,
choice, omission, timing and attention uniforms are matched. True simulated
states are evaluator diagnostics, never human observations or assistant inputs.
Save the eight earlier behavioural/set arrays, true simulated state, filtered
priors/posteriors, conditional choice probabilities and omission probabilities.

All 100 checkpoints, arrays/hashes and aggregates replayed exactly. The
independent audit passed all 4,520 objectives, including bounded optimality and
real-data off-optimum directional derivative checks, 3,360 forecast records,
420 full empirical filters, all 107,520 trajectory hashes/scores, 840 sampled
independent full fresh filters/state-transition paths and 1,470 aggregate means.
All **130 MAB tests** passed.

```bash
bash deployment/mab-engagement/run_study.sh
.venv/bin/python -B scripts/mab_engagement_audit.py
.venv/bin/python -B scripts/mab_engagement_diagnostics.py
python -B scripts/mab_engagement_figures.py
.venv/bin/python -B -m unittest discover -s tests -p 'test_mab*.py'
```

Results live in `reports/profile-fidelity-v2/mab-engagement-20261202/`.
`summary.json`/`REPORT.txt` report matched outcomes and conditional intervals.
`ENGAGEMENT_DIAGNOSTICS.json` contains explicitly model-derived occupancy,
fold-global parameter ranges and paired behavioural errors. `FIGURES.html`
is standalone. The manifest freezes numerical code/native build and input
hashes; verified matching resume reuses results and rejects mismatches.

## Measured result and interpretation

| Actor | Primary choice NLL | Rolling choice NLL | Primary RT NLL | Full-score MAE |
| --- | ---: | ---: | ---: | ---: |
| Member | 1.372635 | 1.472391 | 0.828724 | 1,641.4 |
| Timing/status control | 1.372635 | 1.472391 | 0.834465 | 1,633.4 |
| Random constant | 1.372635 | 1.472369 | 0.681384 | 1,658.4 |
| Random time | 1.372445 | 1.472389 | 0.732672 | 1,649.8 |
| Habit constant | 1.371700 | 1.469236 | 0.688014 | 1,656.6 |
| Habit time | 1.370183 | 1.468676 | 0.680341 | 1,637.9 |

Habit time improves rolling choice NLL by −0.003715 versus member, conditional
95% interval [−0.006158, −0.001154]. Its primary change is −0.002452
[−0.009671, +0.004845], still uncertain. Primary RT NLL improves by −0.148383
[−0.236766, −0.073875]; most joint-likelihood improvement comes from timing.

Score MAE changes by only −3.5 points versus member, interval [−27.2, +21.8].
The group gap is 653 versus 631 member and 2,070 observed. Constant habitual
lapses modestly improve switching error, but time-dependent habitual lapses do
not establish that improvement. Generated mean-RT MAE worsens substantially:
73.1 ms member versus 231.5 ms habit time. Better conditional RT likelihood
therefore does not establish better free-running timing fidelity.

All five full-fit random time slopes hit the negative bound −4. Four of five
habit time slopes also hit −4; one is positive, about 1.90. RT regime directions
also vary across folds, with some fast-state shifts at the negative bound.
The model is fitting heterogeneous response regimes, often concentrated earlier
in the session. These bounds and cross-fold differences limit identification;
they do not establish a general rise in fatigue. Familiarisation, strategies,
other unmodelled timing changes and actual distraction remain possible accounts.

Keep the retained duration/member actors unchanged. Preserve habitual engagement
as a research direction, not a validated replacement or a direct fatigue
measurement. All intervals are exploratory, unadjusted and conditional on fits
from an already examined cohort. They omit parameter/model-selection uncertainty.
There is no separately refitted IID-lapse control, no joint refit of existing
H/member/timing parameters, and no direct attention or fatigue labels.

[Detailed findings](../reports/profile-fidelity-v2/mab-engagement-20261202/FINDINGS.txt)
and [figures](../reports/profile-fidelity-v2/mab-engagement-20261202/FIGURES.html)
separate prediction, generated behaviour and the unresolved reversal.
