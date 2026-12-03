# MAB score-prioritised reconstruction

This experiment makes full-score fidelity an explicit calibration target,
accepting possible losses in behavioural fidelity. It reconstructs the known
60 participants; it does not predict an unseen person's score. The
[frozen protocol](../deployment/mab-score-priority/DESIGN.txt) defines the
comparison, which is separate from the retained duration/member actors.

## What the actor changes

The existing member policy continues learning from its own generated feedback.
A new preference mixes its probabilities with one fixed option:

```text
P_score(option | history) = (1 - weight) * P_member(option | history)
                         + weight * I(option == anchor)
```

The anchor is one of the six task options. Its weight is constant throughout a
session. Calibration selects both from simulated score outcomes. It does not
use profile labels, a desired group ordering or actual hidden task reversals.
At runtime the policy receives its own chosen rewards and ordinary member
memory, not future or unchosen payoffs. It does not chase a live score deficit.

Rewards, probability changes, timeout penalties and score accumulation follow
the original task. Calibration changes choices rather than rewriting the points
reported by the environment. The original source H/member parameters and
shared-time omission head stay fixed. All models share timeout uniforms/masks;
RT follows the existing entropy-dependent head applied to the mixed policy.

Weight zero reproduces the retained member actor exactly. Weight remains at
most 0.99, preserving positive probability for all six options and finite choice
loss. On the same history the one-step total-variation distance from the member
policy is at most the weight. Changes in feedback can produce larger cumulative
trajectory differences.

## Conditions and objectives

| Condition | Maximum weight | Calibration objective |
| --- | ---: | --- |
| `member` | 0 | Fixed reference |
| `mild` | 0.25 | Absolute error in simulated mean final score |
| `moderate` | 0.50 | Absolute error in simulated mean final score |
| `score_mean` | 0.99 | Absolute error in simulated mean final score |
| `score_run` | 0.99 | Mean absolute error of individual simulated final scores |

For person `i`, the target is their already observed full-task total `S_i`.
The mean-score objective is `abs(mean_runs(score) - S_i)`. The per-run objective
is `mean_runs(abs(score - S_i))`. These are different losses: a generator can
have the correct average while producing overly variable individual runs.

Calibration uses 256 fixed common streams per person. The initial grid contains
the member reference plus all six anchors crossed with weights 0.05, 0.1, 0.15,
0.2, 0.25, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95 and 0.99. Each of the four conditions
selects its best coarse candidate. Nine weights on that anchor refine a ±0.05
interval, clipped to its cap. Deduplicate the union and score all additions on
the same calibration streams. Each condition then selects its best eligible
candidate from the union. Ties prefer smaller weight, then lower option index.
There is no outcome-driven extra refinement or validation-based selection.

A native score-only simulator makes grid evaluation practical. Environment
payoffs are pre-generated under matched task streams, but the policy reads
only the chosen arm's current reward. Native and Python vector/scalar complete
paths are checked for all anchor types and several weights. Source, compiler,
architecture and binary hashes are frozen; the validated native build uses
macOS clang without fast-math.

## Independent simulation validation

Calibration and evaluation are separate checkpoint stages, with different seed
keys: `score-calibration-20261203` and `score-validation-20261203`. Evaluation
uses **1,024 new full tasks per person and condition**, retaining every run.
No inconvenient outcome is rejected and no favourable random seed is selected.
The calibration stage cannot inspect evaluation results.

Across five conditions and 60 people, evaluation contains **307,200 condition
trajectories** in 300 files. The number of calibration trajectories depends on
the deterministic deduplicated grid and is reported exactly. There are 120
checkpoints: 60 calibration plus 60 evaluation. No new H/member model fitting
is performed. Engineering covers four fixed development fixtures with 16
calibration and 16 evaluation streams each, for eight checkpoints and 320
validation trajectories.

The primary endpoint remains the earlier individual mean-score MAE. Additional
endpoints are per-run score MAE, within-person score SD, probability of landing
within 500/1,000 points of the target, pooled cohort score SD and Wasserstein
distance, and the Dual–Low gap. Report full-history choice NLL/Brier, generated
switching, post-gain staying, colour, omissions and RT errors as tradeoffs.
Quarter/cumulative score errors diagnose whether endpoint matching conceals
wrong temporal patterns.

**Historical choice diagnostics are not prospective forecasts.** Both the source
parameters and new target score use the full human history. Independent random
seeds validate a calibrated generator's Monte Carlo behaviour; they do not make
the human outcome an independently held-out observation.

## What score matching establishes

A successful calibration shows that the original stochastic task can generate
more accurate endpoint summaries after fitting an explicit score objective.
It does not establish that the resulting strategy resembles the participant's
strategy. Many different behaviours can produce the same total. Static
preferences may substantially distort adaptation and responsiveness.

Each participant contributes one realised total, which contains reward luck as
well as decision quality. Fitting the simulated mean to that total can encode
luck as a profile characteristic. It may also overdisperse the repeated-run
cohort distribution by treating realised differences as differences in personal
means. That is why per-run and population distribution diagnostics accompany
mean-score MAE.

If the Dual–Low gap becomes closer to observed after fitting individual totals,
that is a calibration outcome. It is not independent evidence that the earlier
reversal mechanism has been explained. Assistance efficacy is not tested, and
neither a score-first generator nor its static preference is automatically
exported into the application or earlier assistance pilots.

## Reproduction and verification

```bash
bash deployment/mab-score-priority/run_study.sh
.venv/bin/python -B scripts/mab_score_priority_audit.py
.venv/bin/python -B scripts/mab_score_priority_diagnostics.py
python -B scripts/mab_score_priority_figures.py
.venv/bin/python -B -m unittest discover -s tests -p 'test_mab*.py'
```

Results live in `reports/profile-fidelity-v2/mab-score-priority-20261203/`.
The manifest freezes target/parameter provenance, numerical/native code and
seed roles. Every calibration score/selection, evaluation array/hash and
aggregate must replay exactly before complete/verified status. Matching
verified resume reuses results and rejects code, input, package, native or
mode changes.

The independent audit reconstructs candidate grids, refinement, ties and
objectives; checks source target/parameter bindings and disjoint seed roles;
compares every selected calibration replicate's choices/scores between native
and Python implementations; checks all evaluation hashes/scores, historical
probabilities and sampled full independent task/choice/RT/episode paths.
`SCORE_DIAGNOSTICS.json` contains saved-output preference/temporal diagnostics.
`FIGURES.html` is standalone. Supplementary artifacts have separate bindings
from the frozen scientific comparison.

Intervals use 20,000 paired complete-person bootstrap draws, seed 20261203,
conditional on calibration. They remain exploratory/unadjusted and omit fitting,
selection and uncertainty about each person's true repeated-task mean. The
retained behaviour-oriented actors remain available as controls.

## Measured result and use

The score objective produces a large improvement on the separate evaluation
streams:

| Variant | Individual mean-score MAE | Per-run score MAE | Historical choice NLL |
| --- | ---: | ---: | ---: |
| Member reference | 1,643.1 | 2,509.2 | 1.3585 |
| Mild, cap 0.25 | 400.4 | 1,860.7 | 1.4100 |
| Moderate, cap 0.50 | 200.8 | 1,782.3 | 1.4558 |
| Mean-score, cap 0.99 | 140.2 | 1,714.8 | 1.7362 |
| Per-run, cap 0.99 | 553.8 | 1,481.6 | 2.5682 |

Moderate reduces the earlier primary score-fidelity error by **87.8%**, paired
conditional 95% difference [−1,764.9, −1,133.3] points. Per-run error falls
29.0%. Its choice NLL increases 7.2%, and switching-rate MAE rises from 0.0257
to 0.0695. Strong mean fitting buys another 60.7 points of mean-score accuracy
at substantially greater choice/switching cost. Moderate is therefore a useful
outcome-first compromise; the best per-run objective is a different variant.

The full score distribution is a separate concern. Observed cohort score SD is
2,608.7; pooled generated SD is 2,663.0 member, 3,339.2 moderate and 3,404.1
strong mean fitting. Marginal Wasserstein distance also worsens. Individual
mean fidelity improves while population score-distribution fidelity deteriorates.
The moderate Dual–Low gap reaches 1,841 versus 2,070 observed, but this agreement
is downstream of fitting individual totals and is not an independent reversal
repair.

Keep these as score-controlled alternatives alongside the retained behaviour
actor. The scientific question has changed from recovering choices to
reproducing a known endpoint. This is a legitimate reconstruction objective,
but the improvement is not evidence of unknown-score human prediction or of a
better model for support responsiveness.

All 120 checkpoints and aggregates replayed exactly. The frozen grid contains
5,462 candidates across 60 people, producing 1,398,272 calibration trajectories;
evaluation contains 307,200 trajectories. All 135 MAB tests passed. Detailed
conditional intervals, distributional costs and temporal diagnostics are in the
[findings](../reports/profile-fidelity-v2/mab-score-priority-20261203/FINDINGS.txt)
and [figures](../reports/profile-fidelity-v2/mab-score-priority-20261203/FIGURES.html).

The independent audit passed 60 calibration bindings, 300 independent finite-grid
selections, 52,992 complete selected calibration trajectories checked between
native/Python choices and scores, 300 historical choice records, all 307,200
validation hashes/scores, 600 complete independent validation paths and 840
aggregate means. Code/native/package/input/manifest/mode guards and matching
completed resume passed. No application or assistance-pilot actor was changed.
