# Proposed full-cohort MAB/TBS pilot

Prepared 18 November 2026. Implementation protocol for the next compute-01 experiment, with receptiveness
fixed at .60. No new scientific run has been launched.

## Objective and cohort

Compare A, C, D, E and F in both tasks across every exported individual actor,
preserving all four original profile groups. Use the existing full-data actor
reconstruction export `participants.all.json`, not a new fit or a training-only
actor export. It contains 62 distinct actors:

| Original profile | All actors | Development | Evaluation |
| --- | ---: | ---: | ---: |
| MAB-specialised | 21 | 4 | 17 |
| TBS-specialised | 24 | 4 | 20 |
| Dual-regime | 10 | 4 | 6 |
| Low-expression | 7 | 4 | 3 |
| Total | 62 | 16 | 46 |

These are 62 participant-specific models, not 62 independently defined profile
categories. Preserve original labels and the development/evaluation split.
The evaluation 46 are primary for assessing the already-developed policy; the
full 62 are the requested descriptive cohort; the development 16 are reported
separately. The original profile classification and full-data actor fits used
historical cohort data: this split is not prospective independent human validation.
Do not tune the policy or select favourable scenarios after reading evaluation results.

## Conditions and frozen implementation

| Condition | Assistance |
| --- | --- |
| A | Unassisted control |
| C | Generic direct recommendation |
| D | Generic Socratic comparison/question |
| E | Personalised direct recommendation |
| F | Personalised Socratic comparison/question |

Use the current policy-0.8 and current single-response processing rule, frozen
with source/dependency hashes before evaluation. Personalisation uses observed
calibration and public in-session behaviour. It may attenuate or suppress
assistance; the existing bounded upward adjustment is TBS-only. No new MAB
upward rule is introduced by this comparison. Conclusions about differences
between tasks must acknowledge that task-specific scheduling/content differ.
No extra reference/proactive/dose-matched arms are added to this five-condition
pilot; the completed proactive pilot supplies that separate comparison.

Task ranking and recommendation/comparison warrants remain shared where defined.
The assistant must not receive true actor parameters, original profile group,
assigned receptiveness, evaluator-only hidden probabilities or future outcomes.
No refitting, expanded memory variants or live LLM response generation is planned.

## Repeated-measures design

Every actor completes both tasks and every condition. Receptiveness is fixed at
**rho = .60**, as requested on 18 November 2026. Use three independent matched
repetitions; there is no receptiveness sweep. Apply the same coefficient to both
styles and both tasks. Preserve each actor's empirical baseline omission rate;
additional reactance, distraction and assistance-induced omission coefficients
stay zero.

Full protocols:

- MAB: 200 comparison trials per condition.
- TBS: 192 comparison trials, eight choices per block and 24 target blocks.

For each actor/repetition create one full unassisted MAB calibration and one full
unassisted TBS calibration. Give all conditions the same calibration context;
only E/F use the relevant task's participant posterior. Reuse those frozen
calibrations across all five conditions at the one fixed response setting.
This gives 372 logical calibration sessions (186 actor/repetition pairs x two
tasks). The implementation must preserve that equivalence if isolated workers
materialise duplicate copies; duplicate copies are not independent observations.

Reset actor experience and online assistance history at each comparison.
No assisted condition inherits another condition's choices, outcomes or uptake.
Use common random-number streams keyed by actor, repetition, task, trial and
event type; condition and rho must not enter those keys. Calibration and comparison
streams are separate. Divergent choices can produce divergent later states and
outcomes despite matched underlying random streams.

Task/condition ordering cannot cause fatigue or carry-over under this synthetic
reset design. A later human study would require a separate counterbalancing plan.

## Planned size

62 actors x 2 tasks x 5 conditions x 3 repetitions at rho=.60:

- 1,860 full comparison sessions: 930 per task.
- 186,000 MAB comparison trials.
- 178,560 TBS comparison trials.
- 364,560 comparison trials in total.
- 372 logical calibration sessions, containing 72,912 additional trials.
- 2,232 logical sessions and 437,472 trials including calibration.

A natural execution unit is one actor/repetition, containing two calibrations
and ten comparisons: 186 work packages, each with 12 logical sessions. Use one
process pool capped at 64 workers and one numerical thread per worker. Checkpoint
completed sessions within a work package so an interruption does not require
repeating an entire long package. Measure a small full-protocol batch before
estimating runtime or choosing the final concurrency. No hardware change is
prescribed by this design.

## Outcomes and paired contrasts

Keep task-native primary outcomes separate:

- MAB: total reward points over 200 trials; mean reward per trial is an equivalent
  presentation of the same outcome.
- TBS: target blocks attained / 24; report paired differences in percentage points.
  Multiplied final-block score is secondary, not interchangeable with target success.

For both tasks record delivered prompt count/rate, silent trials, timing,
omissions and, where applicable, bonused deliveries and bounded overrides.
Prompt counts describe frequency, not subjective burden, trust or comprehension.

Prespecify paired contrasts within each actor, task and response setting:

1. Assistance benefit: C-A, D-A, E-A, F-A.
2. Personalisation: E-C and F-D.
3. Assistance style: D-C and F-E.
4. Exploratory style-by-personalisation interaction: (F-D)-(E-C).

Average the three matched repetitions within each actor first. Then summarise
actor-level effects for each original profile and separately for evaluation 46,
development 16 and the full 62. Repetitions are Monte Carlo replications, not new
participants. Derive better/same/worse target labels from exact integer target
count differences summed over repetitions; avoid float-sign classifications.

Show actor-weighted pooled means with their actual profile proportions. An
additional equal-profile macro-average is useful, but label its weighting and
keep it separate. Never sum or directly average raw MAB reward and TBS percentage
points into an overall assistance score.

Report paired effect sizes and distributions, with optional actor-level bootstrap
intervals that preserve each actor's repeated observations. Such intervals remain
conditional on the reconstructed cohort and fixed fitted parameters; they do not
cover actor-fit uncertainty or establish population-level human benefit. Profile
interactions are exploratory, especially for the three evaluation actors in
Low-expression. Do not select a winning policy based solely on a pooled mean.

## Integrity checks and report

Before the full run, freeze the actor export, profile/split registry, policy,
random-seed scheme, response settings, metrics and software versions. Validate
an end-to-end engineering run with both tasks and every condition; a trial-capped
engineering check cannot count as completed scientific data.

Independently reconstruct the 372 unique actor/repetition/task unassisted
comparison trajectories and check all 372 fresh A sessions against them.
Verify calibration equality across conditions/settings, numerical keyed execution,
complete 200/192-trial protocols, and the assistant/evaluator information boundary.
Preserve source hashes and compact public decisions/calibrations/evaluator
records for audit and export; avoid retaining every full graph in RAM or on disk.
Report 1,860 comparisons and all cohort/profile cells explicitly, including losses.

The visual report should contain task-specific condition means and paired effects,
four-profile panels with actual denominators, evaluation/development/full-cohort
views, all 62 individual actors, prompt-frequency/benefit comparisons, and separate
TBS score plots. The existing completed pilots remain historical references;
new comparisons use newly generated matched sessions rather than pooling old runs.

## Completed run and derived report — 19 November 2026

All 186 scientific work packages completed, with 1,860 comparisons and 372
calibrations. The frozen export was checksum-verified and replayed locally:
364,560 comparison trials, 72,912 calibration trials, 372 independent A controls
and 274,142 candidate public-model/timing checks. Discrete outcomes match exactly;
cross-platform floating differences stay below 1e-12. The original runtime,
deployment bundle and raw export were not changed for reporting.

The [visual report](../../socratic_prototype/data/full_cohort_report_20261119/full_cohort_report.html)
and [written results](../../socratic_prototype/data/full_cohort_report_20261119/summary.md)
retain the primary evaluation 46, development 16 and full-cohort 62 scopes.
All nine predefined contrasts, 62 actor cards, profile denominators, prompt counts
and separate TBS secondary-score views are included. Optional intervals use
10,000 paired actor resamples stratified by original profile, conditional on fixed
fits and group sizes; they omit fit uncertainty and multiplicity adjustment.
Equal-profile macro means remain separate from actor-weighted primary means.

The report also includes four separate MAB–TBS score-plane plots per cohort
scope, one for A to each of C/D/E/F. Dropdowns show the four profile-group means,
individual actors, or both. Coordinates use three-repetition mean MAB total
reward and multiplied TBS score (secondary), with common ranges across conditions
and scopes within each view. Open circles mark A and arrowheads mark assisted
endpoints. Both group and individual coordinate tables are exported. These paths
compare separate task sessions; they do not combine the two task units or replace
the primary TBS target-attainment analysis.

Rank-frequency charts report first through fifth for A/C/D/E/F, separately for
MAB reward, TBS multiplied score and primary TBS target attainment. The default
case is an actor's three-repetition mean; profile filters and matched-repetition
views are provided. Equal scores share the occupied rank slots equally, with
exact pre-rounding ordering and no arbitrary tie-break. Fractional case counts,
literal untied counts and tie contributions are exported with the per-case rank
intervals. These are descriptive ordinal summaries, not effect sizes or new
independent observations.

Held-out means favour all assisted conditions over A in MAB, but E−C and F−D
remain mixed across actors. In TBS, C−A is +3.744 percentage points and E−A
is +1.661; E−C is −2.083 points with 17.268 fewer prompts per session. This
experiment has no count-matched arm to isolate content from frequency/timing.
These outcomes do not validate future human performance.
