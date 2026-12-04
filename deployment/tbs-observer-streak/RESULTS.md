# TBS assistant prediction results — 4 December 2026

**Duration plus the latest success/failure is the strongest new candidate by
primary mean log loss. Its advantage over the retained contextual observer is
small and uncertain. Retain the contextual baseline and keep the new model as
an assistant challenger. Synthetic participants and their score models remain
unchanged.**

## Completed comparison

The [protocol](DESIGN.md) fixed five alternatives, feature scales, penalties,
participant folds and evaluation windows before fitting. All 60 empirical TBS
histories were used. Primary training was trials 1–128, followed by prospective
one-step forecasts of 129–192: 3,815 known non-timeout choices. Each choice/outcome
was observed only after its prediction. Other-fold population priors and
individual prefix adjustments were fitted separately at each cutoff.

| Observer | Mean choice NLL ↓ | Binary Brier ↓ | Accuracy | Pooled binned ECE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Retained contextual | 0.553524 | 0.185663 | 73.04% | 4.30% |
| Context-only recalibration | 0.557056 | 0.186550 | 73.24% | 4.28% |
| Add choice duration 1/2/3/4/5+ | 0.556638 | 0.186505 | 73.19% | 4.58% |
| Add duration and latest success/failure | **0.549602** | **0.183642** | 73.74% | 4.51% |
| Also add consecutive outcome streaks | 0.550004 | 0.183753 | **73.93%** | 4.67% |

NLL/Brier/accuracy are means of per-person means. ECE pools trials and bins risky
probabilities into ten fixed bins. Accuracy uses a 0.5 threshold; the quality of
the forecast distribution matters more than this threshold for the proactive gate.

## What the evidence supports

The latest-outcome candidate lowers primary NLL by 0.003922, approximately 0.71%,
and Brier by 0.002021, approximately 1.09%, against the retained observer. NLL
improves for 33 people and worsens for 27. Its paired person-bootstrap 95% interval
is **[−0.012820, +0.004027]** for NLL and [−0.005792, +0.001346] for Brier: both
include zero. This does not establish a reliable replacement for the baseline.
Its binned calibration error is slightly worse, so even its better average
proper losses do not establish better gate-threshold calibration.

Duration alone does not improve the retained observer. Its incremental NLL
difference from the context-calibration control is −0.000418
[−0.001962, +0.001104], also inconclusive. Adding latest success/failure to the
duration model gives a clearer nested gain: **−0.007037
[−0.014172, −0.001128]** NLL and −0.002862 [−0.005855, −0.000430] Brier. These are
exploratory, unadjusted intervals, not a multiplicity-controlled discovery.

Longer outcome streaks add no demonstrated benefit beyond the latest outcome:
NLL difference +0.000403 [−0.001100, +0.001801]. Their small accuracy advantage
does not compensate for worse probability losses in the primary ranking.

The two earlier windows are mixed and overlap with other evaluation/training
windows; do not treat them as independent replications:

| Training through | Evaluation | Retained NLL | Duration + latest outcome NLL | Difference |
| --- | --- | ---: | ---: | ---: |
| 64 | 65–128 | 0.583526 | 0.586514 | +0.002987 |
| 96 | 97–160 | 0.570501 | 0.564752 | −0.005748 |
| 128, primary | 129–192 | 0.553524 | 0.549602 | −0.003922 |

Primary latest-outcome NLL differences by original reporting group are
MAB-specialised −0.004555; TBS-specialised +0.000711; Dual-regime −0.004144;
Low-expression −0.017024. Every group interval includes zero. Labels never enter
the predictor and these results do not justify selecting different models by
profile or participant using their held-out performance.

## Additional descriptive checks

A separate, explicitly post-hoc audit uses each person's smoothed risky-choice
frequency from trials 1–128 as a constant probabilistic predictor. It obtains
NLL 0.564425 and Brier 0.190249, worse than both the retained and latest-outcome
observers. No candidate settings were changed after this check.

Always choosing SAFE has 74.38% mean accuracy on this held-out sample, illustrating
why classification accuracy alone is misleading. A deterministic always-SAFE
forecast assigns zero probability to actual risky responses and is not a useful
probabilistic intervention forecast. It is not part of the prespecified ranking.

The prefix-only descriptive transition audit finds that after SAFE success,
the next within-block choice remains SAFE 71.73% of the time (3,307 transitions),
versus 58.79% after failure (1,121). After RISKY success, the next choice remains
RISKY 40.56% (752), versus 35.19% after failure (1,347). These pooled associations
are affected by task state and person differences; they are not causal effects
of success. The fitted models account for recorded context and shrink sparse
individual duration/outcome patterns toward other-fold population estimates.

## Retention and artifacts

Retain `last_outcome` as the preferred **new assistant candidate**, with the
contextual observer as reference. Keep `outcome_streak` as a tested sensitivity,
without claiming an incremental gain. No synthetic TBS actor, moderate MAB score
generator, recipient uptake/half-life, or current frozen support bundle changed.
No candidate is automatically promoted by the exporter.

Before a later deployment decision, compare the two assistant observers under
the same proactive TBS policy with the same retained synthetic participants and
random streams. Prediction gain alone does not establish higher target scores,
better intervention timing or benefit from direct/Socratic support.

Completed output: `reports/tbs-observer-streak/run-20261204-v2/`:

- `status.json`: complete, verified=true, synthetic_profiles_changed=false.
- `VERIFICATION.json`: all three windows, population/person fits, trial forecasts
  and aggregates numerically replayed; 295 file hashes checked.
- `summary.json` / `REPORT.txt`: all models, profiles, person effects and duration
  strata, including losses.
- `assistant-observers.json`: all prefix-128 assistant coefficients and other-fold
  priors, with provenance and no automatic participant replacement.
- `deployment/tbs-observer-streak/validation/AUDIT.json`: unchanged actor source,
  numerical identity across the source-path bookkeeping correction, prefix-only
  descriptive transitions and the separately labelled sanity checks.

Eleven unit tests pass, including chronological boundaries, omission/block reset,
outcome versus choice runs, gradients, untouched future feedback, exact contextual
reference and the external actor-file guard. Historical displayed offers are
missing; no pair was inferred from current outcomes. This remains retrospective
internal evaluation of previously examined people, not external human validation.
