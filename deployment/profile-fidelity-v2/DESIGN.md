# Unassisted reconstruction comes first

29 November 2026. Assistance and anticipation experiments are deferred. This
study contains no AI cues, no receptiveness parameter, no observer-guided action
changes, and no use of profile labels as predictors or score-fitting targets.
Existing frozen actors and studies remain unchanged. New actors are research
candidates, not automatically installed into the support pilot.

## Why another reconstruction comparison?

The completed eight-model MAB comparison shows that H repairs switching much
better than the original reference: person-level mean absolute switching-rate
error is 1.97 percentage points versus M0's 14.11. But H's individual score MAE
is still 1,668 points and the Dual-regime minus Low-expression simulated mean
gap is +637, versus +2,070 empirically. OH's score MAE is 1,711 points. Overall
means are already close, so matching the cohort mean alone is inadequate.

TBS's previous latent-offer candidate improves average chronological choice log
loss by only .00256 nats, with heterogeneous effects. It is not automatically a
validated replacement for the legacy state/feedback actor.

Sources: the audited reports at reports/mab-dynamic/data/analysis.json and
reports/needs-cohort-60/data/analysis.json. A local exploratory check also found
that aggregate conditional colour-stay rates were already fairly close under
H/OH (observed .628, predicted .620/.623), while two-step returns were
overpredicted on average (.153 observed, .198/.197 predicted). These are
full-data teacher-forced diagnostics, not fresh-run validation. New coefficients
can have either sign; a positive cyclic tendency is not imposed on everyone.

## Common design and evidence boundaries

Use the same 60 retained people, excluding E002/E003. Each person has their own
model. MAB contains 200 trials; TBS contains 24 blocks of eight choices.
Participant groups and original continuous scores are reporting metadata only.

Fit training prefixes separately: MAB 1–150, TBS blocks 1–16 (1–128). Predict
their chronological suffixes using only prior feedback. Full-history fits are
separately labelled reconstruction and generate unassisted fresh runs. Do not
evaluate prediction with full-history fits. Shared MAB priors and response-state
parameters use fitting-prefix data only. The cohort and its former holdouts
have already been examined, so these remain internal checks, not untouched
external validation. The new candidates are exploratory, not preregistered.

All scientific simulation conditions use 256 repetitions, common keyed streams
between candidates, and no alteration of rewards to match observed totals.
These repetitions do not increase the empirical sample size. Point-fit
simulation intervals omit uncertainty in fitted parameters. Conditional model
recovery checks ambiguity before interpreting a fitted behavioural mechanism.

## MAB candidates

| Candidate | Individual parameters | Mechanism |
|---|---:|---|
| M0 | 7 | Existing joint-observation reward-learning reference |
| H | 10 | Existing repetition, reward-modulated repetition and sampling effects |
| HC | 12 | H plus same-colour persistence and return to the option two trials ago |
| HCB | 17 | HC plus five regularised option preferences, RED3 reference |
| OH | 12 | Existing H with persistent lapse-prone response state |
| OHC | 14 | OH plus the two sequence-context effects |
| OHCB | 19 | OHC plus five regularised option preferences |

O-containing candidates also estimate four shared population response-state
parameters. They are not four extra individual coefficients. All candidates
retain the original observation-status and recorded-response-time interface.

Why C? Switching among options of the same colour differs from switching
between colours. Returning after an intervening choice differs from immediate
repetition. The original H term cannot distinguish those cases. Omissions clear
adjacent sequence memory; no transition bridges a missed trial. Why B? A stable
option preference can otherwise be absorbed into learning or choice sensitivity.
It is a behavioural description, not proof of a conscious strategy or key bias.

The old models are untouched. Zero new coefficients nest H/OH exactly in
non-gradient prediction. New analytic likelihood derivatives include the effect
on choice entropy, recorded timing and latent-state filtering. Fits retain
partial pooling and fixed prior scales (1 for context effects, .7 for option
preferences). Bounds are [-4,4]. They are frozen before the full comparison,
not tuned to improve the profile ranking. Three starts, 500 iterations and two
pooling rounds define the scientific budget. Record boundary and convergence
diagnostics; numerical convergence is not proof of model identification.

Primary checks include chronological choice loss, fresh score error and
distributional coverage, switching after feedback, same-colour transitions,
two-step returns, option frequencies, omissions and recorded timing. Joint
likelihood alone must not choose a winner dominated by response-time fit.
Original volatility paths and counterfactual rewards are unavailable: this
study cannot exactly replay the historical MAB environments. A single observed
score includes outcome variability, so exact equality to each simulated mean
is neither expected nor a fitting objective.

## TBS candidates and conditions

| Candidate | Choice coefficients | Mechanism |
|---|---:|---|
| legacy | 8 | Matched refit of the existing seven-feature state/feedback policy |
| latent_pair | 11 | Existing latent-offer joint choice/gain formulation |
| goal_pair | 11 | Replace the final-only attainment contrast by a horizon-aware contrast |
| goal_history_pair | 14 | Goal comparison plus previous risky×gain, lag-two risky choice and session progress |

All candidates use the same separately estimated omission probability. No TBS
response-time improvement is claimed. The legacy refit must reproduce the
frozen actor's marginal probabilities within 1e-5 before comparing candidates.
Feature means/scales are training-only standardisation statistics, not extra
free behavioural coefficients.

Missing displayed pairs remain latent. Sum all eight pairs inside the
choice/gain likelihood under the source-confirmed uniform sampling law. The
current observed gain may constrain training pairs, but never a pre-choice
forecast. No MAP pair is treated as a recovered original record.

The goal contrast integrates the public distribution of future offers with
ideal future choices and the final-win multiplier rule. Each person's fitted
coefficient may be positive, zero or negative. The normative calculation is a
feature, not a guarantee that the actor follows an optimal policy. It does not
read actual future pairs or outcomes. Session progress is a descriptive trend,
not a recovered latent strategy or an environment reversal flag.

For each candidate simulate:

1. **Fresh tasks:** new targets, displayed pairs and outcomes.
2. **Recorded target sequence:** preserve that person's recorded target and
   multiplier for each block, with fresh pairs and outcomes. This assesses
   task-composition sensitivity. It does not recover historical displayed
   offers or recreate the original realised outcomes.

The second condition must never replace the first without labelling it. Check
individual attainment and score distributions, risk/last-choice/repetition
rates, omissions and profile summaries. Four conditional recovery repeats per
person/generating candidate refit every candidate to 16 generated blocks and
compare prediction on the remaining eight. Recovery population/parameter
uncertainty remains incomplete and must be reported.

## Decision before any further assistance experiment

Report each candidate against H/OH (MAB) or legacy (TBS), using paired
participant-level comparisons. Examine all four profiles and individual error,
not only the group ordering. Improvement in one diagnostic can coexist with
worse scores or worse held-out prediction.

A replacement needs a coherent combination of better out-of-prefix choice
prediction, better fresh behavioural/outcome fidelity, acceptable uncertainty
and no unexplained deterioration in other people or tasks. Do not promote a
candidate solely because it restores the desired profile ordering. A poor
recovery result limits mechanistic interpretation even when prediction improves.
No automatic actor promotion or resumption of the anticipation study occurs.

Freeze inputs, code, priors and compute settings; reject changed resumes.
Require numerical gradient checks, nested-reference checks, observation-only
prediction boundaries and deterministic generation before launch. Verify fitted
likelihoods, predictions, simulations, recovery and export checksums afterwards.
Engineering checks demonstrate implementation consistency, not empirical gain.
