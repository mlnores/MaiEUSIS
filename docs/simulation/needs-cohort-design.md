# MAB fidelity and needs-focused support pilot

Prepared 23 November 2026. This is a new, exploratory source snapshot. Completed
pilots, original full-data actors, empirical observations and old archives are
preserved. Scientific work is intended for compute-01, not the development Mac.

## Questions and interpretation

1. Why did three fresh unassisted MAB repetitions reverse the Dual-regime versus
   Low-expression ordering? How much group separation survives in expectation?
2. Which individual behavioural tendencies do the actors preserve? Conditional
   choice-fit agreement is distinct from autonomous performance agreement.
3. Does a weak supplied profile prior help beyond observed calibration? Does
   support focused on demonstrated needs help beyond that prior?
4. Who benefits, who experiences interference, and which style works better in
   each task? An assisted reversal can be a desired compensation effect. A
   reconstruction discrepancy is characterised separately, never repaired by
   assistance or by forcing the original group ranking.

The 62 original full-data actors remain the primary simulation cohort. Original
profile counts are 21 MAB-specialised, 24 TBS-specialised, 10 Dual-regime, 7
Low-expression. Development 16 and previously examined evaluation 46 are retained
as descriptive scopes. All have now been examined; none is an untouched external
validation set. Profile classification and continuous scores use historical
cohort data. Supplying them to a new assistant is an explicit baseline-information
assumption, unlike the older profile-blind assistant. It does not supply actor
parameters, assigned responsiveness, hidden states or future outcomes.

## Stage 1: dedicated MAB diagnostic

`mab_fidelity_pilot.py` uses all 62 actors, normally 1,536 fresh unassisted runs
per actor per variant, full 200-trial protocols, and one numerical thread per
worker. It verifies original empirical input hashes, reproduces totals from
recorded rewards, checks imported RW likelihoods, and reports chronological
prediction from the separate frozen training-only fit (train 1–150, test 151–200).
Earlier observed test feedback is allowed; future outcomes are not.

Six matched sensitivity variants are original fits, pooled alpha-plus, pooled
alpha-minus, pooled beta, no omissions, and the distinct training-only fit.
Pooled values are fixed cohort medians. These substitutions locate sensitivity;
they are NOT selected actor improvements, parameter posteriors or independent
human experiments. Identical PCG64 streams are replayed across variants. A serial
reference check verifies the numerical core; additional tests check new metrics.

Report scores, switching, post-positive staying, post-nonpositive switching and
stable/volatile exploration, individual predictive ranges, group means and
Monte Carlo error, and the distribution of the Dual-minus-Low difference over
independent three-repeat batches. The observed 2,070-point gap and the prior
pilot's −1,143.33-point gap are references, not fitting targets. Parameter-fit
uncertainty and alternative cognitive models are not resolved by these fixed-fit
sensitivities. Historical volatility states and unobserved arm rewards remain
unavailable, so exact counterfactual replay is not claimed.

## Stage 2: TBS latent-pair candidate, kept separate

`tbs_latent_fit.py` fits a regularised logistic policy over state/feedback and
three offer contrasts: EV, probability, and final target feasibility. It sums
joint choice/gain likelihoods across all eight equally likely pairs. Positive
gains impose compatibility constraints; no-gain trials retain failure weights.
No MAP pair is substituted and no uniquely identified subset is selected.
Scaling is learned on training states over the full uniform pair grid, never
from test data or outcome-selected inferred pairs. Ridge coefficients (1, .001
intercept) and three optimizer starts (0, −1, 1 intercept) are fixed in advance.

Primary fits exclude unknown choices from the likelihood but retain public
history and distinguish missed responses. A separate missing-at-random
sensitivity sums both actions as well as pairs; this does not explain the 138
missing records. Full-history and chronological training fits are separate.
Choice prediction sums over offers BEFORE seeing the current gain; joint
choice/gain test likelihood is a separately labelled outcome.

The candidate export has the same actors and unchanged MAB parameters. It does
not overwrite or automatically replace the primary frozen actors. Review its
prediction and behavioural fidelity before drawing improved reconstruction
claims. No promise of recovering true individual offer coefficients is made.

## Stage 3: assistance comparison

Nine arms, each in MAB and TBS:

| Arm | Meaning |
| --- | --- |
| A | Unassisted |
| C / D | Existing generic direct / Socratic |
| E / F | Existing observed-personalized direct / Socratic |
| E_prior / F_prior | Existing personalization plus supplied profile/score prior |
| E_needs / F_needs | Prior plus observed needs-focused content and scheduling |

Six independent matched repetitions for every actor: 372 actor/repetition work
packages, each with two calibrations and 18 comparisons. Total 6,696 comparisons,
744 calibrations, 7,440 logical sessions, 1,458,240 trials (1,312,416 comparison
and 145,824 calibration). MAB 200, TBS 192. Receptiveness remains .6 for both
styles and all people. Baseline omissions remain empirical; extra reactance,
distraction and omission are zero. A negative paired effect is realised
interference in this simulation, not measured annoyance or rejection.

Calibrations and keyed environment/choice/omission streams are shared across
arms; arm IDs never enter seeds. Actor experience resets every session. Native
calibrations and compact, replayed session checkpoints support resume. All A
trajectories are verified against a separately generated unassisted control.

### Refined mechanism

Only E_prior/F_prior and E_needs/F_needs receive an allowlisted, attributed
historical label and two continuous core scores. Labels supply a weak fallback
when scores are absent. The prior has at most eight equivalent observations;
its bounded scheduling adjustment shrinks with calibration and online unaided
choices. With a full calibration its influence is deliberately small. A strong
task prior can reduce delivery priority; a weak one can raise it. It never
bypasses graph eligibility, cooldowns, explicit fewer-prompt preferences,
redundancy checks or evidence of low uptake.

Needs-focused modes select attention from the public prefix, not the label:

- MAB: comparison of recorded returns, change review when repetition coexists
  with a public change signal, or evidence review during frequent switching.
- TBS: probability–magnitude comparison, shrinking target-gap review, and final
  win/no-gain branches with the conditional multiplier.

Contrary current evidence can outweigh an initial strong-task profile. Focus,
evidence IDs, prior weight and bounded delivery adjustment are recorded. These
are provisional attention cues, not diagnoses. Recommendation options/criteria,
comparison proofs and graph acceptance remain authoritative.

Direct advice still targets one recommended option. Additional wording has no
independent effect in that actor model; measured direct differences arise through
selection/timing. For Socratic questions a content-processing sensitivity uses
public ranked returns within the warranted MAB pair (fixed 100-point temperature),
or the displayed TBS EV contrast when selected. Goal/final-trial responses keep
the existing rule. It does not manufacture a gain, assume a profile deficit, or
change the fitted unassisted actor. Actor and assistant share that declared
processing hypothesis; this is not evidence that real people understand prompts.

`needs-cohort-reference.json` keeps the exact existing Socratic processing rule
while allowing focused wording/timing. It is an optional separately labelled
robustness run with the same seeds. `needs-cohort-cold-start.json` withholds the
calibration posterior from refined arms only, while retaining the shared public
calibration provenance. This explicitly tests a profile-supported cold start;
comparisons with calibrated E/F also differ in calibration access. Do not call
these isolated prior effects. The primary shared-calibration design is the fair
extension comparison. Run each configuration in a distinct output directory.

## Outcomes and review criteria

Average repetitions within actor first. Retain individual and all four group
results, all/development/evaluation descriptive scopes, positive/zero/negative
effects, omissions, prompt counts, focus counts and between-repetition MC error.
MAB primary is total reward; TBS primary is target attainment / 24; multiplied
TBS score is secondary. Never combine task units into one overall score.

Contrasts include every assisted arm minus A; E−C/F−D; prior minus E/F; needs
minus prior; needs minus generic; and needs Socratic minus needs direct. The
needs-minus-prior contrast includes changes in both content and scheduling. It
is NOT a frequency-matched content effect. Report prompt differences and avoid
claiming that plotting against prompt counts identifies the content effect.
A future randomized scheduling/content factorial or valid yoked experiment is
needed for that stronger causal decomposition.

Individual best-arm labels are descriptive and sensitive to Monte Carlo noise.
Show paired distributions, not only rank counts or group reversals. A policy
selected on these results requires another evaluation; the current cohort cannot
be recycled as independent confirmation. Inspect MAB fidelity before making
claims about compensation of empirical limitations. Poor baseline fidelity is
reported, not automatically hidden, excluded or fixed by choosing a winning arm.

## Run order

Run the MAB diagnostic and latent fit first. Run one nine-arm engineering
package, then a measured two-package full-protocol assistance batch. Continue at
up to 64 workers after checking current resources. Do not run separate 64-worker
stages concurrently. The runbook includes checkpoint resume, export and offline
visual-report commands. No scientific comparisons have been run on the Mac.
