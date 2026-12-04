# Paired TBS outcomes with current and challenger assistants

## Fixed scientific question

Does the prefix-fitted duration-plus-latest-outcome assistant improve closed-loop
TBS A/C/D/E/F outcomes compared with the current contextual observer, with the
synthetic participants held fixed? The empirical predictor comparison selected
the challenger before this study; do not refit, retune or select another model
using the support outcomes. Keep every gain, loss and null result.

Use the common 60 participants, six paired repeats, complete 192-trial TBS tasks
with 24 blocks. TBS participant remains state_ridge10 with exactly its retained
parameters/omission process. The moderate MAB participant is preserved; MAB is
not rerun because this change concerns only the TBS assistant.

Use the existing namespace `proactive-style-20261203-v1`, with identical named
target/offer/choice/outcome/omission draws within person/repeat. This reuses an
examined seed batch for a matched policy comparison, not independent human
validation. No actor state or fitted score target enters either assistant.

## Observers and support

Current: exact retained ContextForecast with the person's first 128 empirical
trials as historical context. Challenger: the frozen `last_outcome` coefficients
exported by the verified empirical observer study. These are other-fold
population priors plus that person's prefix-only adjustment; no full-data actor
coefficients or empirical held-out outcomes enter their fitting here. The
challenger is a new empirical-selected candidate, not an already demonstrated
support improvement.

Both reset current-task state for each fresh synthetic session and update only
from its public feedback. Challenger tracks equal-choice durations 1/2/3/4/5+ and
latest positive-gain versus zero-gain outcome. Blocks and omissions reset its
streak. Coefficients stay frozen. Historical offers were unavailable for fitting;
its prediction is not an empirically identified offer-specific response model.
It accepts visible events but estimates no new offer sensitivity.

For both observers, the same known-advice memory adjustment converts raw next
choice probabilities into no-NEW-advice forecasts, including lingering review.
This uses public offers, not private actor parameters. Only after a public
decision is complete may the recipient executor read its private baseline.
Ignored/misdirected response scenarios remain hidden from the sender.

A receives no support. C generic direct and D generic Socratic receive ten
scheduled reviews at 19,38,58,77,96,115,134,154,173,192. E personalised direct and
F personalised Socratic use the existing TBS proactive gate before every choice:
at least 20 historical trials, eight current trial positions, forecast-weighted
target-attainment benchmark loss at least 0.015, ten-trial spacing and at most
ten prompts per task. Values integrate the public uniform future-offer law with
ideal later actions, including the success-conditional final multiplier; actual
future offers/outcomes never enter the policy.

Keep uptake 0.6, strength 0.5, own-evidence half-life 20 trial positions and direct
instruction share 0.5. A new prompt replaces rather than adds to existing memory.
TBS named instructions apply to the currently displayed trial only; later trials
retain the decaying own-review focus, recomputed on the new offers. These are
authored response assumptions, not estimated human compliance. No reading cost,
deadline cost, new fatigue or trust model is added.

## Conditions and controls

Each of 360 jobs executes 30 full TBS sessions:

- A/C/D/E/F with each observer (10). A/C/D are exact behavioural duplicates for
  verification, not extra independent controls. There are seven distinct primary
  design cells: shared A/C/D plus E/F under each observer.
- E/F ignored and misdirected with each observer (8).
- Generic C on E's clock and D on F's clock with each observer (4).
- Socratic F on direct E's clock and E on F's clock, with each observer (4).
- E/F with each observer on the other observer's primary clock (4).

Total: 10,800 executed full sessions, 2,073,600 trial positions. Primary executions
are 3,600, representing 2,520 distinct design-cell sessions before coincident
paths; duplicates do not increase the participant sample beyond 60.

Native E/F always select target_gap_review when their gate delivers. Thus the
observer changes delivery/timing rather than granting the recipient a different
private response rule. All personal yokes explicitly retain target-gap focus,
including when their observer would otherwise withhold. This is a fixed-content
offline diagnostic. Given the same clock, the observer swap must have zero
recipient effect: cross-observer yokes must exactly reproduce the source-clock
primary trajectory. Yokes receive researcher-assigned times, not a purported
online forecast of future delivery decisions.

Require exact current/challenger A/C/D choices, outcomes, RT and omissions;
require exact A/C/D signatures/metrics from the previous verified style pilot;
independently replay A using the original scalar sampler; require ignored=A and
unchanged omissions in every condition. Four existing development/profile
fixtures numerically replay the retained parent A/C/D/E/F current-observer
implementation, including forecasts and delivery times. Do not select fixtures
based on gains or threshold coverage. Zero-instruction-share direct/Socratic
equivalence and public/future-data boundaries are tested separately.

## Evaluation and audit

Primary endpoint: fraction of 24 block targets attained. Secondary: multiplied
raw score. Average six repeats within people, then bootstrap 20,000 paired
person resamples with seed 20261204. Keep integer net target counts until after
within-person averaging so numerical cancellation cannot manufacture help/harm.
Intervals are exploratory/unadjusted and conditional on fitted actors and
authored recipient responses. Profile labels are reporting metadata only.

Report A/C/D/E/F absolute outcomes and C/D/E/F minus A, E-C, F-D and F-E under
each observer; primary observer effects are challenger-current E and F. A/C/D
observer effects must be exactly zero. Report all profile and individual effects,
including how many people improve, worsen or tie. Also report raw-score observer
effects, prompt counts, cumulative processing exposure, schedule/trajectory
changes, ignored/misdirected and matched-clock controls.

Before each choice, evaluator-only audits compare the forecast with the private
no-new-advice response distribution against the same public normative values.
Report risk precision/sensitivity, delivered need, expected-regret error and
the change caused by a prompt in the current choice-distribution's benchmark
attainment value. A negative change is an **adverse benchmark movement**, not
an observed bad gamble or full causal block/session harm. Session-level harm
means fewer final attained targets, assessed separately. These private audit
fields never feed into the assistant, its state or its delivery rule.

Score forecasts only on silent non-timeout responses. A/C/D share identical
trajectories and permit paired observer prediction comparisons; E/F forecast
metrics are conditional on different adaptive histories and silent opportunities.
Better empirical next-choice prediction need not produce better synthetic scores.

Freeze code, platform/packages, input/source hashes, assistant export and protocol
before outcomes are inspected. Snapshot only source/runtime paths, never the
large runtime data tree. Use atomic sealed checkpoints, locks, separate
engineering/full directories, and replay every full trajectory and aggregate
before marking verified. No frozen prior code, profiles, bundles or results are
modified. No model API, network connection or participant refit is required.
