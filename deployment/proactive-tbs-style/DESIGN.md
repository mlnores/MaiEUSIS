# Proactive personalised support in both tasks

## Purpose and retained model

This separate extension activates the existing TBS shadow risk screen as the
delivery rule for E personalised direct and F personalised Socratic support.
It preserves the completed [previous pilot](../proactive-style-pilot/DESIGN.md),
all frozen code and results, and the interactive application. This is a
simulation driver policy, not an update to the live application’s native gate.

Use the same common 60 people, six paired repetitions, full MAB 200 and TBS 192
trials (24 eight-trial blocks). The MAB actor remains score_moderate, with score
mixture cap 0.50; the assistant remains combined_always. TBS remains state_ridge10
with the contextual observer based on the historical first 128 trials. No actor,
observer, score anchor or demographic parameter is refitted.

The original `proactive-style-20261203-v1` random namespace is deliberately
reused. A/C/D and all MAB trajectories must exactly replay the verified previous
pilot under the same seeds. This is a paired policy comparison on already
examined people and seed batches, not independent confirmation. The input
receipt binds all 360 previous jobs and their per-session signatures/metrics.

## TBS before-choice gate

Before each trial, project only the displayed options, current points, target,
multiplier, block, remaining choices and public history. Forecast the next
response **without a new prompt**, including the observer’s estimate of the
effect of earlier advice. No current response or future feedback is available.
Forecasts are conditional on responding; omissions remain independently drawn
and assistance does not prevent them.

For each visible action a, compute Q(a), the chance of reaching this block’s
target under the known uniform future-offer distribution and ideal subsequent
actions. The existing dynamic programme integrates possible offers; it never
reads the actual future offer sequence, seed, outcome draws or private actor
parameters. On the final trial it applies the multiplier only on success;
failure is assessed against unmultiplied points. This is a normative action
benchmark, not a forecast of the participant’s actual eventual success.

Let b maximise Q, and let p(a) be the observer’s no-new-prompt choice forecast.
The expected benchmark loss is `sum_a p(a) * (Q(b) - Q(a))`.
Activate the retained shadow thresholds, without choosing new thresholds from
assisted results:

- at least 20 historical trials and 8 completed current-session trial positions;
- expected benchmark loss at least 0.015 (1.5 percentage points);
- at least 10 trial positions since the preceding prompt, if any;
- fewer than 10 prompts delivered in the task.

The eight current positions include timeouts, exactly as in the retained shadow
screen. This is evidence availability, not a claim of calibrated forecast
confidence. Unlike the MAB gate, TBS does not add a separate 0.5 poor-choice-mass
requirement or approximate superiority-probability threshold: its displayed
probabilities and assumed offer law already define Q. Poor-choice mass is logged.

E/F evaluate every trial and can intervene outside the old scheduled slots.
Their focus is target_gap_review when the risk screen passes; otherwise the
shadow focus is balanced_review. They may deliver fewer than ten prompts,
including none. Likely good choices, near-equivalent alternatives, certain or
impossible benchmark attainment, insufficient history, cooldown or exhausted
budget suppress new delivery. They do not erase or renew existing advice.
The gate identifies an opportunity, not a proven beneficial response to advice.

## Other conditions and response assumptions

A is unassisted. Generic C direct and D Socratic remain scheduled at ten slots:
MAB 20,40,...,200 and TBS 19,38,58,77,96,115,134,154,173,192. MAB E/F retain their
previous public discounted-reward gate and thresholds unchanged.

All recipient processing remains as in the previous pilot: own-evidence review,
uptake 0.6, strength 0.5, half-life 20 trial positions, and replacement on each
new prompt. Socratic uses own-review signals; direct mixes instruction and own
review equally, with instruction-share 0 and 1 sensitivities. In TBS a literal
instruction names an action for the currently displayed offer only. Later
trials retain the decaying review focus, recomputed on the new offers; an old
SAFE/RISKY instruction is not silently reapplied. There is no personalised
uptake bonus. Ignored and reversed-signal scenarios remain hidden from the sender.
Response parameters are authored assumptions, not estimated human compliance.

## Matched controls and scope

Retain the previous 25 cases per task: A; C/D/E/F in normal, ignored and
misdirected scenarios; generic/style exact-time yokes; shuffled historical
profiles; focus-ignored controls; and direct-share sensitivities. Add two TBS
cases, E_scheduled and F_scheduled, using the previous ten slots and exactly the
previous personalised focus/content rule. Their trajectories and metrics must
match previous E/F on every job. All 25 MAB cases and TBS A/C/D also match the
previous frozen results exactly.

There are 52 sessions per person/repetition: 360 jobs, 3,600 primary A/C/D/E/F
full sessions, 18,720 including controls, 3,666,240 trial positions. Engineering
uses the four existing development/profile fixtures and one repeat. It does
not establish cohort benefit or select favourable seeds/thresholds.

E-E_scheduled and F-F_scheduled estimate the complete TBS timing-policy change
under matched random streams; timing can change dose and subsequent states.
E-C_yoke_E and F-D_yoke_F compare personal versus generic processing on the
same delivery clock. F_yoke_E-E and F-E_yoke_F compare style on a common clock.
Yokes are offline diagnostics, not online policies allowed to see future times.
No single ordinary E-C/F-D contrast isolates personalised wording.

## Audit, checks and interpretation

Primary outcomes remain MAB final points and TBS attained targets / 24, with TBS
raw score secondary. Average repeats within people, then use 20,000 paired
person bootstrap samples. Report help/harm/ties, all profiles, prompt counts,
timing, cumulative processing exposure and probability movement. Intervals are
exploratory, unadjusted, and conditional on fitted actors and response assumptions.

For both tasks record before-choice forecasts, risk, evidence, cooldown and
budget flags, and actual deliveries. Forecast NLL/Brier use silent non-timeout
trials only. TBS evaluator audits compare the forecast with the private recipient
no-new-advice distribution against the **same public normative Q values**.
They also record the current-choice change `sum_a (p_after(a)-p_silent(a))*Q(a)`
and total variation caused by a new prompt. This detects whether the authored
recipient processing moves in the intended direction, including harmful or
ineffective prompts. It is not a full causal block-benefit estimate: later
choices, future prompts and offers can change. Zero recommendation regret is
by construction under the public benchmark, not independent policy accuracy.
Evaluator private distributions never feed back into decisions.

Require exact independent A replay, retained generic D equality, all stated
previous-pilot trajectory checks, ignored/A equality, unchanged omissions,
share-zero style equality, focus-ignored/generic-yoke equality, exact yoke
times, prompt caps/cooldowns and public/future-data boundaries. Freeze source,
inputs, protocol, platform and numerical packages; use atomic checkpoints and
a coordinator lock. Local and cold-package engineering, full numerical and
aggregate replay, and hash verification precede verified completion.

Sparse gate coverage and losses remain reportable outcomes. No threshold is
tuned to produce gains. There is no added reading-time cost, fitted human trust,
deadline/fatigue model, model API call or claim of human intervention efficacy.
