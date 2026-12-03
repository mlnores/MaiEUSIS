# Proactive direct and Socratic full-task pilot

## Fixed roles and conditions

Same common 60 (E002/E003 excluded), six paired repetitions, complete MAB 200 and
TBS 192. Conditions: A unassisted; C generic direct; D generic Socratic; E personal
direct; F personal Socratic. Each is an independent full sequential session.
Within person/repetition/task the named random streams are shared across all
conditions and controls. A new namespace `proactive-style-20261203-v1` is used;
this is fresh Monte Carlo evaluation of previously examined people, not external
human validation. Labels are reporting metadata, never gate or uptake inputs.

MAB participant is the explicitly selected **score_moderate** (cap 0.50); no score
calibration, actor or observer refitting. Assistant is **combined_always**, fitted
from historical trials 1-150 with other-fold priors/gains. TBS retains state_ridge10
and the contextual observer based on its first 128 historical trials. Current
task state resets each session; source historical parameter estimates transfer.
AI never sees full actor fits, private Q/counts, score anchors/targets, hidden
probabilities, actual future outcomes or the private response scenario.

## Shared response assumption

Recipient own-evidence review uses the retained Q/repetition/sampling processes
for MAB and visible offer/target arithmetic for TBS. Uptake0.6, initial total
strength 0.5, half-life 20 trial positions (including timeouts), replacing memory
on a new prompt. Own evidence is recomputed before each choice. No new prompt
means existing influence simply decays. No assisted score is recalibrated.

Socratic support allocates the total budget to own review: balanced across three
processes in D, focused with balanced fallback in F. Direct support names an
option and rationale. C is balanced, E focused with fallback. Default direct
signal is 50% bounded instruction signal and 50% own-review signal, within the
same strength budget; sensitivity shares 0 and 1 are run separately. Instruction
is +1 on the remembered recommended action and -1/(K-1) elsewhere. The remembered
recommendation decays without being silently refreshed between actual prompts.
For TBS the literal instruction applies only to its current displayed trial;
on later trials all remaining strength goes to the remembered own-review focus,
re-evaluated with the new offers. An old SAFE/RISKY point instruction is not
silently applied to a different offer. The instruction-share sensitivities apply
when a point instruction is applicable; at share1 TBS still resumes own review
on subsequent trials. MAB retains a decaying named-arm instruction.
Generic and personal conditions have identical receptiveness and total budget.
The recommended action can coincide in C/E; personalisation never forces a
different winner or adds a receptiveness bonus. The direct response rule is new
and authored, not measured human obedience. At direct share 0, C must exactly
replay D and E must replay F. D must reproduce the retained own-half20 generic
recipient rule under the new streams. Zero/new absence and ignored support must
reproduce the retained unassisted samplers including recorded RT.

## Public value estimation and proactive MAB gate

Predict **no NEW intervention** choices, incorporating known earlier advice and
its remaining influence. Raw combined/contextual forecasts are adjusted using
the assistant's estimates of recipient Q/counts/previous choice (MAB) or visible
offers (TBS), never recipient private state. Assistant assumes the declared
review response in every scenario; it is not told that a participant ignores,
misdirects or ignores the focus of a message.

A separate public MAB value model has Dirichlet(1,1,1) outcome smoothing and
outcome-count discounting with half-life 20. Only actual current-session public
outcomes update it; true INITIAL probabilities, switches and future outcomes
are never inputs. Mean reward and Dirichlet mean variance supply approximate
normal superiority probabilities. Forgetting makes these pseudo-posterior
uncertainties, not guaranteed confidence coverage in a changing environment.

Let b maximise estimated expected points; an option is credibly disadvantaged
when estimated probability `value(b)-value(a)>20 points` is at least 0.8. The
gate wants a prompt when all of the following hold:

- at least 20 completed responses in the current task;
- best-estimated arm has at least 3 discounted observations;
- forecast mass on credibly disadvantaged arms is at least 0.5;
- forecast-weighted expected regret is at least 40 points.

An actual prompt also requires at least 10 trial positions since the previous
prompt and fewer than 10 previous prompts. These are authored thresholds fixed
before any pilot gain inspection, not fitted intervention benefits. Low risk,
insufficient evidence, timing limits and exhausted budget are logged separately.
E/F evaluate before every MAB choice; they need not deliver ten prompts. Good
predicted choices suppress a new prompt; they do not erase or renew earlier
advice. Losing/winning refers to relative expected score, not the next random
reward. All native arm expectations can be nonnegative; negative-feedback
probability alone is not the decision objective.

C/D keep ten scheduled reviews (MAB 20,40,...,200). All four supported TBS arms
keep the established ten slots 19,38,58,77,96,115,134,154,173,192. TBS does not
receive a new proactive delivery rule in this experiment. Its benchmark remains
target-attainment under the known uniform future-offer law and ideal subsequent
actions; this is not access to actual future offers. Personal focus is selected
when forecast regret exceeds 0.015 with enough public history; otherwise balanced.

All styles use the same public action ranking in a given state. MAB personal
focus is repetition review when the previous choice is the estimated best arm,
otherwise evidence review, with balanced fallback when the risk screen fails.
Typed public RDF dossiers are recorded at delivery. They are research policy
records, not claims that the old native ontology/performance gate certified the
new policy. C/D use no individual forecast to choose content or delivery;
individual shadow forecasts may be logged for assessment only.

## Arms, controls and sizes

Primary A/C/D/E/F: 360 packages x two tasks x five conditions=3,600 full sessions.
Every package also runs primary C/D/E/F with ignored and reversed-signal
misdirected processing; direct share 0 and1 for C/E; E/F with a fixed donor's
historical prefix/observer but actual current public history; generic C replaying
E's exact delivery times and D replaying F's times; personal F replaying E times
and E replaying F times; and personal wording with generic processing at the
original E/F times. Ignoring focus must exactly match the corresponding generic
yoked session. TBS schedule controls can duplicate primary paths; report them as
controls, never extra people. A is not duplicated as a new independent condition.

Total 25 sessions per task per package=50, or 18,000 full sessions and 3,528,000
trials over 360 packages, before preflight and full replay. Yoking is an offline
simulation diagnostic obtained from a completed primary arm, not an online
generic policy with access to future personalised delivery times. It holds times
and dose constant while letting public states and feedback evolve separately.
E-C/F-D estimate the complete content-plus-timing policy; F-E includes endogenous
timing changes. Yoked and common-clock style controls help interpret those
contrasts. No ordinary E-C/F-D contrast alone isolates personalised wording.

## Evaluation and audit

Primary MAB outcome: final points; TBS: fraction of 24 targets attained, with raw
score secondary. Primary contrasts C/D/E/F-A, E-C, F-D, D-C and F-E. Report harm,
help, ties and four profiles. Average six repeats within person, then 20,000
paired person-bootstrap resamples; intervals are exploratory/unadjusted and omit
actor-fitting/response uncertainty. New seeds are not new empirical people.

Report prompts, exact timing, generic fallback/content coverage, summed response
strength and TV, and forecast NLL/Brier on **silent response trials only**. A
pre-prompt no-new-advice forecast must not be graded as ordinary predictive error
against a choice changed by that new prompt. For offline gate audit only, the
evaluator may read actual simulator expected values and the actual private
no-new-advice distribution. Save predicted/true expected regret, decision need,
and recommendation quality, separating false risk screens from cooldown/budget
withholding. These evaluator records never enter the policy or future state.

Timing/dose and reading costs are separate: recorded MAB RT still depends on
executed choice entropy; TBS timing is a placeholder. No additional reading time,
fatigue, physical deadline or human trust model is estimated. Longer carryover
increases cumulative processing exposure. Simulation gain is not human efficacy.

Require exact independent A replay, retained D equivalence, ignored/A, share 0
style equality, focus-ignored/yoked-generic equality, unchanged omission draws,
correct caps/cooldowns and exact yoke times. Four existing development/profile
fixtures are used for engineering without selecting on support gains. Gate
coverage and accuracy are reported as results; no threshold is tuned to secure
favourable outcomes. Full hashes, frozen source/package/platform guards, atomic
checkpoints, a coordinator lock, fresh-directory preparation and complete
numerical/aggregate replay precede verified completion. Prior studies and the
interactive application remain unchanged. The portable bundle needs no model
service, API key, original raw workbook or native compiler.
