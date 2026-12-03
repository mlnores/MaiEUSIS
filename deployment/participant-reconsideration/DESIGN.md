# Participant-driven reconsideration after Socratic questions

This new research experiment preserves the completed dual-participant study.
Primary MAB participant: **score_moderate**, the explicitly retained cap 0.50
known-score calibration, not score_mean or score_run. Primary assistant:
prefix 150-fitted **combined_always**. TBS retains state_ridge10 and the public
contextual observer. No actor, observer, score anchor or outcome is refitted.

The common 60, six repetitions, task laws, named random streams, ten fixed review
points, questions, public targeting rule and shadow-only delivery gate are
inherited from the verified full study. Using its streams allows an exact legacy
reproduction, not an independent replication on new people or random streams.
The prior member participant and member observer remain retained controls in the
completed study; this experiment isolates response assumptions under the selected
moderate participant and primary observer. Both full MAB 200 and TBS 192 are run.

Four response mechanisms:

- legacy: original one-choice tilt using assistant-public signals.
- own_immediate: one-choice reconsideration using recipient-owned estimates.
- own_half5 and own_half20: reconsideration intensity decays with half-life 5 or 20
  trial positions (including timeouts). A new question replaces the previous
  focus and restores the common initial strength. There is no additive build-up.

Uptake is the same probability mixture 0.6 at each active decision; review strength
is 0.5. No engagement draws, demographic susceptibility, trust parameter or
targeted-arm bonus is introduced. Generic splits the same total coefficient
budget over three processes; targeted uses one justified focus with generic
fallback. Focus-ignored displays targeted wording but processes generic review.
Untargeted uses the same fixed outcome-independent focus key. Shuffled history
uses the original fixed donor's observer and historical prefix with the actual
current public history. Review, misdirected and ignored scenarios stay separate.

MAB recipient signals are calculated privately after the public question is
selected, from its H learner's Q values (reward/100), discounted action counts
and previous option. All three are existing participant states, not assistant
estimates or hidden environment facts:

- Evidence: `(Q - mean(Q))/4`, clipped to[-1,1].
- Repetition: previous-option value minus mean other values, divided by 4 and
  clipped; assign this advantage to the previous option and its negative/5 to
  the alternatives. This can encourage switching when evidence disfavors staying.
- Sampling: novelty `1/sqrt(1+count)` minus estimated regret `(max(Q)-Q)/4`,
  centered and clipped. This considers both uncertainty and estimated disadvantage.

TBS reconsideration uses current displayed offers and remaining target gap:
`gap=max(0,target/multiplier-points)`, `need=gap/remaining`. Signals are centered
and clipped: probability-weighted fraction of gap covered (scale 0.5), displayed
expected gain (scale 100), and probability-weighted gain divided by
`1+abs(amount-need)` (scale 100). It receives no future-offer DP, private latent
offer reconstruction or assistant criterion values. These are authored arithmetic
heuristics, not a recovered human reasoning process or optimal target policy.

For all own modes, reconsidered probabilities are proportional to
`baseline * exp(direction * 0.5 * decay * own_signal)`, mixed 0.6 with baseline.
Fixed scales preserve magnitude; do not normalize every two-option ranking to
the same response. The whole calibrated baseline is adjusted; anchor weight is
not interpreted as stubbornness. No calibrated score target is consulted or
enforced after assistance. Every actual choice/reward updates ordinary task
state. The active focus is remembered, while own evidence and its preferred
action are recomputed before each choice. No learning-rate coefficients change.

Longer carryover increases cumulative processing exposure as well as persistence.
Report summed strength and realised probability-change magnitude; across-mode
differences are mechanism-package comparisons, not pure equal-exposure memory
effects. Generic and targeted have the same planned processing budget within a
mode and matched scenario, regardless of outcomes or focus selection.

No/ignored assistance must reproduce original calibrated trajectories exactly.
All legacy trajectories and final metrics must match the verified prior run.
Focus-ignored must equal generic in every mode/scenario. Omission draws and review
indices must be unchanged. The assistant sees public prefixes only and never
recipient Q/counts, full-fit parameters, score target/anchor or future rewards.
Private response diagnostics are stored separately and never fed to the observer.
The old application's retired memory variants are not modified or reactivated.

Each person/repetition job has 122 full sessions: one A per task, plus four modes
x five arms x three scenarios per task. The scientific run has360 jobs, 43,920
full sessions and 8,608,320 trials, excluding preflight and replay. Four existing
development/profile fixtures are used for engineering, without treatment-outcome
selection. Require active recipient and targeted/generic contrasts, and temporal
controls showing that persistent effects occur between questions and immediate
effects do not. No favourable effect is required to pass preflight.

Primary comparisons are targeted minus generic final MAB points and TBS attained
target fraction, separately per response mode/scenario. Also report support minus
A and specificity controls (untargeted, focus-ignored, shuffled history), paired
changes from legacy and from own_immediate, person-level help/harm/ties and all
four descriptive profiles. Average six repeats within person and bootstrap the 60
people 20,000 times, not trials or questions. Report process coverage and response
exposure, forecast diagnostics, and unchanged unassisted group gaps. Intervals
are exploratory/unadjusted and conditional on fits and authored response rules.

Code/input/protocol/source/result hashes, atomic sealed checkpoints, platform and
package guards, a single coordinator lock, and full numerical replay are required.
New code lives outside scripts/*.py so earlier studies' broad code guards remain
valid. A self-contained code and minimal legacy-reference snapshot is archived
with the new inputs. None of these response assumptions is identified by the
unassisted source data; no human support efficacy claim is supported.
