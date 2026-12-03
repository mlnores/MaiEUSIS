# Direct/Socratic support and anticipation

29 November 2026. New frozen study on branch
`Testing-intervention-and-anticipation`. Existing actors, reports and frozen
studies are unchanged. Building the bundle does not launch the scientific run.

## Questions and scope

1. Under identical opportunities, what changes when the same reconstructed
   individual receives direct advice, a generic Socratic review, or a review
   addressing an observed individual tendency?
2. Does an independent next-action forecast help select useful opportunities?
   Does any difference survive an offline control with exactly the same dose?
3. How do results change when processing is ignored or misdirected?

These are conditional simulation comparisons, not estimates of human AI benefit.
The pilot tests one cue at one unaided anchor, then unaided completion. It does
not implement persistent reflective learning, repeated coaching, or a policy
that discovers new opportunities throughout the task. Later anchors are always
drawn from the unchanged A trajectory. Do not sum their effects as a session's
accumulated improvement. Any persistence of a difference follows changed choices
and ordinary reward learning, not an independently validated learning mechanism.

## Cohort and private actors

Same common 60, excluding E002/E003, six repetitions: 360 work packages.
H is primary MAB; OH is sensitivity; legacy TBS is evaluated once. Original
full-data point fits are frozen, not refitted. Group labels remain reporting
metadata. The historical development/evaluation split is already examined.

Each experimental session uses the new `anticipation-20261129-v1` keyed seed.
All arms share its prefix, task state, random streams and recorded-RT mask.
New repetitions are not new empirical participants. H/OH's joint choice,
omission and timing sampler is unchanged; TBS retains placeholder timing.

## Public information boundary

`socratic_prototype/anticipation.py` takes projected public records, never an
actor. It has no actor/simulation/reconstruction imports. Its long-term observer
uses the first 150 human MAB trials or first 128 TBS trials. Current observations
enter only after feedback, with recent windows of 24 MAB / 32 TBS trials.

The historical-session API accepts multiple observed runs. The supplied cohort
contains one empirical run per task/person: no additional histories are invented
and no future repetitions are pooled into the observer. Long-term evidence is
kept separate from the recent window so transient behaviour can differ from
established tendencies.

Input projection discards labels, actor coefficients, private learned values,
latent response states, hidden reward probabilities and future outcomes. Unit
tests poison these fields and require identical decisions. Raw actor data remain
private inputs to execution; only `anticipation_response.py` receives the
participant's choice distribution after the public decision has been sealed.

## Independent forecaster and validation

The observer is a smoothed contextual frequency mixture, not a recovered mental
model. Each component shrinks context counts toward its own marginal action
frequencies with five pseudo-observations and Jeffreys marginal smoothing.
MAB context is previous choice and reward sign. TBS context is pressure bin,
horizon bin and previous choice within the block. Unknown/missed responses are
an explicit category. Omission transitions do not count as switches.

The recent weight is `min(.75, n_current/(n_current + window))`. Counts use
historical sessions separately, and recent context construction uses only the
observed current prefix. Historical and recent evidence can overlap in the
chronological human check, intentionally reweighting recent observations; this
mixture is not claimed to be an independent-evidence Bayesian posterior.

`PREDICTION.json` scores the held-out chronological suffix: MAB 151–200 and TBS
129–192. Previous held-out feedback can update the next prediction, never the
current response or future feedback. It compares hybrid, historical-only and
recent-only observers with log loss, multiclass Brier score, accuracy and
confidence-bin calibration. Already examined people and prefix-estimated
profiles are not external validation. Poor prediction/calibration is a result
to report, not a reason to call the gate validated. Historical TBS displayed
offers are absent and do not enter the forecaster.

## Shared task grounds and provisional issues

Native ontology/argumentation snapshots supply a complete graph and accepted,
eligible direct/Socratic candidates. Only their common eligible states enter
the experiment. MAB anchors: 40/80/120/160. TBS: 30/63/96/126/159/192, covering
three, two and one choices remaining. All arms use the same accepted pair.

The new typed RDF dossier records the established profile, recent window,
action forecast, criterion, provisional focus, objections, native proof links
and gate decision. This supplements the native graph; it does not claim that
the original native recommendation establishes the new criterion's optimum.
Direct advice chooses the best member of the accepted pair under the declared
public criterion. This new point recommendation can differ from the old native
direct candidate. Both modes use the new criterion and the same permissible
pair. Explanations retain uncertainty and alternative causes.

MAB criterion: estimated immediate reward from public current reward counts,
with a Dirichlet(1,1,1) prior. Approximate uncertainty is logged. Pooled past
outcomes can be misleading in the changing environment. High historical AND
recent switching after gains (75%, at least 12 transitions/four gain transitions)
permits a focused review. If the previous option is the best supported member
of the accepted pair, review repetition. Otherwise, if the accepted options
have unequal public values, review their accumulated reward evidence. This is
explicitly labelled evidence review, not an inactive repetition test. Otherwise
fall back to generic review. High switching is never declared a deficit.

TBS criterion: probability of attaining the block target, integrating the
public task's uniform future-offer distribution and ideal subsequent decisions.
This is an explicitly optimistic normative benchmark, not the user's forecast
or access to actual future pairs. The final-win multiplier rule is respected.
Individual focus addresses target attainment when that person's predicted
choice distribution implies regret above .015. No MAB trait transfers to TBS.

## Arms and response assumptions

Unassisted A plus five cue arms:

* `direct`: a point recommendation under the common public criterion.
* `socratic_generic`: balanced task review.
* `socratic_targeted`: person-informed focus, with generic fallback.
* `socratic_untargeted`: one focus selected by an outcome-independent frozen key.
* `socratic_focus_ignored`: display targeted wording but process generic content.

Receptiveness .6 and processing strength .5 are fixed, not fitted per person.
For Socratic review the private baseline preferences are conditioned on the
same pair, then reweighted by an explicit bounded evidence signal. MAB signals
are public reward evidence, retaining the previous option, and sampling counts.
TBS signals concern attainment, immediate expected gain and the target gap.
Generic review averages the three signals; a focused review allocates the same
total coefficient budget to one. Equal signal budget does not establish equal
human effort or comprehension. Omissions and learning coefficients are unchanged.

Three declared scenarios apply to both styles:

* `ignored`: no processing; every cue must exactly replay A, including timing.
* `review`: direct point advice or the bounded Socratic evidence review.
* `misdirected`: direct processing selects the worse public alternative and
  Socratic processing reverses the evidence signal. This is a stress test,
  not an empirically estimated rate of misunderstanding or reactance.

Misdirected processing can outperform review when public estimates are wrong.
The model never gives a personalised label an extra receptiveness bonus. It
does not parse words, ask an LLM to impersonate humans, recover explanations
from the historical data, or validate psychological mechanisms.

## Delivery factor

* `common`: one cue at every common native eligible anchor.
* `anticipation`: additional public gate, shared across styles/content. Require
  estimated avoidable loss at least 40 MAB points / .015 TBS attainment, enough
  observations, and positive assumed direct-response benefit above a cost of
  2 points / .002 attainment. Choice risk excludes omissions, which cues do not
  repair. The benefit calculation uses the observer forecast and public values,
  never the private actor distribution. This is a risk-aware gate with an
  assumed benefit screen, not a fitted human causal-benefit optimizer.
* `yoked_count`: exactly the anticipation count for this person/repetition/task,
  assigned to native eligible anchors by a frozen hash independent of outcomes.
  This is an OFFLINE experimental dose control. Its use of the eventual dose
  is not available to a deployable online policy. It never uses future reward
  estimates or treatment effects to rank anchors.

All gates reuse the same counterfactual branches. Common-opportunity style and
content contrasts isolate those factors. Anticipation versus common includes
exposure differences; anticipation versus yoked count examines selection at a
matched dose. This remains conditional single-cue testing, not an online
full-session rollout with intervention-dependent future histories.

## Outputs and controls

Keep immediate expected gain, realised gain and final primary outcome separate.
MAB uses reward points; TBS uses fraction of 24 attained targets. Preserve
behavioural diagnostics, omissions and forecast calibration. Report exposure,
focus coverage, fallbacks and per-person/profile help/interference.

Average scheduled slots within repetition, repetitions within person, then
people equally. A skipped slot contributes zero effect. Report conditional
delivered-state results separately. `summary.json` provides explicit paired
targeted–generic, targeted–untargeted, targeted–focus-ignored, Socratic–direct,
anticipation–common and anticipation–yoked contrasts, and cross-task outcomes.

Before scientific launch require four development preflight cases, active
MAB/TBS content differences, all TBS horizon strata, anticipation delivery AND
withholding, exact ignored-prompt/A and focus-ignored/generic controls. The
first development preflight exposed an inactive MAB retention-only focus.
Before scientific freezing we added the separately labelled evidence-review
fallback described above. No scientific outcomes informed that revision.
The initial 15-point MAB risk threshold delivered at every eligible development
anchor. Before scientific freezing it was raised to 40 points using only the
public forecast-risk range in those development states. This creates both
delivery and withholding in H and OH. No treatment outcome selected the threshold.

Full replay verifies every graph, forecast, distribution, continuation,
prediction artifact and aggregation. Resume refuses changed code, data or
dependencies. Completion requires `status: complete` AND `verified: true`.
