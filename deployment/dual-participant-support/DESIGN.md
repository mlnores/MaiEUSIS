# Dual participant variants and independent behavioural observers

This is a new frozen experiment, prepared for the Linux guest on the Proxmox
server at `mlnores@10.42.0.11` (`compute-01`). Existing studies and interactive
application actors stay separate. Preparing the bundle does not launch a server
run. No API key, external model service, native library or compiler is needed.

## Retained models and selection

MAB participant variants:

- **member**: H plus duration and member-specific outcome runs. This is the
  retained balanced behavioural reconstruction, with full-200 fitted parameters
  and the source shared-time omission head.
- **score_moderate**: the same member actor plus the frozen cap-0.50 static anchor
  mixture from the score-priority study. It is the recommended outcome-first
  compromise, not the absolute minimum-score-error variant. A strong cap-0.99
  variant matched totals more closely but distorted behaviour much more.

Both profiles are retained explicitly. Neither is silently promoted to the
interactive application. All learning and episode memory follows each generated
session's own feedback; the score variant has no target-deficit controller.

MAB observers, crossed with both participants:

- **combined_always**, primary: demographic prior, member persistence, learned
  colour belief and past-only bounded mismatch correction. It had the lowest
  primary held-out choice NLL in the combined comparison (1.367146).
- **member**, comparator: the simpler retained behavioural model (1.372635 on
  that same measure). It is not claimed to be the absolute best forecaster.

Observer coefficients come from the original **first 150 historical trials**.
Population priors and correction gains use the other 48 people in the person's
fold. The target's own prefix estimates its individual coefficients; demographic
conditioning is inherited through its previously fitted demographic prior.
Selection of these families already examined this cohort, so the final 50
historical trials are an internal check, not a new independent test set.

Every new synthetic session resets Q values, counts, repetition/episode memory,
belief templates and mismatch buffers. Only fixed prefix-fitted parameters
transfer. Public feedback, including assisted feedback, updates inferred state;
assisted choices never refit observer parameters. Predicting assisted choices is
reported separately from the unassisted prediction comparison.

TBS uses one common retained `goal_previous_gain/state_ridge10` participant and
the existing public contextual-frequency observer. Original historical offers
are missing, so the actor's latent-offer reconstruction is not supplied to the
assistant. There is no new TBS score-calibration variant or duplicated TBS
population. Its common task remains a task-specific comparison, not evidence
about the MAB generator mismatch.

## Cohort, sessions and matching

Use the common **60** people, excluding E002/E003, with **six paired repetitions**
per person. Each repetition completes MAB200 and TBS192. A job is one complete
person/repetition package: **360 jobs**, 80 full sessions/job, **28,800 sessions**
and **5,713,920 trials**, excluding preflight and verification replay.

The MAB factorial is 2 participant variants x 2 observers. Each cell has one
unassisted A and five support arms under three response scenarios (16 sessions).
TBS has one common cell of 16 sessions. Unassisted paths duplicated across MAB
observers must be identical; they are controls, not additional people.

All arms, observers and participant variants use the same named task, action,
reward, omission and recorded-time random streams within person/repetition.
Offers/reversals and action-specific potential rewards use the original task
law. Changed choices can change realised rewards and subsequent state. All
evaluation streams use a new study namespace, disjoint from score calibration
and earlier evaluation namespaces. No outcomes are rewritten or runs discarded.

## Common delivery and public targeting

Every supported session receives ten reviews before choices at 10%,20%,...,100%
of task progress: MAB 20,40,...,200 and TBS 19,38,58,77,96,115,134,154,173,192.
This preserves equal timing and dose; unassisted A receives none. Every arm then
continues on its own evolving history. Ten fixed points are scheduled support,
not an estimated optimal intervention policy.

Before feedback the observer predicts the next choice. At a review, public
quality estimates and forecast-weighted disadvantage choose a focus:

- MAB quality is the existing Dirichlet(1,1,1) current-session reward estimate.
  The shadow gate requires at least 20 public trials, at least 4 observations of
  the currently best estimated arm, and predicted immediate disadvantage >=40
  points. If qualified, review repetition when that best arm was the previous
  choice, otherwise review reward evidence. No qualification gives balanced
  generic review.
- TBS quality is target-attainment probability under the public uniform future
  offer law and optimal future decisions. The gate requires at least 20 historical
  and 8 current records and predicted disadvantage >=0.015. Qualifying cases
  review the target gap; others receive balanced review.

These are authored evidence thresholds. Pooled MAB estimates can lag reversals;
minimum counts are not calibrated confidence or evidence of expected treatment
benefit. **The gate is logged in shadow mode and never suppresses delivery.**
Gate frequency is not a measured false-positive rate. Changing delivery would
require a separately declared experiment and a treatment-benefit criterion.

The public selector receives only prefix-fitted observer predictions, projected
public histories and currently visible task options. It never receives the
participant's full-fit coefficients, private Q state, score anchor/weight, target
total, profile label, hidden reward probabilities or future outcomes. A private
executor obtains the participant baseline only after the public decision.
Full historical trials151-200 are accessible only to the validation evaluator.

## Support arms and response assumptions

- `generic`: split the review coefficient budget equally across three public
  signals.
- `targeted`: allocate the same budget to the forecast-selected focus, falling
  back to generic when evidence is insufficient.
- `untargeted`: choose a signal using a frozen outcome-independent key.
- `focus_ignored`: show targeted wording but execute generic processing.
- `history_shuffled`: use a fixed donor's prefix-fitted observer and attributed
  historical prefix; keep the actual participant's current public history.

The donor is a deterministic rotation of the full 60. This is an attribution
control, not an independent extra participant or a refitted observer.

Retain the earlier authored response: reweight the participant's complete action
distribution by `exp(direction * 0.5 * public_signal)` and mix 60% reviewed with
40% original preferences. All signals are bounded and use the same coefficient
budget. `review` uses the signal, `misdirected` reverses it, and `ignored` applies
no change. These do not estimate actual comprehension or human response to AI.
No language-model service is called. Reading costs and added physical deadlines
are absent; MAB recorded RT depends on executed choice entropy and TBS timing
remains a placeholder. Parameters/omission draws are unchanged by support.

Required exact controls: ignored equals A, focus_ignored equals generic, every
supported arm has the same ten review indices, omissions are unchanged, changing
only the observer cannot change A, and A agrees with the independent original
scalar sampler for each participant variant/task.

## Analyses and interpretation

Primary contrast: targeted minus generic final MAB points, **separately for each
participant/observer pair**, and TBS fraction of 24 targets attained. Primary MAB
observer is combined_always; member is a declared predictor sensitivity. Also
report support minus A, targeted minus untargeted, focus_ignored and shuffled
history, and review/misdirected/ignored scenarios separately.

Average repetitions within person, weight people equally, then use 20,000 paired
person bootstrap draws. Report person-level help/harm/ties and all four original
profiles, which never enter prediction or targeting. Report paired differences
of targeted-generic effects between participant variants and between observers.
Do not treat duplicated A paths, trials, reviews or repetitions as new people.

Keep human prefix 150 → 151–200 validation, fresh unassisted synthetic prediction
and assisted-path prediction scopes distinct. Save pre-choice probabilities on
every trial, choice NLL/Brier/top1 accuracy and confidence bins; compare observer
performance under both generators, and log focus/active-response/shadow-gate
coverage on both unassisted and supported paths. Report paired observer and
participant differences in unassisted prediction and shadow-gate rates. All
assisted forecasts remain in raw session records for diagnosis.

Matching scores can overdisperse the cohort and change switching/adaptation.
Support conclusions are stronger when their direction survives both participants
and attribution controls; cross-generator agreement does not prove human benefit.
Intervals omit fitting, selection and response-mechanism uncertainty and are
exploratory/unadjusted. This does not resolve MAB reversal mechanistically.

## Freezing and recovery

Selected fits and histories are bound to verified source manifests and file
hashes. The portable input receipt, all shipped scripts/runtime code, exact
package versions, local Python/platform and protocol are frozen at prepare.
Preparation on Linux creates a new platform-specific manifest; never resume a
Mac checkpoint on Linux. No source study or fitting chain is needed on the VM.

Four development fixtures must pass the complete sequential preflight, including
an active targeted/generic response contrast in each cell. Fixtures are chosen
by pre-existing development/profile membership, without inspecting treatment
effects. Checkpoints are atomic, sealed and protected by a single-coordinator
lock. Changed inputs/code/packages/platform/protocol/mode/repetitions reject a
resume. Completion requires full numerical replay and aggregate verification;
`run_complete` alone is not verified completion.
