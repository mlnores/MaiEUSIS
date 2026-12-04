# TBS assistant-only streak predictor comparison

The retained synthetic TBS participants and their score reconstruction are fixed.
This experiment forecasts **recorded empirical choices**, not synthetic choices
or scores. It neither refits nor substitutes a participant model. The completed
support pilots and their frozen source remain untouched. Existing delivery
thresholds and recipient response assumptions are not changed here.

## Data and comparison

Use the verified common60 full empirical TBS histories, 192 trials each, from
`profile-fidelity-v2-received/fidelity-v2-tbs-results`. Verify every source receipt
and artifact; confirm trials1-128 exactly match the retained profiles' public
prefixes. Copy only participant identity/profile/provenance metadata, empirical
histories and fold assignments into the new numerical inputs; no full-data actor
coefficients are supplied to the fitting functions. Hash the retained private
participant file before/after the experiment to check it remains unchanged.
The source receipt records that original file's absolute location for the
read-only audit, so an archived driver does not confuse it with its own code
package. That original source file must remain available for this final check.

Compare five fixed alternatives:

1. contextual: exact retained ContextForecast, unchanged.
2. context_calibrated: switching-odds correction using current recorded context.
3. duration: add preceding equal-choice run length1,2,3,4,5+ and previous-choice
   interactions to allow different safe/risky persistence.
4. last_outcome: also add previous success/failure, its interaction with duration
   and previous choice.
5. outcome_streak: also add trailing success/failure lengths2,3,4+ within the
   current equal-choice run, with previous-choice interactions. Length1 is the
   reference, conditional on latest success/failure and choice duration.

The context-only calibration control separates new fitting/calibration from
streak information. All four fitted alternatives use the same fitting procedure,
training observations, context variables and shrinkage settings. No model is
selected or tuned using simulated scores or assisted effects.

## Prospective state and missing offers

Outcome success means positive trial points; failure means zero points on a
completed response. Timeouts/unknown choices break a streak and are not failures.
Streaks reset between eight-trial blocks. A block ending right-censors the run;
it never creates a switching label. At block starts and after omissions, all
models fall back to the exact contextual forecast because no valid previous
within-block response exists. Durations5-7 share 5+; run8 has no next within-block
choice. Outcome-run counting resets when the participant switches option.

Before each prediction, only prior actual choices/outcomes and visible task
state are available. Recorded context corrections use pressure clipped at4
after division by300, remaining/8, final-trial flag, multiplier/4.2 and final
required raw gap clipped to[-4,4] after division by300, plus intercept and previous
risky-choice flag. These feature scales are fixed before results are examined.

The historical logs do not include displayed offers. No pair is imputed or
deduced using the **current** gain. An empty offer list explicitly represents
missing offers; no invented amounts or probabilities are supplied. Current points/target/multiplier/remaining
are known before choice. Consequently this comparison assesses marginal choice
prediction using recorded state and history; it does not identify a response to
specific displayed gambles. SAFE/RISKY repetition means the action label, not
an identical offer.

## Fitting and temporal separation

Primary: fit using trials1-128 and forecast trials129-192 one step at a time.
Secondary, fixed before running: fit through64/96 and forecast the next64.
Secondary windows overlap; they are not independent replications. These people
and windows were examined in previous research; this is retrospective evaluation,
not pristine external validation.

The correction is a logistic switching model with an offset equal to log odds
of switching under ContextForecast. Predicting a switch maps to risky probability
if the previous choice was safe, and to safe probability if it was risky.
Do not include the current outcome in the features or in offset construction.

Construct causal training offsets by using trials1-32 as initial historical
context and then predicting/updating trials33 through the cutoff in order.
Regress only valid within-block transitions after this warmup. Never build
training offsets by retrospectively recounting the target row or later feedback.
Evaluation initialises contextual history using the entire allowed prefix and
then updates its recent counts with observed held-out feedback **after** each
prediction. Coefficients remain frozen throughout that evaluation window.

For each cutoff and model, fit a population coefficient vector using the48
people in other folds of the existing five-fold assignment. Ridge coefficient
10 shrinks this vector toward zero (the unchanged baseline). Then fit each
person's vector on their own allowed prefix, with ridge10 toward their other-fold
population vector. Loss is summed Bernoulli NLL plus half the ridge coefficient
times squared coefficient distance. No penalty/hyperparameter search is done.
No target-person or same-fold data enter that person's population prior; other
people's post-cutoff observations also never enter a fit. Profile labels are
for reporting only. L-BFGS-B fits must converge; analytic gradients are tested.

The raw prediction interface supports a new task (reset current streak state)
or a continuation of an observed historical prefix (explicit continuation flag).
It accepts public events and feedback, never a participant actor. A later support
experiment can apply the existing half-life20 advice carryover adjustment to
these raw forecasts. This study makes no change to that adjustment or uptake.

## Evaluation and safeguards

Primary rank: mean across people of mean held-out choice NLL. Report binary risky
choice Brier, accuracy, predicted/observed risky rates and pooled ten-bin ECE.
The baseline and candidates score exactly the same known non-timeout responses;
omission prediction is outside scope. Include all four profile groups and
duration strata. ECE is descriptive and sensitive to binning.

Paired person-bootstrap20,000, seed20261204, evaluates NLL/Brier differences from
the retained observer and nested contrasts: calibration-baseline,
duration-calibration, latest outcome-duration, outcome streak-latest outcome.
Negative differences favour the candidate. Keep every person's losses and
improvements. Intervals are exploratory/unadjusted and do not account for
model selection, source reconstruction or parameter uncertainty.

Freeze code, dependencies, inputs and design before fitting. Checkpoints use
seals and atomic replacement with a coordinator lock. Replay every population
and person fit, every empirical prediction and every aggregate before marking
complete/verified. Export all prefix128 assistant predictors with provenance;
no winner is automatically substituted into a frozen pilot. Better next-choice
prediction alone does not demonstrate improved target attainment or helpful
interventions. Full score fidelity is deliberately not an optimisation target.
