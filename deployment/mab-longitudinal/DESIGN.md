# Persistent participant calibration across six MAB sessions

Protocol fixed before inspecting longitudinal gains, 4 December 2026. A separate
study of the same 60 people, five A/C/D/E/F conditions, six chronologically ordered
500-trial sessions and the retained moderate participant. No TBS or actor changes.
The verified 500-trial resetting-observer experiment is the matched comparator.

## The isolated change

Each participant × condition has a separate calibration chain. A new task session
resets learned option values/counts, reversal beliefs, episodes/streaks, rolling
correction, public value estimator, warmup, cooldown and active advice. The source
combined_always parameters remain fixed. Across sessions, only a new regularised
choice-forecast calibration and its past public fitting observations persist.
The participant still starts every session as before. No private actor parameter,
score anchor, desired score, profile label or future outcome enters calibration.

Calibration is an additive multinomial-logit residual applied to the assistant's
public no-NEW-advice forecast, after accounting for existing advice carryover.
Eleven coefficients describe six centred arm intercepts, estimated Q/2,
previous-choice repetition, previous-choice × last observed reward/200,
discounted-count novelty 1/sqrt(1+count), and log forecast probability/4. Each
feature column is centred over six actions. All features use the assistant's
own pre-choice state and public prior feedback. No actor state is supplied.

Zero coefficients exactly reproduce the original forecast. At session end, fit
all eligible public response trials accumulated in earlier completed sessions,
including the just-completed one. Newly prompted trials and omissions are
excluded: the scored forecast assumes no NEW prompt; existing carryover is
already included in its offset. Coefficients stay frozen within the next full
session, so session s uses only sessions 1..s-1. Session 1 is an exact control.
The end-of-session-6 fit is stored for audit but does not affect any scored trial.

The convex objective is summed negative log choice probability plus independent
zero-centred Gaussian penalties. Prior SD .75 for arm biases, .5 for five other
coefficients. Bounds ±3 for biases/confidence, ±1.5 for the other four features.
L-BFGS-B uses deterministic warm starts, maxiter 500 (2000 rescue on numerical
nonconvergence), ftol 1e-12, gtol 1e-6 and maxls 50. No penalty/bound selection
uses study outcomes. This initial variant does not estimate new learning rates
or suggestion uptake; uptake .6 and all recipient processing stay fixed.

Only E/F can change operative delivery/content through these forecasts. A/C/D
also get independently accumulated shadow calibrations for forecast assessment;
their actions and reward/RT paths must match their saved counterparts in all
six sessions. All conditions' session-1 rows, forecasts and cues match exactly.
Calibrations never transfer between conditions or people. Repetitions now denote
successive encounters; they are not exchangeable independent encounters with
an unchanged assistant. Order 1..6 is prespecified; no order search.

## Two evaluations, separated

1. Closed-loop longitudinal E/F policy versus the original resetting observer,
   using the identical participant/task/choice random namespaces. Report reward,
   prompts, actual timing, silent-response NLL/Brier/accuracy by session and
   profile, and paired person-average effects for sessions 2–6 and all six.
2. Fixed-trajectory shadow prediction on the original saved A/C/D/E/F runs.
   Replay their public observer state exactly, train only on earlier completed
   sessions of the same condition, and compare forecasts on identical saved
   silent response trials. No new environment, choices or prompts are executed.
   This separates forecast reconstruction improvement from policy-induced changes
   in the evaluated choices. A separate calibration chain serves this audit.

The assistant's original advice response assumptions are unchanged. Lower NLL or
Brier is improved forecasting, not proof of higher reward. New-prompt prediction
is not scored against a choice changed by that prompt. No newly targeted benefit,
gate threshold, prompting budget, calibrated participant or historical prior is
selected after inspection. Warmup/risk rules and the 25-prompt cap (10 through
trial 200) are exactly those of the source 500-trial extension.

## Estimation and verification

Prespecified primary policy contrasts: longitudinal-minus-reset E and F reward
averaged within person over sessions 2–6; report all-six and per-session effects
as secondary. Primary predictive contrast: fixed-path NLL change over sessions
2–6, by condition. Also show Brier, accuracy, prompt dose, all A/C/D/E/F gains
over A, E-C/F-D, source profile groups and individual heatmaps. Reuse 20,000 paired
person-bootstrap draws, seed 20261204 plus fixed group offset. Keep each person's
six-session chain intact; intervals are exploratory/unadjusted and conditional
on the fitted and authored models. No human validation beyond trial 200.

Four predefined development fixtures precede the full study. Freeze code, inputs,
source receipts, numerical environment and protocol. Require fresh task state,
chronological session access, no within-session coefficient updates, converged
fits, exact first-session control and exact A/C/D action/RT paths. Save hashes
of all fitting observations, pre/post coefficients and full public trajectories.
Checkpoint whole participant chains so sessions cannot race. Independently rerun
every chain, including fixed-path forecasts and calibration fits, before verified
completion. Recompute aggregates and validate offline HTML chart controls.
