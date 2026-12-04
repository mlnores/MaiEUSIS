# MAB continuation to 500 trials

Protocol fixed before inspection of outcomes beyond trial 200, 4 December 2026.
User selected 500 trials per session and continuing support at the existing
cadence. Separate study: original MAB/TBS runs and reports remain untouched.

## Population and retained mechanisms

Same common 60, same A/C/D/E/F, six paired repetitions per person: 1,800 MAB
sessions and 900,000 choices. No TBS, refitting, new score calibration, LLM calls
or selection of successful runs. Moderate score-calibrated participant, frozen
combined_always assistant and own-evidence response with half-life 20 retained.
Uptake .6, initial strength .5, direct instruction share .5. Public-only decision
boundary, feedback updates on every trial, warmup only once per session.
State and advice do not reset at trial 200. Profile labels are reporting only.

## Explicit extension assumptions

The seed and session namespaces are exactly those of the verified original
proactive-style pilot. Every first-200 public row, raw/adjusted forecast and cue
must equal its original counterpart, including recorded RT. The original task
continues its reversal law after stable trial 50: independent blue/red jump
hazards 1/16 and 1/4, swapping positive/zero outcome probabilities. Rewards,
timeouts, action and reversal streams remain condition-paired at every index.

The fitted omission logit uses normalized progress over 200 trials. Its progress
covariate is clamped at trial 200 thereafter; extrapolating its logistic time
slope to 500 is not justified by the data. Learning values, discounted counts,
episodes, member outcome runs, belief updates and rolling correction continue.
Both actor and observer use H (no latent attention mechanism); no other active
time-progress covariate needs extension. Recorded-RT availability repeats the
original 200-entry availability mask; RT values use new keyed draws, never replay
empirical RTs. This metadata mask has no effect on H choices or reward learning;
no timing/fatigue claims are made. All fitted coefficients and the moderate score
anchor/weight remain fixed. There is no empirical human benchmark after 200.

C/D prompts occur at 20,40,...,500 (25 total). E/F keep the same evidence/risk
thresholds and ten-trial cooldown, with a ten-prompt cap through trial 200 and a
25-prompt session cap after trial 200. The latter is a ceiling, not a requirement
to deliver 25. This preserves the first 200 trials and continues the approved
support policy. Dose is endogenous in personalized arms: E-C/F-D compare full
policies, not personalization alone with matched prompt counts.

## Analysis planned before late outcomes

Report cumulative paired reward over A through trial 500, absolute rewards,
late-only cumulative paired reward rebased to zero at 200, delivery timing,
profile and participant heatmaps. Summarize checkpoints 200/300/400/500 and
disjoint intervals 1-200,201-300,301-400,401-500, plus all 201-500. Inspect late
reward per trial: a growing cumulative difference need not mean accelerating
benefit. Compare late gain/trial to first-200 gain/trial with a paired contrast.
Report all ten condition contrasts, especially E-C and F-D, with paired CIs.

Average six repetitions within each person before analysis. Resample people
20,000 times (seed 20261204 plus fixed group offset); same resamples at every
time and condition within a profile. Pointwise 95% percentile bootstrap intervals
are exploratory/unadjusted and omit fitted-model/response uncertainty. Repeats
are not extra participants. Show help/tie/loss at the person mean level.
Do not claim monotonicity from a positive late endpoint; inspect the disjoint
windows and within-window fluctuations. No post-outcome policy tuning.

## Verification

Hash-bound original scientific source, input snapshots, numerical Python and
transitive original implementation; freeze extension code and protocol before
the pilot. Four existing development fixtures (one per profile) precede the full
run. Their ignored-support controls must reproduce A over all 500 trials.
Every scientific session must exactly reproduce its saved original first 200
rows and cues. Omissions match across conditions, reward accumulation and prompt
spacing/caps are checked. Atomic sealed checkpoints support resuming. Independently
rerun all 360 jobs and require complete numerical trajectory/cue equality before
verified completion. Recompute summary and validate plot endpoints and controls.
