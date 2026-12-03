# MAB choice set persistence and outcome streaks

Implemented and tested on the common 60 participants on 2 December 2026.
This experiment measures commitment to recent unordered sets of one, two or
three options after one, two or three-or-more consecutive positive or negative
outcomes. It compares H, set membership alone, membership plus the latest outcome,
and membership plus outcome streak length. It is separate from the window
observer and does not apply its corrections or alter the live assistant.

## Active sets and episode rules

Before predicting trial `t`, define `S_k(t)` as the `k` most recently used distinct
options within the preceding 20 trial positions and the current contiguous
eligible-response episode. If fewer than `k` exist, that set is unavailable.
Sets are unordered and nested. They are frozen before the current choice is
seen: choosing outside the set is an exit even though that option may enter
the following trial's updated set.

For example, `{A, B}` can remain unchanged across `A, B, B, A`. A subsequent
choice of `C` is an exit from `{A, B}`; it is not retrospectively counted as a
stay in the newly formed `{A, C}`. This timing rule prevents circular measurement.

After feedback, update the sets for the next trial. If membership changes,
start a new episode and count the current outcome as its first when the new set
is available. If membership stays unchanged, a consecutive outcome of the same
nonzero sign increments its run. Switching between members preserves an
unchanged set. A positive reward is success; a negative reward is failure.
Zero is neutral and resets the run while retaining the set. Timeouts and
unknown or ineligible responses clear the episode. Expiry from the 20-position
history can also make a set unavailable.

Runs are capped at three: `3+` means three or more, not exactly three. The new
20-position set history is distinct from H's exponentially discounted sampling
counts, which retain their fixed 0.98 factor.

## Measurements

There are 18 cells: three set sizes times success/failure times run length
1/2/3+. Each cell records the number of eligible next choices, stays within
the frozen set, participants contributing observations, observed stay rate and
the model's predicted set probability. An absent opportunity is unavailable,
not evidence of zero persistence.

The tables report both all 200 trials descriptively and heldout trials 151–200
using prefix-only fitted forecasts. Raw rates pool opportunities. Their 95%
intervals resample complete participants, retaining each person's cell counts;
episodes and nested observations are not treated as independent trials.

A three-option set naturally receives more probability than a singleton.
Comparisons therefore include H's probability mass for the same set on the
same history. Also, a long streak requires an episode to have survived: rising
stay rates can reflect persistent people or episodes, rather than a causal
effect of successive wins or losses. The predictive controls test whether the
streak representation adds useful information, without identifying causality.

## Coherent choice models and pooling

All models retain the same source H parameters and shared-time omission head.
New coefficients adjust the six-action logits jointly:

```text
new_logit[a] = log(H_probability[a])
            + sum_k I(a belongs to S_k) * (membership_coefficient[k]
                                         + applicable_outcome_coefficient[k])
P(choice = a | response) = softmax(new_logit)[a]
```

| Condition | New coefficients | Outcome information |
| --- | ---: | --- |
| `H` | 0 | Existing H baseline |
| `set_only` | 3 | Membership only |
| `last_outcome` | 9 | Membership plus success/failure sign for each set size |
| `streak` | 21 | Membership plus six sign/run cells for each set size |

Neutral state activates membership only. All-zero coefficients recover H;
equal sign-specific coefficients across run lengths nest `last_outcome` inside
`streak`. Joint action probabilities automatically give coherent masses for
nested sets. Signs are unconstrained: no win-stay, lose-shift or monotonicity
is imposed. Coefficients describe residual effects beyond H's existing
repetition and reward-repetition terms, not independently identified traits.

At each cutoff, five folds exclude the whole target fold, leaving 48 people
for population fitting and 12 held-out people. Fit the shared coefficient vector
with zero-centred prior SD 0.5. Adapt the target vector using only that person's
prefix with prior centred on the other-person vector and SD 0.25. Bounds are
`[-3, 3]`. These fixed shrinkage rules borrow information for sparse cells;
the 18 outcome cells are not fitted as unrelated frequencies per person.

The objective is summed conditional-choice negative log likelihood plus the
quadratic prior penalty. Fixed H offsets make each conditional objective
strictly convex. L-BFGS-B starts deterministically from the prior mean, with
numerical rescue and bounded Newton polishing only if convergence/gradient
accuracy requires it. Projected gradients must be at most `1e-5`. Timing does
not determine the new coefficients; it is evaluated separately using the
resulting choice entropy and unchanged H timing nuisance parameters.

H fits and omission heads are frozen source receipts from the
[window-observer study](mab_window_observer.md). Training H offsets are in-sample
within the matching training prefix; target-fold exclusion and next-block
evaluation are the prediction safeguards. The population fit uncertainty and
uncertainty in H are not propagated through this empirical-Bayes procedure.

## Prediction and fresh tasks

Cutoffs are 25/50/75/100/125/150/175/200. Primary prediction fits through 150 and
forecasts 151–200 sequentially. Seven rolling next-25 blocks cover 26–200;
their training sets are nested and they overlap the primary scope. All feature
and fit inputs are restricted to the appropriate prefix. No current reward
enters its own choice feature. No labels, demographics, desired scores or
hidden MAB states become predictors.

Full-history reconstruction uses 256 matched fresh tasks per person and
condition, 61,440 sessions in total. Sets and runs start empty and evolve from
each actor's own generated feedback. The original task law, random keys,
timeout draws and RT-availability masks remain matched. Full-history fitted
reconstruction and raw full-history cell tables are not future forecasts.

The prespecified measures are primary/rolling choice NLL and Brier, separate
RT/omission/value diagnostics, fresh score and behavioural fidelity, and the
Dual–Low gap. The primary incremental contrast is `streak − last_outcome`.
Secondary post-hoc fresh-cell diagnostics also inspect conditional stay
probabilities and how often the states are reached, using saved arrays without
fitting or generating further tasks.

## Results and retained status

Primary choice NLL falls from 1.431178 under H to 1.406103 under the streak
model. The streak-minus-H change is -0.025076, conditional 95% participant
interval `[-0.040373, -0.010064]`. Streak length adds information beyond the
latest outcome: change -0.007153 `[-0.015722, -0.000168]`; the rolling contrast
is -0.005640 `[-0.009057, -0.002480]`. These internal, unadjusted comparisons
are not independent human validation.

The model also reconstructs staying after three-or-more successes more closely.
In saved fresh tasks, pooled stay rates for sets of sizes 1/2/3 change from
78.5%/77.9%/80.0% under H to 88.8%/91.4%/91.9%, compared with observed
89.3%/92.0%/93.0%. This is a full-history reconstruction diagnostic. Three-failure
cells are sparse: only 11/19/25 opportunities in the original full histories.

Individual score MAE changes from 1,709.7 to 1,679.4 points, with paired change
interval `[-70.2, +11.4]`; the gain is uncertain. The Dual–Low gap changes from
441.3 to 580.5 points, still far below 2,070 observed. Retain the model as a
useful research candidate for set-persistence behaviour and prediction, without
declaring an overall score/reversal repair or replacing live actors.

## Running and artifacts

From the repository root, with the frozen source studies and numerical environment:

```bash
bash deployment/mab-set-persistence/run_study.sh
.venv/bin/python -B scripts/mab_set_audit.py
.venv/bin/python -B scripts/mab_set_diagnostics.py
python scripts/mab_set_figures.py
```

Results are in
[`reports/profile-fidelity-v2/mab-set-persistence-20261202/`](../reports/profile-fidelity-v2/mab-set-persistence-20261202/).
[`STAY_CELLS.html`](../reports/profile-fidelity-v2/mab-set-persistence-20261202/STAY_CELLS.html)
contains all 18 cells with counts, coverage and intervals;
[`FIGURES.html`](../reports/profile-fidelity-v2/mab-set-persistence-20261202/FIGURES.html)
contains aggregate comparisons.
[`FINDINGS.txt`](../reports/profile-fidelity-v2/mab-set-persistence-20261202/FINDINGS.txt)
interprets both the gains and remaining limitations.

There are 100 scientific checkpoints, 120 pooled coefficient fits and 1,440
individual coefficient fits; no new H fits are counted. All fits, empirical
cells, forecasts, full arrays and summaries replayed exactly. The independent
audit reconstructs sets and episodes backward from histories, checks source
binding and whole-fold exclusion, shrinkage objectives and optimality, predicted
probabilities, cell counts and fresh hashes/states. All 107 MAB tests passed.

The [frozen protocol](../deployment/mab-set-persistence/DESIGN.txt),
[model](../scripts/mab_set_models.py),
[simulator](../scripts/mab_set_simulation.py) and
[runner](../scripts/mab_set_study.py) define the procedure. Participant jobs store
each prefix fit at `result.models[variant].fits[cutoff]`; names and priors must
accompany the coefficient vector. Fresh arrays include pre-choice `set_masks`
and signed `streaks`. `FRESH_SET_DIAGNOSTICS.json` is separately labelled
post-hoc analysis. Verification, independent audit and derived-artifact receipts
preserve the distinction between implementation consistency and empirical gain.
