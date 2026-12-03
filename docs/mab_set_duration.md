# MAB episode duration and member-specific reinforcement

This follow-up to the [set persistence experiment](mab_set_persistence.md)
compares duration of a recent choice set, its outcome streak, and reinforcement
of its individual members. It uses the same common 60 participants, source H
parameters, timeout heads, five participant folds and matched random streams.
The [protocol](../deployment/mab-set-duration/DESIGN.txt) was frozen before the
scientific fits. The archived H and streak references are reproduced exactly.
No live actor or assistance policy is changed.

**Retention decision, 2 December 2026:** the user confirmed keeping `duration`
as the simpler research comparator and `duration_member` as the leading
prediction candidate. Their fitted profiles, code and verified evidence remain
available alongside the archived H/current-streak controls. This decision does
not promote either candidate into the application or assistance pilots.

## State before the choice

Retain the previous definition of the unordered, nested sets `S_1`, `S_2`,
`S_3`: the one, two or three most recently used distinct options in the preceding
20 trial positions within an eligible-response episode. Unavailable sets have
no features. Freeze membership before predicting the next choice; choosing
outside that membership is an exit even if it creates the next active set.

An episode continues while the exact membership of that particular set remains
unchanged. Its age counts eligible choices from formation, including the
formation trial. Age starts at one, increases through positive, zero and negative
outcomes, and restarts when membership changes. An unavailable set has age zero.
Timeouts, unknown choices and choice/model-ineligible responses clear all
history. Expiry from the 20-position history can change or remove membership.
An unchanged set can have an age exceeding 20; the lookback limits membership
availability, not episode duration.

Use six fixed age bins: **1, 2, 3, 4–7, 8–15, 16+**. Age one is the reference.
Each set gets five additional age indicators. These bins allow duration to
matter without assuming a linear or monotone effect. They do not test every
possible representation of duration or every cause of episode survival.

Set-wide runs retain the previous rules: consecutive positive or negative
outcomes across any members, capped at three; zero resets the run. Membership
change starts a new run with the formation trial's feedback. Thus run length
and episode age are distinct. A neutral outcome can leave a 12-choice episode
with no current reward run.

The member model instead maintains a signed outcome run for each option in
each unchanged set. Only visits to that option update its run. An outcome on
another member leaves it alone. Its own opposite sign starts a run of one,
and its own zero clears it. Membership change clears all member memories,
then incorporates the formation trial's feedback on the chosen member.
For a singleton, member and set-wide runs necessarily coincide.

For example, after a two-option set has formed, a success on A, a failure on B
and another success on A can leave A with two successful own visits and B with
one unsuccessful own visit. The set-wide run is only one success. The member
policy changes both where credit is applied and which visits define a run;
its comparison is a package test, not a pure causal test of credit location.

## Five conditions

| Condition | Residual choice features | Coefficients |
| --- | --- | ---: |
| H | Archived reward-learning, repetition and exploration policy | 0 new |
| Current streak | Archived membership plus set-wide sign/run effects | 21 reused |
| Duration | Membership plus five nonreference age bins per set | 18 new |
| Duration + streak | Duration plus six set-wide sign/run cells per set | 36 new |
| Duration + member | Duration plus six member sign/run cells per set | 36 new |

Each feature adds to the six-action log probabilities of the fixed H policy.
A membership or duration coefficient applies to every option in that set.
A set-wide outcome coefficient also applies to every member, whereas the member
coefficient applies only to the option with that own outcome run. One softmax
normalises all six choices, so overlapping sets remain coherent.

All-zero residuals nest H exactly. Setting the 15 age terms to zero embeds the
archived streak model in duration + streak. Setting outcome terms to zero nests
duration in either 36-coefficient family. Nesting does not imply identical
estimated coefficients under different shrinkage and feature correlations.

The main contrasts are duration + streak minus duration, to assess incremental
reward-run information after this duration control, and duration + member minus
duration + streak, to compare the memory/credit packages. Comparisons with the
archived streak policy and H are also reported. None identifies a causal
reinforcement effect: people and episodes with greater persistence are selected
into long episodes and long runs.

## Fitting and validation

Only the three new residual families are fitted. At each of eight prefix
cutoffs, 48 people outside the target's whole-person fold provide pooled
coefficients; the held-out person's own prefix then adapts that prior. Labels,
future observations, demographics and desired scores are not predictors.
Training H offsets are the matching source fits within the training prefix.
Target H offsets and timeout heads are the corresponding frozen source fits.

The protected convex choice fitter minimises summed choice NLL plus a Gaussian
quadratic penalty, with pooled prior zero/SD 0.5 and target prior pooled/SD 0.25.
Coefficient bounds are −3 to +3. L-BFGS-B, its numerical rescue and bounded
Newton polishing are unchanged. Require projected gradient at most `1e-5`.
Timing follows the adjusted choice entropy using frozen H timing parameters;
new coefficients are fitted to choice only. Shared time-dependent omission
probabilities and their matched uniforms remain identical across conditions.

Primary forecasts cover trials 151–200 from prefix 150. Seven next-25 forecasts
cover trials 26–200. Fit inputs are sliced before building their features;
feedback updates state only after its own prediction. Full-history fitted
reconstruction is reported separately from future prediction.

The scientific run has 40 training and 60 evaluation checkpoints: 120 new
pooled and 1,440 new individual residual fits. The two archived references are
reused, not counted as new fits. Each participant/condition generates 256 full
200-trial tasks, for **76,800 condition trajectories**. All states start empty
and evolve from generated feedback. Save choice, outcome, RT, timing availability,
set membership, set run, episode age and each member's run before each choice.
The six earlier array fields for H/current streak must equal their source arrays
exactly. All conditions share timeout masks.

All 100 checkpoints, forecasts, fresh arrays and aggregates must replay exactly
before the runner marks the study complete and verified. Separate scalar paths
check the vector simulator. The independent audit scans episodes backwards to
reconstruct ages and each member's own runs, checks all new penalised objectives
and optimality conditions, source bindings, fold exclusion, forecasts and cell
masses, every trajectory hash/score and sampled fresh state paths.

## Reports and limits

`summary.json` and `REPORT.txt` report future choice NLL, Brier, RT, omission
and value diagnostics, individual score/behaviour MAE and the Dual-minus-Low gap.
There are 18 outcome cells and 18 age cells in each of two scopes: descriptive
full history, and held-out trials 151–200 with prefix-only fitted forecasts.
Each cell includes opportunities, contributing people, observed stays,
participant-bootstrap intervals and predicted set mass for all five policies.
Absent opportunities remain unavailable. Set sizes have different base mass.

`FRESH_DIAGNOSTICS.json` separately measures conditional stay rates and frequency
of each cell in saved generated histories, with individual errors. The model's
mass on empirical histories and persistence in its own generated histories are
different measurements. Secondary paired score comparisons with the archived
streak model are also retained there.

Intervals use 20,000 participant bootstrap draws conditional on fits. They omit
parameter and model-selection uncertainty and are exploratory, unadjusted internal
comparisons on an already examined cohort. Primary and rolling forecasts overlap.
Gap intervals describe conditional task noise, not confidence in the fitted
population mechanism. Sparse three-failure cells remain particularly uncertain.
A prediction gain or improvement in score MAE does not establish a repair of the
MAB reversal or justify promotion into assisted experiments.

## Measured result

All 100 scientific jobs and aggregates replayed exactly. The independent audit
passed 120 pooled and 1,440 individual objectives, 2,400 forecast records,
1,200 cell records and all 76,800 trajectory hashes/scores, with 900 independently
reconstructed fresh state paths. All 116 MAB tests passed.

| Policy | Primary choice NLL | Rolling choice NLL | Full-score MAE |
| --- | ---: | ---: | ---: |
| H | 1.431178 | 1.515558 | 1,709.7 |
| Current streak | 1.406103 | 1.493605 | 1,679.4 |
| Duration | 1.387154 | 1.483870 | 1,651.1 |
| Duration + streak | 1.379641 | 1.479657 | 1,663.2 |
| Duration + member | 1.372635 | 1.472391 | 1,641.4 |

Duration alone outperforms the archived streak representation. Set-wide streaks
still add beyond these duration bins: primary paired NLL change −0.007513,
conditional 95% interval [−0.014635, −0.001114]. Member versus set-wide gives
−0.007005 [−0.014871, +0.000099] primary, narrowly including zero, and
−0.007266 [−0.010699, −0.004023] rolling. Primary Brier also favors the
member package. This supports retaining it without claiming uniform superiority
in every metric or reporting group.

Member full-score MAE improves by 68.3 points versus H and 38.0 versus the
archived streak model; the latter secondary paired interval is [−69.8, −7.6].
Its difference from duration alone remains uncertain. Switching-rate MAE
worsens from 0.0197 under H to 0.0258; the Dual–Low generated gap is only
631 versus 2,070 observed. Thus the experiment makes measurable partial
progress without an overall fidelity or reversal repair. Keep duration as a
simpler research comparator and member reinforcement as the leading prediction
candidate; the live actors remain unchanged.

See the [full findings](../reports/profile-fidelity-v2/mab-set-duration-20261202/FINDINGS.txt),
[figures](../reports/profile-fidelity-v2/mab-set-duration-20261202/FIGURES.html)
and [outcome/duration tables](../reports/profile-fidelity-v2/mab-set-duration-20261202/STAY_CELLS.html)
for the tradeoffs, sparse cells and separate reconstruction diagnostics.

## Reproduction

```bash
bash deployment/mab-set-duration/run_study.sh
.venv/bin/python -B scripts/mab_duration_audit.py
.venv/bin/python -B scripts/mab_duration_diagnostics.py
python -B scripts/mab_duration_figures.py
.venv/bin/python -B -m unittest discover -s tests -p 'test_mab*.py'
```

The runner requires the matching verified set-persistence source and numerical
packages. Results live in `reports/profile-fidelity-v2/mab-set-duration-20261202/`.
A matching verified run is validated and reused. Changed code, inputs, package
versions or engineering/scientific mode are rejected. Engineering uses four
fixed development fixtures, cutoffs 25/150/200 and four generated tasks; it is
separate from scientific evidence. The [model](../scripts/mab_duration_models.py),
[simulator](../scripts/mab_duration_simulation.py),
[runner](../scripts/mab_duration_study.py) and
[audit](../scripts/mab_duration_audit.py) preserve earlier implementations.
