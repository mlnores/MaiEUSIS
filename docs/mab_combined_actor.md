# Combined MAB actor

This experiment tests combining demographic priors, learned colour beliefs and
window correction on the retained `duration_member` actor. The purpose is to
measure which gains survive composition, including interactions and tradeoffs.
It does not assume that separately measured improvements add together. The
[frozen protocol](../deployment/mab-combined/DESIGN.txt) defines the comparison.
Earlier studies, retained reference actors, TBS and assistance policies remain
unchanged.

## Conditions and shared controls

The common 60 people retain the original five whole-person folds. Eight
conditions form a complete demographic × belief × window-correction comparison:

| Condition | Demographic policy priors | Colour belief value | Window correction |
| --- | --- | --- | --- |
| `member` | No | No | No |
| `demo` | Yes | No | No |
| `belief` | No | Yes | No |
| `window` | No | No | Yes |
| `demo_belief` | Yes | Yes | No |
| `demo_window` | Yes | No | Yes |
| `belief_window` | No | Yes | Yes |
| `combined` | Yes | Yes | Yes |

All eight include the same member-specific set/age/outcome representation. H is
an additional archived reference. `combined_always` uses the full combined
policy and the same learned gains but permits correction whenever flagged.
`combined_demo_head` instead retains the windows and adds demographic timeout
moderation. Thus there are 11 conditions, each with 256 matched fresh tasks per
person: **168,960 condition trajectories** in 660 files. These are repeated
simulations of 60 people, not additional human observations.

The main eight conditions, H and the always-eligible sensitivity share the
same time-dependent omission head and timeout masks. The demographic-head
sensitivity shares random uniforms but can have different timeout outcomes.
This separates the demographic policy/RT-prior effect from its response-status
effect. H and `member` must reproduce all eight earlier saved array fields
exactly; passive belief/observer annotations cannot change their behaviour.

## How the components interact

Demographics shift the nine non-omission H prior locations using age and
recorded sex, with the original ridge-10 regression, training-only centring,
prior scales and clipping to H bounds. This is an association used for
regularised estimation, not a causal account of age or gender. The source
recorded-sex field does not establish gender identity. Target demographic H
fits are reused exactly from the verified demographic study.

For each target fold and cutoff, the other 48 people's demographic H offsets
are refitted under that fold's own demographic prior regression. This avoids
reusing another person's source target fit whose prior might have included the
current held-out fold. The old three-start H optimiser, budgets, numerical
rescue and parameter bounds remain fixed. Those training regressions are
in-sample within the matching training prefixes; target-fold people never
enter them.

The persistence representation retains [recent sets and member memory](mab_set_duration.md):
unordered sets of 1–3 options from the last 20 positions, exact-set duration
bins 1/2/3/4–7/8–15/16+, and each member's own signed outcome run capped at
three. There are 36 residual coefficients. Zero reward clears that member's
run; another member's feedback does not. Membership change resets the set's
member memories. Timeout or invalid feedback clears episodes.

The belief state learns per-option gain/zero/loss templates from Dirichlet
counts through the stable first 50 trials, then freezes them. Subsequent
colour-wide parity beliefs use the declared blue/red hazards 1/16 and 1/4,
updated by chosen feedback. It never receives actual hidden reversals or true
payoff probabilities. Expected reward divided by 100 supplies one additional
signed choice-logit feature.

The 36 member terms and the belief term are **fitted together**, with H fixed.
The belief coefficient has physical bounds ±4 and a zero-mean SD-1 prior. For
the protected convex fitter, multiply its feature by 4/3 and use coefficient
bounds ±3 and SD 0.75; these are equivalent physical constraints. Member SDs
remain 0.5 pooled and 0.25 individual. Target member priors use the learned
pooled member means; target belief prior remains zero/SD 1. This differs from
the earlier belief study's joint refit of all H parameters and the belief term.
It tests a combined residual representation, not arithmetic addition of old
fitted coefficients or an exhaustive joint cognitive model.

The observer uses the **uncorrected combined probability**, rather than H alone,
when computing actual-choice-minus-forecast residuals. Reward residuals remain
reward/100 minus pre-feedback H Q. Within the preceding 20 trial positions it
needs eight eligible responses and choice-residual norm at least one. Two shared
gains produce a `tanh` shift bounded to ±1 per action. The correction never
enters its own reference residual buffer. Feedback enters only after its own
prediction.

For each of four demographic/belief families, fit population residuals, adapt
those residuals separately for each of the 48 training people, then estimate
observer gains against those individually adapted composite policies. This
keeps the observer calibrated to the policy it is correcting. Training uses
all flagged prefix choices; deployment is either 26–100/151–175 or always
eligible, with exactly the same learned gains. Previous windows and thresholds
are fixed rather than selected using these results.

## Validation scopes and reproducibility

Use cutoffs 100/125/150/175/200, where matching demographic source fits exist.
Primary prediction covers 151–200 from prefix 150. Four next-25 forecasts cover
101–200. The late 151–175 block and the remaining three blocks are reported
separately. **There is no held-out early 26–100 prediction claim** in this
comparison; early windows are tested only within generated full 200-trial tasks.
The rolling mean must not be compared directly with earlier 26–200 means.

Each generated full task resets all learning, set, belief and observer states.
Choices and generated feedback drive subsequent updates; empirical future,
profile labels and desired scores are not inputs. Score, switching, reward
persistence, colour, RT, timeouts and the Dual–Low gap are separate measures.
Full-history fitted reconstruction is distinct from future prediction.

There are 85 scientific checkpoints: 25 training and 60 evaluation. New fitting
procedures comprise 1,200 demographic training H fits, 75 pooled residual fits,
4,800 training-person residual fits, 100 observer gain fits and 900 target
residual fits, for **7,075** total. Archived H/member target fits and source
target demographic H fits are reuse, not new fits.

Engineering uses fold zero, cutoffs 150/200, its first three development people
and four fresh tasks per condition. This is five checkpoints and 512 new fitting
procedures. The small fixture set has no Low-expression participant, so its
Dual–Low gap is unavailable. Missing profile groups and forecast blocks remain
unavailable rather than becoming zero-valued measurements.

```bash
bash deployment/mab-combined/run_study.sh
.venv/bin/python -B scripts/mab_combined_audit.py
.venv/bin/python -B scripts/mab_combined_diagnostics.py
python -B scripts/mab_combined_figures.py
.venv/bin/python -B -m unittest discover -s tests -p 'test_mab*.py'
```

The runner verifies four frozen source studies, copies inputs/runtime/code,
seals its manifest and rejects changes to code, packages, inputs or run mode.
Every checkpoint, fit, forecast, full array/hash and aggregate must replay
exactly before complete/verified status. Separate scalar samplers check the
vector simulator. The independent audit reconstructs demographic regressions,
H and residual objectives, observer gain objectives, backward set episodes,
log-odds beliefs and direct buffer arithmetic, future losses/cells, every fresh
hash/score and sampled fresh state paths.

Results live in `reports/profile-fidelity-v2/mab-combined-20261202/`.
`summary.json`/`REPORT.txt` report matched metrics, intervals, cell counts and
observer activity. `COMPOSITION_DIAGNOSTICS.json` contains secondary saved-output
paired fidelity contrasts and factorial-average component effects. The main
comparisons are full combined versus member and its three component-drop
controls. `FIGURES.html` is standalone. `AUDIT.json`, `VERIFICATION.json` and
supplementary artifact bindings preserve validation receipts.

Bootstrap intervals use 20,000 complete-person resamples, conditional on fits.
They omit fitting/model-selection uncertainty and remain exploratory,
unadjusted internal comparisons on an already examined cohort. Primary and
rolling scopes overlap; gap intervals describe conditional task noise. A
favorable gap alone cannot justify promotion. Numerical validation does not
establish human response to assistance or a general psychological mechanism.

## Measured result and retained decision

All 85 checkpoints and aggregates replayed exactly. The independent audit passed
all 7,075 new fitting procedures, 4,620 forecast records, 2,640 cell records,
168,960 trajectory hashes/scores, 1,320 independently reconstructed fresh paths
and 3,120 aggregate means. All 122 MAB tests passed.

The complete factorial comparison does **not** establish an overall fidelity
improvement from stacking the components. Selected matched results are:

| Actor | Primary NLL | Rolling NLL, 101–200 | Full-score MAE | Dual–Low gap |
| --- | ---: | ---: | ---: | ---: |
| H | 1.431178 | 1.458166 | 1,709.7 | 441 |
| Retained member | 1.372635 | 1.406277 | 1,641.4 | 631 |
| Member + demographics | 1.372713 | 1.406318 | 1,638.6 | 615 |
| Member + window correction | 1.370732 | 1.405326 | 1,644.0 | 627 |
| Full combined, windows | 1.370147 | 1.404045 | 1,729.9 | 831 |
| Full combined, always eligible | 1.367146 | 1.402103 | 1,730.3 | 808 |

Always-eligible combined improves primary NLL versus member by −0.005490,
conditional 95% interval [−0.010908, −0.000424], and rolling by −0.004174
[−0.007630, −0.001107]. The window-limited combination's corresponding
intervals include zero. Neither demonstrates a score-MAE gain; the always
combination's point estimate is 88.9 points worse than member, with interval
[−49.7, +224.4].

Demographics contribute very little after member persistence. Belief-containing
actors move the group gap while raising score error at the point estimate.
For the window-limited combination the Low-expression mean gets closer to
observed, but the Dual mean moves farther away. Window correction gives a
small forecast gain without a demonstrated score gain. Switching remains
worse than H, and no combination reproduces the observed 2,070-point gap.

Keep the user-retained duration and member-specific candidates. Preserve the
combined conditions as research evidence, and treat correction as a forecast
sensitivity rather than a replacement actor. Detailed conditional intervals,
all 11 conditions and limits are in the
[findings](../reports/profile-fidelity-v2/mab-combined-20261202/FINDINGS.txt)
and [standalone figures](../reports/profile-fidelity-v2/mab-combined-20261202/FIGURES.html).
