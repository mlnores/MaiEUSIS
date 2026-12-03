# MAB window observation and correction

Implemented on 2 December 2026 as a separate reconstruction experiment. The
observer records mismatches around trials 26–100 and 151–175 and tests a bounded
change to the synthetic actor's choice probabilities. It leaves task rewards,
group assignments and the live assistant unchanged. The periods were selected
after inspecting this cohort, so their evaluation remains exploratory.

## Observation before each choice

The observer uses the preceding 20 trial positions, including missed trials.
It compares eligible observed choices with the fitted H model's conditional
probabilities. For each option it records two features:

```text
choice residual[a] = sum(I(past choice == a) - H_probability[a]) / sqrt(max(1, n))
reward residual[a] = sum(I(past choice == a) * (past_reward/100 - H_Q_before_feedback[a]))
                     / sqrt(max(1, n))
```

Here `n` is the number of eligible known responses in that buffer. Reward
residuals use model-eligible feedback and are centred across the six options.
Timeouts provide no selected-option reward evidence. A flag requires at least
eight eligible responses and a choice-residual Euclidean norm of at least one.
This fixed threshold is a heuristic, not a significance test or proof of a
latent strategy change. Reward losses alone cannot activate it.

For example, repeated selection of an option more often than H forecasts gives
that option a positive choice residual. Whether that warrants increasing its
forecast probability depends on the fitted correction gains; a profile label
or low score never determines the direction of correction.

## Bounded correction

Two shared signed gains form one correction per action:

```text
shift[a] = tanh(g_choice * choice_residual[a] + g_reward * reward_residual[a])
corrected_probability = softmax(log(H_probability) + shift)
```

The maximum absolute logit shift is one. When the evidence flag is off, or the
condition does not permit correction, the original H probabilities are used.
Zero gains exactly recover H. The recorded-RT mean follows the entropy of the
resulting choice distribution. The shared-time omission head is identical across
conditions; corrections never alter the task's reward probabilities or scoring.

## Conditions and information boundaries

| Condition | Observer | Correction permission |
| --- | --- | --- |
| `baseline` | Passive assessor diagnostics | None |
| `observe_only` | Records lagged mismatches | None; all baseline arrays must match exactly |
| `window_correction` | Records throughout the task | Flagged trials in 26–100 or 151–175 |
| `always_correction` | Records throughout the task | Any flagged trial |

Both correction conditions share the same gains. They have identical forecasts
inside the selected windows when evaluated on the same recorded history. Their
predictions outside the windows and their fresh generated trajectories can
differ. Earlier corrected choices can change subsequent feedback and learning;
turning correction off does not reset those consequences.

Triggers use past choices, rewards and model forecasts only. Current selected
action, reward and RT are evaluation fields, not trigger inputs. Hidden MAB
probabilities, actual reversals, profile labels, demographic categories and
desired group scores are excluded. Fitted H values belong to the research
reconstruction model; this observer is not an interface granting those values
to the interactive assistant.

## Training and chronological evaluation

Five folds exclude the whole target fold, leaving 48 training people and 12
test people. At each cutoff, correction gains use only the training people's
records through that cutoff and their matching-prefix H fits. The pooled choice
negative log likelihood uses fixed H probability offsets, with zero-centred
SD-0.5 gain priors and bounds `[-2,2]`. Three starts use L-BFGS-B for at most 500
iterations, with rescue to 2,000 only if no start converges. No gains or
thresholds are tuned against the target people's future or profile score gaps.

Cutoffs are 25, 50, 75, 100, 125, 150, 175 and 200. Early H population and target
fits are new; later fits and omission heads reuse the verified pooled source.
The target's own H adaptation uses only their observed prefix. After each
cutoff below 200, the next 25 trials are predicted sequentially. Baseline H and
the observer are initialised from the known prefix under the then-current fit.
Refreshing the fit can refresh historical buffer forecasts; this is not a
claim that the newly fitted probabilities were the original forecasts made
when those past choices occurred.

The primary periods are 26–100 and 151–175, reported separately and together.
Other forecast trials are 101–150 and 176–200. The `late50` summary combines the
two rolling blocks 151–175 and 176–200, including the refit at 175. It differs
from an earlier experiment's single fixed-fit 150→200 forecast. Overlapping
summaries are not independent replications.

Training H offsets are in-sample within the training prefix. The safeguards
are whole-target-fold exclusion and next-block target evaluation, rather than
an assertion that every training offset is itself a held-out forecast.

## Fresh tasks and observation records

Full-history reconstruction uses the original full-200 H parameters, gains
learned from the other 48 people's full histories, and 256 matched fresh tasks
per person and condition. Each generated observer starts empty and sees only
its own generated feedback. It does not import historical future choices or
force a target score. Full-history reconstruction is separate from future
prediction. The 61,440 condition trajectories include exact observation-only
duplicates of the baseline; the empirical sample remains 60 people.

Each compressed participant job contains:

| Field under `result` | Contents |
| --- | --- |
| `parameters`, `heads`, `gains` | Matching cutoff H parameters, omission heads and learned gains |
| `models[condition].forecasts` | Chronological next-block observations for trials 26–200 |
| `models[condition].full_history_observations` | Separately labelled by field as full-fit reconstruction records |
| `models[condition].fresh` | Fresh-task outcome and activation summaries |
| `models[condition].array_file` | Saved full trajectories and observer flag/strength/shift arrays |
| `controls` | Source, observation-only, omission and calendar checks |

Trial records include the previous-response count, choice and reward residual
features, mismatch strength and flag, baseline and corrected probabilities,
bounded shifts and whether correction was applied. Choice/reward fields and
prediction losses describe what was subsequently observed. Records combine
these for inspection; only the lagged fields drive the correction.

## Running and inspecting the experiment

From the repository root:

```bash
bash deployment/mab-window-observer/run_study.sh
.venv/bin/python -B scripts/mab_window_audit.py
python scripts/mab_window_figures.py
```

These commands require the frozen source studies and matching numerical
environment. A matching completed run validates and reuses its outputs. The
audit and figure tools do not refit or simulate.

Results are under
[`reports/profile-fidelity-v2/mab-window-observer-20261202/`](../reports/profile-fidelity-v2/mab-window-observer-20261202/).
[`OBSERVER.html`](../reports/profile-fidelity-v2/mab-window-observer-20261202/OBSERVER.html)
has a participant selector and displays forecast loss, mismatch strength,
correction magnitude and red-option probability through the trials. Shaded
periods identify when window correction is permitted. The curves share actual
recorded feedback; they are not counterfactual human intervention outcomes.
[`FIGURES.html`](../reports/profile-fidelity-v2/mab-window-observer-20261202/FIGURES.html)
provides aggregate comparisons, and `OBSERVER_INDEX.json` points to raw fields.

The frozen [protocol](../deployment/mab-window-observer/DESIGN.txt),
[observer](../scripts/mab_window_observer.py),
[runner](../scripts/mab_window_study.py) and
[fresh simulator](../scripts/mab_window_simulation.py) define the implementation.
[`FINDINGS.txt`](../reports/profile-fidelity-v2/mab-window-observer-20261202/FINDINGS.txt)
separates predictive gains from unresolved score fidelity and the MAB reversal.
The wider [profile design](synthetic_profile_design.md) explains the baseline.
