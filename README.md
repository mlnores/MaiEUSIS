# Socratic teammate prototype

A local, runnable first prototype for the controlled MAB and TBS tasks in
[the design note](docs/socratic_ai_design_note.tex), informed by *The Sophist Machine Needs Productive
Ignorance* and [the meeting notes](docs/MeetingNotes_SocraticAIforDecisionMaking.pdf) (13 October 2026).
The standalone `mab_tbs_web_demo` includes the updated outcome-history and reward/probability visuals.
The Socratic prototype extends a separate copy of its
runner, retaining its reward rules, key mapping, outcome sampling, timeouts,
fixation intervals, and conditional final-trial multiplier.

## Run

From this directory, with Python 3.10 or later:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-research.txt
.venv/bin/python -m socratic_prototype.server
```

Open **http://127.0.0.1:8765** for tasks and
**http://127.0.0.1:8765/inspector.html** for the researcher inspector.
RDFLib is required for graph-grounded assistance. The research requirements also
install optional pgmpy and pySHACL integrations. No build step, account, or API key
is needed for reviewed-template language.
Use `--port 8766` if the port is occupied. Sessions persist in
`socratic_prototype/data/sessions.sqlite3`; `--data-dir /path/to/data` selects a
separate study store. The service binds only to loopback. It has no authentication
or multi-user hosting configuration and is intended for a local prototype.

1. Enter a participant pseudonym or choose one under **Known pseudonyms**, then
   select the short or full protocol. Saved names come from the current data store.
2. Complete **unassisted calibration** in MAB and TBS under that pseudonym.
3. Select **Comparison session**, its assistance condition, and the two completed
   calibration sessions. Calibration and comparison protocol lengths must match.
4. Run either task. Choices remain yours; prompts may be disputed, dismissed, or
   marked helpful. “Fewer prompts” changes the subsequent cooldown.
5. Use the inspector to step through evaluations and feedback, examine supporting
   and opposing reasons, validate replay, and export JSON or RDF.

For a quick inspectable walkthrough, generate explicitly **synthetic** sessions:

```bash
.venv/bin/python -m socratic_prototype.demo
```

This creates completed short calibrations and personalised Socratic sessions for
`synthetic_demo`. They appear in the inspector. To try personalised gameplay
immediately, enter that pseudonym and select Comparison session. The synthetic
calibrations exercise the software; they are not fitted human data. Use a separate
`--data-dir` for actual participants.

## Research profile design

The [synthetic participant profile design](docs/synthetic_profile_design.md)
documents the common 60-person research cohort, separate MAB and TBS actors,
learning and choice equations, timing and timeout processes, latent TBS offers,
fitting priors, validation roles, demographic variants and assistance-response
assumptions. Each person has individual task parameters; the four original
profile labels are reporting groups rather than four scripted actor policies.
The illustrative UI fixtures below and the assistant's calibration models have
separate purposes and schemas.

**Retained status on 2 December 2026:** keep the existing research baselines and
preserve the demographic and task-structured belief variants for research.
The latest belief experiment moved the MAB Dual–Low gap toward the observed
value but did not establish better future-choice prediction or individual score
fidelity. It has not replaced the baseline or changed the interactive actors.
The dated pilot records below retain their original actor and policy versions.

## Synthetic prototype profiles

Create five clearly labelled synthetic pseudonyms with completed MAB and TBS
calibrations in the same data directory as your server:

```bash
.venv/bin/python -m socratic_prototype.profiles --data-dir /tmp/maieusis-first-test
```

| Pseudonym | MAB calibration pattern | TBS calibration pattern |
| --- | --- | --- |
| `synthetic_broad_sampling` | Cycles through all six options | Alternates SAFE/RISKY without a pressure rule |
| `synthetic_persistent` | Keeps choosing red2 despite mixed feedback | Always chooses SAFE |
| `synthetic_fast_updates` | Generated using fast learning and strong value sensitivity | Risk increases moderately with pressure |
| `synthetic_pressure_up` | Moderate value updating | Risk increases with target pressure |
| `synthetic_pressure_down` | Same MAB baseline as pressure_up | Risk decreases with target pressure |

The default is the short protocol: 40 MAB and 24 TBS trials per pseudonym.
Use `--protocol full` to generate full-protocol calibrations, or repeat `--profile
NAME` to select particular profiles. The command reuses completed fixtures for
the same generator/runtime configuration, resumes matching partial fixtures, and
never replaces existing participant sessions. New runtime configurations can
produce additional baseline sessions under the same synthetic pseudonyms.

Reload the page, choose a name under **Known pseudonyms**, select **Comparison
session** and the matching protocol, and choose E/F to use its calibrated model.
The next task choices are still yours; selecting a profile does not activate an
autoplayer. Both calibrations are supplied so manual calibration is unnecessary
for these synthetic examples.

Profiles are fitted through the ordinary calibration pipeline from deterministic
scripted histories. They are not human measurements, validated cognitive types,
or records generated by the original experimental schedules. Scripted timing
values are placeholders. Fitted parameters need not recover their generating
settings exactly. Calibration exports carry `synthetic: true` and a
`synthetic_profile` definition; subsequent comparisons record
`uses_synthetic_calibration` and labelled calibration sources without declaring
the user's new choices synthetic. The inspector displays this distinction.

## Study conditions and timing

The meeting notes describe alternatives for discussion, not an agreed protocol.
The agreed comparison uses A/C/E/D/F: a no-assistance baseline and a 2 × 2
comparison of direct versus Socratic assistance and personalisation. Assignment is manual, not randomised, and no protocol is preregistered.
All comparison groups have the same completed unassisted calibration, but only
E/F supply those calibrated estimates to the intervention policy.

| Condition | Policy inputs and delivery |
| --- | --- |
| A | No assistance; matched neutral preparation window |
| C | Generic task-aware direct recommendations |
| E | Personalised task-aware direct recommendations |
| D | Generic task-aware Socratic questions |
| F | Personalised task-aware Socratic questions |

Condition B has been removed; new sessions support only A/C/E/D/F. Generic assistance uses public task
information without a calibrated participant model. Direct messages recommend a
specific option with a graph-supported comparison criterion and explanation;
Socratic messages invite examination without prescribing an action. Both retain
uncertainty and the participant's final choice. No personalisation bonus is used.

E/F now [learn from observed task behaviour and reactions to assistance](docs/observed_personalisation.md).
They maintain uncertain task-choice forecasts and separate direct/Socratic uptake
estimates, then use them to reduce redundant prompts and adjust delivery timing.
“Fewer prompts” acts immediately; dismissal and silence are not automatically
treated as rejection. C/D retain common delivery defaults. The assistant never
receives synthetic actors' true response parameters. This update requires fresh
calibrations/sessions; completed pilot reports describe their recorded older policy.

Socratic D/F now provide [evidence-backed comparison guidance](docs/socratic_guidance.md):
MAB now uses a [shared ranking and performance gate](docs/simulation/mab-shared-ranking.md):
C/E recommend the first-ranked option, while D/F compare the first two. All four
conditions require evidence of poor recent performance and estimated improvement
headroom before intervening. Successful persistence alone remains silent.
TBS compares SAFE/RISKY tradeoffs and final-trial attainment when
applicable. Each alternative has accepted graph reasons. Comparison details stay
visible alongside the question, with TBS offer details revealed only when its task
choices appear. For MAB, the synthetic participant weights the pair using its own
learned preferences, then blends it with baseline preferences according to
receptiveness. These are new processing assumptions; completed pilots remain
historical baselines and do not measure this update.

New synthetic experiments use [one participant-response rule](docs/simulation/single-response.md).
The `none` and `recent` variants are retired. MAB uses the same profile-based
conditioning and receptiveness calculation for direct and Socratic support,
with one versus two offered options. A new
[MAB pilot template](docs/simulation/profile-response-pilot.json) plans 48 jobs
for 16 actors and three repetitions. The completed fair sweep below used the
preceding delivery policy. The experiment with observed-behaviour
personalisation is now [complete at all three receptiveness levels](docs/simulation/observed-mab-receptiveness.md).

The [personalisation and simulation guide](docs/simulation/README.md) describes
the separate task actor, assistance-response model, assistant's participant model,
graph reasoning and intervention policy, with a runnable matched five-condition
experiment. Its illustrative response scenarios are assumptions, not measured
human attitudes or evidence that assistance improves decisions.

The [empirical reconstruction guide](docs/empirical_profiles.md) provides the
Irena handover importer, frozen 62-person registry and 16/46 split, original MAB
actor, provisional TBS state/feedback actor, held-out prediction and fresh-run
checks. Missing historical TBS offers remain unknown; offer responsiveness and
AI-response assumptions are recorded explicitly in each generated cohort bundle.
The [current design](docs/synthetic_profile_design.md) explains the later common
60-person cohort and research refinements separately from that legacy pipeline.

The historical [reconsideration sensitivity pilot](docs/simulation/reconsideration.md)
compared no strategic revision, the current heuristic and a recent-feedback rule
under fixed response coefficients. Its development-16 full-protocol specification
supported frozen inputs, checkpointed jobs, matched controls and paired analysis.

### Development pilot status on 10 November 2026

Status checked on **10 November 2026**: the first development-16 pilot is complete,
with **48/48 jobs, 480 comparison sessions and 96 calibration sessions**. All 96
cross-mechanism control checks and 64 no-revision checks passed. There is one
repetition per individual, with responsiveness 0.5 and no added reactance,
distraction or omission; individual baseline omission rates remain in force.

Direct recommendations produced larger mean gains in this simulation. Socratic
effects depended on the processing assumption: personalised MAB questions changed
from +81.25 points under `current` to −156.25 under `recent`, relative to A.
TBS produced identical personalised/non-personalised choice trajectories within
each style. These are conditional synthetic outcomes, not established human
effects. See the [completed pilot results](docs/simulation/reconsideration.md#completed-development-pilot)
for the full comparison and limitations.

The TBS personalisation audit has begun, but its full report remains pending.
A [new guided pilot](docs/simulation/guidance-pilot.md) was launched on
**11 November 2026** and completed on **13 November 2026**, retaining all three
mechanisms and three matched repetitions per development individual: 144 jobs,
1,440 comparisons and 288 calibrations. All 480 matched controls passed. A
[separate final heatmap report](docs/simulation/guidance-pilot.md#final-heatmap-report)
shows group/individual effects and personalisation contrasts. A separate
[parallel process scheduler](docs/simulation/guidance-pilot.md#parallel-execution)
can reuse the frozen run's completed jobs, execute four jobs concurrently, and
prioritize a first matched repetition across all profiles. The
[paper draft](paper_drafts/README.md) still reflects its 6 November cutoff and
has not yet incorporated the completed full-pilot results.

A [MAB-only receptiveness sensitivity experiment](docs/simulation/mab-receptiveness.md)
completed on **14 November 2026** at 0.25/0.5/0.75, using one eight-worker
process pool. It retains the development 16, three repetitions and all mechanisms;
all 291 new jobs and 1,008 matched controls passed, including full-protocol bridge
checks for the reused 0.5 MAB reference. Its report has heatmaps per receptiveness
value and trends by archetype and overall, separate from the completed pilots.

A [fresh matched MAB comparison](docs/simulation/fair-mab-receptiveness.md)
completed on **15 November 2026** at 0.25/0.5/0.75 under the shared-ranking,
performance-gated, single-response design. All 144 jobs finished: 576 fresh
assisted sessions, 144 fresh A checks and 144 calibrations. All 144 baseline
checks and 96 cross-level calibration checks passed. Its separate report has
heatmaps, receptiveness trends and paired style comparisons. C/E and D/F have
identical trajectories in this configuration, explicitly labelled in the report.
Historical assisted outcomes are excluded from the new estimates.

A [MAB experiment with observed-behaviour personalisation](docs/simulation/observed-mab-receptiveness.md)
completed all 144 jobs on 16 November 2026. It uses the same 16 actors, three repetitions,
0.25/0.5/0.75 receptiveness and five conditions, with fresh 200-trial calibrations
and comparison sessions. Its [report](socratic_prototype/data/observed_mab_receptiveness_20261115/receptiveness_report.html)
contains cluster and individual heatmaps, receptiveness trends and paired
personalisation contrasts, keeping C/E/D/F separate. All 144,000 comparison
trials were numerically audited; previous reports remain separate historical results.

The corresponding [TBS receptiveness pilot](docs/simulation/observed-tbs-receptiveness.md)
completed on 17 November 2026 on the 64-worker VM: all 144 jobs, 16 development
actors, three repetitions, receptiveness 0.25/0.50/0.75 and fresh A/C/E/D/F sessions.
The [interactive TBS report](socratic_prototype/data/tbs_vm_report_20261117/receptiveness_report.html)
has group/individual heatmaps, receptiveness trends and paired contrasts. Its
primary outcome is target-attainment change in percentage points; multiplied
score is kept separate. All 138,240 comparison trials were numerically checked.
Generic direct support has the largest overall mean gain at all three levels in
this simulation. Report tie counts use integer target totals, correcting 13
floating-point near-zero classifications while preserving the frozen analysis.

### Environment and interface integration

Environment execution is modular too: each registered task owns its synthetic
actor, private simulator, metrics, graph criterion and browser adapter. A study
JSON selects environments, protocols, calibrations and conditions for both the
server and simulator (`--study PATH`). MAB/TBS remain the default. A runnable
[REFERENCE study](docs/simulation/README.md#study-configuration-and-new-environments)
checks a third environment through the full pipeline; it is an engineering
fixture, not a validated research task. See the
[extension contract](docs/task_modules.md#adding-another-task).

The default language layer uses reviewed templates in every condition. An
experimental Ollama mode can now compose new questions for D/F from a
condition-filtered evidence package. C/E retain reviewed direct recommendation wording.
An empirical comparison requires piloting the provider layer, fixing its
model/version and language mode, and agreeing the study protocol.

A **four-second preparation window** is used in all conditions, then the original
**five-second choice window**. MAB preparation precedes the next options display
and uses previous feedback. The first MAB window has no prior feedback. TBS shows
the target and progress during preparation; its SAFE/RISKY choices, amounts and
probabilities appear only when preparation ends. Evaluation onset is logged after
the choices are rendered, and the five-second response timer starts then. Keyboard
and mouse choice input is disabled during preparation; number-key attempts are logged.
On desktop, the teammate occupies a dedicated right-hand column alongside the
task. It stays in view while scrolling, with its own scrolling for long content.
Below 1100px the layout stacks the teammate above the task; the panel never
overlaps choice controls.

The teammate panel remains visible during preparation, evaluation, commitment,
feedback, fixation and between-trial pauses. A delivered intervention is highlighted
and labelled active through the end of its trial. When silent, the panel is dimmed;
the last message remains readable and is explicitly labelled as a previous
intervention. It is replaced only by a new delivered intervention, and cleared for
a new session. The text area, feedback buttons and Save response button remain
visible throughout the task. They are enabled only for an active intervention in
the current trial; they are disabled while silent, after submission, and after the
trial ends. There is no Reply toggle or previous-question selector. **Save response** explicitly
submits one reply per intervention, with a **Response saved** acknowledgement only
after server confirmation. At trial end the response window closes. A visible
**Reply closed** status explains that no answer is expected to the dimmed question.
The composer remains readable but disabled, and an unfinished draft is clearly
labelled as not submitted. Each new intervention starts with a fresh, enabled
composer; old drafts cannot be submitted against a new context.

An answer explicitly submitted while active can finish saving after the window
closes. If saving fails, Retry saving resends only that immutable submission; it
does not reopen the expired question for editing. Number keys typed in the response
field do not choose a task option. Task timers continue while composing. No new
replies are offered during silent trials, between-trial pauses or after completion.

A text-only submission uses neutral `feedback: "reply"`; it is not labelled a
dismissal. Helpful/Disagree/Fewer prompts/Dismiss are optional feedback selections
submitted with Save response. Disagree can contest the original hypothesis and
Fewer prompts changes frequency. Plain text is recorded as attributed self-report;
there is no automatic conversational answer. Optional interpretation and researcher
review are described below. A submitted reply retains its original decision, trial,
hypothesis and TBS block, even if its acknowledgement is delayed. It never rewrites
past decisions. Existing hypothesis correction expiry (eight trials from the
original intervention) and task/block scope still apply. The storage API retains
support for origin-linked delayed reports and exact retries; the participant UI
accepts new replies only while the intervention is active.

Generation runs inside the fixed window. Late messages are not displayed and
receive an unexposed delivery record; API acknowledgements do not extend that
window. Delivery acknowledgements are saved at trial end. A response explicitly
submitted during that trial is queued until delivery is acknowledged, then saved
before task feedback is sent to the model. A transport retry preserves the already
submitted payload. Completed task events remain closed. The
delivery's `reading_exposure_ms` measures
the active, highlighted display through that trial, rather than preparation alone.
`PREPARATION_END.reading_exposure_ms` measures only its preparation portion.
Browser `INTERVENTION_ACTIVE_END` records close the active interval;
`INTERVENTION_VISIBILITY_END` additionally records total visible time, including
dimmed display across silent trials or pauses, until replacement or session end.
These are display durations, not evidence that the participant read the text.
Logs also distinguish generation latency, request round-trip time, late arrival,
and early attempts. Backend validation and saving
can add infrastructure delay between trials. The inherited browser timing is
uncalibrated software timing, with no EEG triggers or physical onset measurement;
this implementation has not been validated for laboratory acquisition.

## Calibration logic

Calibration fits a small task-specific behavioural model from an unassisted run
(condition A). It estimates patterns in observed choices, with uncertainty;
it does not measure participant intent, confidence or reasoning ability. Fitting
is numerical Python code and does not require an LLM.

### Collection and completion

| Protocol | MAB calibration | TBS calibration |
| --- | --- | --- |
| Short | 40 trials | 24 trials (3 blocks) |
| Full | 200 trials | 192 trials (24 blocks) |

The profile is saved when the complete calibration is finished. An early-ended
run does not produce an eligible completed calibration. Timeouts count as finished
trials for protocol completion but are excluded from fitting. All non-timeout
calibration choices enter the fit; fitting is not restricted to the intervention
policy's recent-evidence window.

### MAB: learning rates and choice sensitivity

[`tasks/mab.py`](socratic_prototype/tasks/mab.py), functions `rl` and `calibrate`,
evaluates 27 combinations under equal prior weights:

| Parameter | Meaning | Grid values |
| --- | --- | --- |
| `alpha_plus` | Update rate for nonnegative prediction errors | 0.15, 0.45, 0.75 |
| `alpha_minus` | Update rate for negative prediction errors | 0.15, 0.45, 0.75 |
| `beta` | Sensitivity of predicted choices to learned option values | 0.5, 2, 5 |

For each combination, option values start at zero. Before each observed choice,
the model computes its probability using `softmax(beta * Q)`. After the outcome,
it updates the selected option:

```text
prediction_error = outcome / 200 - Q[selected]
alpha = alpha_plus if prediction_error >= 0 else alpha_minus
Q[selected] += alpha * prediction_error
```

The sign concerns whether the outcome was better or worse than expected, rather
than simply whether the reward was positive or negative. Each combination is
weighted by the likelihood of the observed choice sequence given preceding
outcomes. The code normalises these weights and saves marginal posterior means,
2.5%–97.5% posterior intervals, usable sample count, assumptions and evidence IDs.
It does not select a single winning parameter combination.

### TBS: choice sensitivity to target pressure

[`tasks/tbs.py`](socratic_prototype/tasks/tbs.py), functions `tbs_pressure_model`
and `calibrate`, evaluates 25 equally weighted intercept/slope combinations:

```text
intercept in [-2, -1, 0, 1, 2]
slope in [-3, -1.5, 0, 1.5, 3]
pressure = max(0, target - points_before) / remaining_decisions
x = clamp((pressure - 150) / 150, -2, 2)
P(RISKY) = 1 / (1 + exp(-(intercept + slope * x)))
```

Observed SAFE/RISKY choices determine the likelihood weights. The saved profile
contains the slope's posterior mean and 95% interval, probability of a positive
slope, usable sample count, assumptions and evidence IDs. This exploratory model
uses pressure alone; option values and the final multiplier are not separate
explanatory features. A low sensitivity estimate cannot establish constraint neglect.

### Reuse in comparison sessions

The study configuration in [`study.py`](socratic_prototype/study.py) currently
requires completed MAB **and** TBS calibrations before any comparison session.
This is a study-design choice; each task uses only its own profile. The server
checks participant pseudonym, task, completion, matching protocol, model version
and task-module compatibility before accepting selected sources. Existing completed
calibrations can be reused; comparison sessions store their source IDs, profiles
and event digests for traceability.

Only E/F load a calibrated participant profile. A/C/D do not use fitted personal
parameters to select assistance. In E/F:

- MAB reuses the fitted mean learning rates and `beta`, while option values reset
  to zero and update from the new session's feedback. These learned values feed
  the mismatch check used by the premature-exploitation hypothesis. Not every
  hypothesis depends on calibration: underexploration uses current sampling and
  persistence statistics.
- TBS uses its calibrated baseline in the provisional constraint-neglect model:
  weak pressure sensitivity requires at least six calibration observations and
  `p_positive_sensitivity < 0.4`. The separately reported current-session pressure
  model is refitted from current-session observations with its original equal
  grid priors; the calibration posterior is not its prior.

Saved calibration profiles remain fixed during comparison. Model estimates supply
premises to graph argumentation; graph warrants and the delivery policy determine
assistance. Calibration does not change task rewards, probabilities or scoring.

### Current limits

There is no pass/fail performance score, model-fit acceptance threshold or minimum
usable-sample requirement for completing calibration. Many timeouts can therefore
leave broad, prior-driven estimates despite a completed run. The grids, priors and
short protocol lengths are prototype choices, not empirically validated measures
of a participant's cognitive characteristics. The six-observation gates in some
reasoning rules are separate from calibration completion.

## Productive ignorance in the implementation

- **Observations:** permitted option displays, selected choices, rewards, timeouts,
  and response times. Timeouts never enter the reward-learning model as arm losses.
- **Environment estimates:** MAB has symmetric Dirichlet reward beliefs and a
  Bayes-factor comparison of stationary vs unknown-split outcome histories.
  Reward noise remains an alternative to a change. TBS exposes gap, pressure,
  immediate EV, and exact current final-trial attainment arithmetic.
- **Participant estimates:** MAB uses a coarse Bayesian calibration grid over dual
  learning rates and softmax sensitivity, then resets Q values in the new session.
  TBS uses an exploratory grid-based Bayesian logistic pressure-policy model.
  Parameter intervals and assumptions are retained; no task-to-task transfer of
  participant tendencies occurs.
- **Hypotheses:** underexploration, premature exploitation, feedback overweighting,
  and possible constraint neglect are task-scoped inferences with supporting
  trials, provisional posteriors, alternatives, and revision conditions. Neither
  persistence nor response time is turned into overconfidence or hesitation.
- **Reasoning:** graph argumentation is the sole source of live reasons and
  objections. Scoped SPARQL schemes construct strict/defeasible proofs and attacks.
  The delivery policy maps their conclusions to permitted communication, then
  applies usefulness, interruption cost, frequency and actual-delivery cooldown.
  Bayesian confidence never becomes an argument priority.
- **Unresolved arguments:** rejected warrants cannot create interventions.
  Authored clarification questions can address an undecided conflict in D/F;
  conventional conditions withhold advice based on that undecided warrant.
  Incomplete or unavailable reasoning fails closed to silence in every condition.
- **Silence:** recorded for every eligible point, with its rationale. No language
  request is made for silence.
- **Corrections:** self-reports are attributed evidence, never silently promoted
  to facts. Disagreement contests the named hypothesis for a configured window;
  it undercuts the graph's model-challenge warrant while unrelated task arguments remain available.
- **Traceability:** immutable input events, snapshots after evaluation and feedback,
  provenance, epistemic labels, model/policy versions, and configuration hashes
  support deterministic replay. Invalid candidate updates do not partially commit.

The epistemic core uses RDF claims with annotations and relations including
`supportedBy`, `dependsOn`, `contradicts`, `revises`, and `opposes`. Ontology 0.2
adds a shared `task:` layer and separate `mab:`/`tbs:` namespaces for mechanics,
states, observations, goals and calculations. Derived values link to input states,
named versioned rules, units and evidence; estimates remain explicitly inferred.
Python computes the models and JSON snapshots remain the canonical records.
Selected local SHACL modules validate new graph entities and their context before
commitment when pySHACL is installed. Full exported graphs can also be audited.

MAB/TBS models, event boundaries, task-specific checks and RDF projections live
in registered Python task modules. New sessions freeze module/ontology versions
and definition-file hashes; original core URIs and legacy exports remain supported.
See the [task module and extension guide](docs/task_modules.md).

The separately versioned `arg:` extension adds structured propositions, argument
schemes, rule applications and attacks. The inspector exposes derivations,
accepted/rejected/undecided labels, source records and open critical questions.
An estimate or attributed report remains uncertain even when its argument is
accepted. Argumentation definitions, backend and limits are frozen into new
sessions. Historical traces remain readable and exportable; replaying a prior
policy requires its recorded software version. No saved decisions are migrated.
See the [graph argumentation guide](docs/graph_argumentation.md) for semantics,
limits, task extension hooks and synthetic examples. Restart the research server
and create a new session to use graph-grounded interventions.

For a concrete audit of what is represented in RDF versus JSON, see the
[MAB/TBS ontology walkthrough](docs/ontology_examples/README.md), with synthetic
examples, validated Turtle exports and executable SPARQL queries.

## Information boundary

The browser task runner knows evaluator truth to sample outcomes. Its full logs
still include hidden MAB probabilities and volatility checks. **They are not sent
to the teammate service.** The browser projects an allowlist of public fields and
the server independently rejects unknown fields, including nested probabilities,
actual shifts, random draws, and future outcomes. It also validates task rules,
choice identities, horizon, target/multiplier pairing, order, and score arithmetic.

Teammate JSON/RDF and calibration contain only permitted observations. The separate
“Download logs” browser export is evaluator data; the researcher must retain it
separately for regret or hidden-state ground-truth analysis. Those browser logs
are not durably stored by this server and must be downloaded before closing the
page or starting a new task. The client-side runner is not a tamper-resistant
experiment runner; its developer tools can inspect its hidden variables.

## Reasoning and research libraries

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-research.txt
.venv/bin/python -m socratic_prototype.server
```

`pgmpy` enables the hand-designed discrete network's exact variable-elimination
queries. Without it, a standard-library exact conditional calculation uses the
same CPTs. `rdflib` executes the argument schemes and is required for assistance. Without it,
tasks and Python record validation still run, but graph reasoning is explicitly
unavailable and assistance remains silent. `pyshacl` adds graph validation; without
it, the inspector reports that SHACL **was not executed**. Runtime backends are recorded and replay rejects
backend or model/policy drift instead of claiming an old trace was reproduced.

The relevant library APIs are described in the [pgmpy inference documentation](https://pgmpy.org/examples/Inference_Discrete_BN.html)
and [pySHACL documentation](https://github.com/RDFLib/pySHACL).

## Optional bounded LLM layer

### Local Ollama (preferred)

Install [Ollama for macOS](https://ollama.com/download/mac), launch the app, then
download a local model. [Qwen3 4B](https://ollama.com/library/qwen3:4b) is a starting
point for this bounded wording task; its suitability and latency need testing.
If Ollama is already installed, skip installation. No additional Python package
or API key is required for this adapter.

```bash
ollama pull qwen3:4b
cd "/Users/martinlopeznores/Desktop/Irena Danilovska"
source .venv/bin/activate
export SOCRATIC_LLM=ollama
export OLLAMA_MODEL=qwen3:4b
python -m socratic_prototype.language --check
python -m socratic_prototype.server
```

Open `http://127.0.0.1:8765`. If the Ollama app is not running, start it or run
`OLLAMA_NO_CLOUD=1 ollama serve` in a separate Terminal. Do not start a second
Ollama server if one is already listening. For the macOS app, Ollama documents
`launchctl setenv OLLAMA_NO_CLOUD 1` followed by restarting the app to
[disable cloud features](https://docs.ollama.com/faq#how-do-i-disable-ollama-cloud-features).

The adapter uses Ollama's native [`/api/chat`](https://docs.ollama.com/api/chat)
and [JSON-schema structured outputs](https://docs.ollama.com/capabilities/structured-outputs),
with streaming and thinking disabled, temperature zero, and a ten-minute
model keep-alive. It accepts loopback HTTP addresses only (default
`http://127.0.0.1:11434`, optionally set with `OLLAMA_BASE_URL`), bypasses HTTP
proxies, rejects redirects and `:cloud` model tags, and never sends OpenAI
credentials. Disable cloud features in Ollama itself too, especially if using
custom model aliases. Models must be downloaded before use; the adapter does
not pull them automatically.

`--check` exercises the actual validation with synthetic setup data and warms
the model, allowing up to 60 seconds (`--timeout` overrides that setup limit).
Success reports `ollama-bounded`; fallback reports its reason and exits with
status 1. This does not change the experiment's timing. Policy 0.2 allows
3 seconds for generation, increased from 0.8 after a successful user-reported
warm Qwen3 4B setup check took 2.79 seconds (the first took 7.85 seconds).
These checks establish connectivity and validation, not latency for actual
trial prompts. The four-second preparation period remains fixed, leaving only
about one second for reading a message arriving after three seconds, before
allowing for other backend work. Warm the model before sessions and inspect
recorded `generation_ms`, `fallback_reason` and actual reading exposure.
Late results remain unexposed. Restart the prototype server and start new
sessions to use this policy. Existing sessions retain their recorded settings;
replaying them requires the matching policy configuration. Freeze the policy
and model version before collecting study data.

### OpenAI (alternative)

The OpenAI adapter is opt-in and reads credentials only from the server environment:

```bash
export SOCRATIC_LLM=openai
export OPENAI_API_KEY='your-key'
export OPENAI_MODEL='your-structured-output-capable-model'
python3 -m socratic_prototype.server
```

This adapter uses the [Responses API and structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses).
Both adapters may select an approved wording variant for an already-selected action and
claim list. The backend rejects different actions, fabricated evidence, arbitrary
prose, and proposed promotion of an inference to a fact. For this first version,
model updates remain the job of the deterministic model services; LLM updates
must be empty. Missing credentials, provider failures, and invalid proposals fall
back to the reviewed template and are recorded. Silence bypasses generation.
In bounded mode, only the selected action, opaque claim IDs and approved messages
go to the provider. Generated mode receives the explicitly projected evidence
described below. A complete session and hidden evaluator state are never sent.
Replay uses the recorded validated language result and makes no API calls.

### Generated questions and shadow evaluation

Start by evaluating alternatives offline. This writes a JSON report and matching
HTML review page, without changing sessions or displaying generated text to participants:

```bash
export SOCRATIC_LLM=ollama
export OLLAMA_MODEL=qwen3:4b
python -m socratic_prototype.shadow --fixtures --output shadow_report.json
```

The synthetic scenarios cover MAB/TBS uncertainty, personalisation, conventional
condition boundaries, ambiguous feedback and quoted instruction attempts. To
evaluate a new-format exported teammate trace instead:

```bash
python -m socratic_prototype.shadow --trace exported_teammate.json --output trace_review.json
```

Reports include the evidence, reviewed baseline, generated question or rejection,
latency, estimated time left in the preparation window, and unfilled human-review
fields. These estimates exclude other backend work and browser transport.
Inspect semantic grounding, uncertainty, condition fidelity and usefulness;
passing hard checks does **not** establish these qualities. JSON-schema validation
and literal evidence references do not prove that a question's meaning is supported.

For an explicitly experimental live run after reviewing shadow outputs:

```bash
export SOCRATIC_LANGUAGE_MODE=generated
python -m socratic_prototype.language --check
python -m socratic_prototype.server
```

Restart the server and start new sessions. D/F may receive a newly composed short
question after backend-rendered context. Questions must preserve the policy action
and evidence/uncertainty references; they cannot introduce model updates. Hard
checks reject numerical prose, several directive/diagnostic cues, invalid
references and malformed/overlong output. Invalid or slow generations fall back
to the reviewed message. The four-second preparation window remains fixed, and
late results remain unexposed. No second LLM call or automatic repair consumes
the remaining window. Use `SOCRATIC_LANGUAGE_MODE=bounded` to retain the original
wording-selection mode. Generated mode currently uses local Ollama only.

Optional response interpretation is separately enabled with
`export SOCRATIC_INTERPRET_RESPONSES=1` before starting new sessions. For E/F,
Ollama may propose a literal strategy quotation or contestation of the delivered
hypothesis. Proposals remain pending until accepted/rejected in the inspector.
Accepted interpretations are attributed self-reports and can affect future
hypotheses only within their original task/block and expiry window. Fitted
parameters and observed facts are never overwritten. Response generation can
add backend delay; it is separately logged. Both switches default to the original
bounded wording and disabled response interpretation.

Language mode, provider, requested model, local endpoint and contract versions
are frozen into new sessions without API keys. Replay revalidates the recorded
question/interpretation and uses recorded researcher reviews without contacting
Ollama. Older bounded traces remain inspectable; replay still requires their
original model/policy/backend and implementation versions.

See [the implementation and evaluation guide](docs/llm_generation.md) for the
output contract, researcher review workflow, and limitations.

## Descriptive summaries and verification

JSON exports contain descriptive session summaries. To collect all summaries:

```bash
python3 -m socratic_prototype.analysis --output pilot_summaries.json
```

The summaries include task outcomes, switching/exploration, response times,
timeouts, intervention/silence counts, exposure, and attributed feedback. Regret
is left uncomputed without evaluator truth. Reasoning quality, appropriate
reliance, subjective confidence, causal benefit and workload are explicitly
unmeasured. Satisfaction and compliance are not treated as effectiveness.
Primary endpoints, assignment/counterbalancing, participant consent, analysis,
and calibration-length adequacy need an agreed pilot protocol.

```bash
.venv/bin/python -m unittest discover -s tests -v
PYTHON=.venv/bin/python node tests/test_browser_contract.cjs
node tests/test_teammate_presentation.cjs
node tests/test_participant_selector.cjs
node tests/test_inspector_contract.cjs
node tests/test_demo_visuals.cjs
```

The Python tests exercise both provider request/response contracts with mocked
transports, local-only Ollama routing, generated-question checks, condition-filtered
packages, shadow reporting, reviewed self-report updates, safe fallback and replay without generation,
plus all five conditions in complete short MAB/TBS sessions,
replay, correction/revision, uncertainty, information boundaries, language-output
validation, score rules and the actual HTTP handler via an in-memory transport.
The task JavaScript contract test executes the actual extended task scripts against
the real Python store, using a minimal DOM and accelerated clock. It verifies
complete task runs, delivery, persistence, replay, and the public event contract;
it does not establish real-browser appearance or physical timing. The teammate
presentation test checks persistent active/silent states, explicit replies,
current-trial reply expiry, fresh drafts, queued submission, immutable retry, input focus,
passive visibility, late results and cancelled-run isolation. A separate
inspector contract test executes the actual review controls and verifies acceptance
requests, reviewed-state rendering and preservation of past decisions.

Task-module checks cover a third task through the common graph pipeline,
version/document drift, historical exports, numerical RDF provenance and conditional
multiplier behaviour. Graph checks cover multi-step discovery, objections,
grounded cycles/defence, priorities, propagation, state isolation, attributed
contestation, epistemic preservation, construction limits, SHACL and replay.
Delivery-boundary checks cover graph-only candidate provenance, all five conditions,
short-horizon clarification, rejected warrants, actual objections in language
packages, condition-filtered proof closure and unavailable/incomplete reasoning.
RDF-dependent checks skip explicitly without RDFLib; a socket check can skip
where binding is forbidden.

Empirical checks cover source joins and missingness, the original MAB forward
calculations, training/evaluation separation, frozen provenance, provisional TBS
fits and actor exports. Reconsideration checks cover distinct processing targets,
matched controls, private evaluator fields, deterministic replay, interrupted
attempt preservation and exclusion of capped runs from full-protocol estimates.

MAB/TBS task and inspector JavaScript contract tests passed, including fixed
preparation timing and interpretation review. Complete short generated-mode
MAB/TBS sessions and replay passed with a mocked provider, with and without the
research libraries. Earlier scripted full protocols completed and replayed:
MAB 200 choices and TBS 192 choices.

Live HTTP transport, visual browser QA and live generated questions for trial
prompts remain unverified. Ollama's loopback API was unreachable from the
implementation session; generated-mode setup and shadow CLI checks correctly
reported fallback and wrote separate reports. The user previously reported
successful bounded setup checks with Qwen3 4B: 7.85 seconds initially and
2.79 seconds warm. Those timings do not establish performance of the new question
or response-generation prompts. Both provider transports passed mocked tests.
No model or intervention effect is empirically validated.

## Deliberate modelling limits

The supplied empirical handover now supports the original fitted MAB actor and
a provisional TBS state/feedback reconstruction, documented in the empirical
guide. Historical TBS offers remain unavailable, so that actor's offer sensitivity
is an explicit assumption. The assistant retains separate exploratory models.
MAB's change belief
compares unknown categorical regimes, not the original-vs-swapped ideal observer
with known likelihoods. It is bounded by the participant-visible information;
initial hidden reward probabilities are never supplied as priors. TBS pressure
sensitivity is a proposed, coarse extension, with option-value and horizon effects
not separately identified. Its posteriors do not establish intent or neglect.

`policy.json` and the Bayesian CPTs in `bayes.py` are explicit **provisional**
parameters. They are frozen into each session, not claimed optimal or preregistered.
Sensitivity/calibration studies, independent effectiveness evaluation and richer
statistical analysis (e.g. PyMC) remain research
work. The purpose of this milestone is a runnable, inspectable intervention loop.


The bounded upward TBS personalisation extension and its separately prepared
three-arm pilot are documented in the [compute-01 runbook](deployment/tbs-proactive/RUNBOOK.md)
and [observed personalisation notes](docs/observed_personalisation.md).
It compares suppression-only reference scheduling, evidence-gated increases,
and count-matched generic controls. The completed receptiveness pilot remains
unchanged. The new pilot completed on compute-01 on **18 November 2026**:
144 jobs, three arms, 432 calibrations, 2,160 comparisons and 414,720 comparison
trials. All 288 count matches held, and all 720 reference sessions exactly
reproduced the previous pilot. The rule increased prompt counts modestly, with
small, mixed target-attainment effects relative to reference.

See the [interactive proactive report](socratic_prototype/data/tbs_proactive_report_20261118/proactive_report.html),
[written results](socratic_prototype/data/tbs_proactive_report_20261118/summary.md)
and [audit record](socratic_prototype/data/tbs_proactive_report_20261118/report_audit.json).
The completed runtime and raw export remain preserved; reporting uses a separate
derived directory.


The [full-cohort MAB/TBS pilot](deployment/full-cohort/RUNBOOK.md) is implemented
at fixed receptiveness **0.6**: all 62 frozen reconstructed actors, A/C/D/E/F,
three matched repetitions, 186 work packages, 1,860 comparisons and 372 calibrations.
It shares calibration within each actor/repetition, checkpoints completed sessions,
separates evaluation/development/all-cohort summaries and keeps task units separate.
The [design](docs/simulation/full-cohort-mab-tbs-design.md),
[configuration](docs/simulation/full-cohort-mab-tbs.json) and
[local validation record](deployment/full-cohort/validation/validation.json) accompany
the new `deployment/full-cohort/full-cohort-bundle.tar.gz` snapshot. The scientific
run completed on **19 November 2026**, with all 186 work packages, 1,860 comparisons
and 372 calibrations. The original deployment bundle and raw export remain frozen.

The [offline full-cohort report](socratic_prototype/data/full_cohort_report_20261119/full_cohort_report.html)
contains 114 figures, all 62 actor cards and separate held-out/development/full-cohort
views. Four separate MAB–TBS score-plane plots per cohort trace A to C, D, E or F,
with group-mean and individual-actor views. Rank-frequency charts show first through
fifth for all five options, with exact tie handling, profile filters and actor-mean
or matched-repetition views; TBS score and primary target attainment remain separate.
See the [written results](socratic_prototype/data/full_cohort_report_20261119/summary.md),
[audit](socratic_prototype/data/full_cohort_report_20261119/report_audit.json) and
[report validation](socratic_prototype/data/full_cohort_report_20261119/report_validation.json).
For the held-out 46, personalisation yields small, mixed incremental MAB reward
effects with fewer prompts. Generic direct C has the largest mean TBS target gain;
E delivers fewer prompts but attains fewer targets than C. These are conditional
simulation findings at receptiveness 0.6, not prospective human validation.

### Needs-focused support and reconstruction checks (23 November 2026)

The new [design](docs/simulation/needs-cohort-design.md) and
[compute-01 runbook](deployment/needs-cohort/RUNBOOK.md) separate MAB baseline
fidelity, a latent-pair TBS reconstruction candidate, and a nine-arm profile-prior/
needs-focused support pilot. Original actors and completed pilots are preserved.
New features are opt-in session configurations: explicit, weak profile priors;
public-behaviour content focus; bounded delivery adjustment; and separately
labelled content-response/reference assumptions. The full-cohort scientific run
is prepared for the server, not executed locally. Historical evaluation actors
are now descriptive, not an untouched validation sample.

The [common-60 revision](docs/simulation/needs-cohort-60-design.md) supersedes the
62-person needs-cohort launch for new work: E002/E003 are excluded from both
tasks, and same-state content probes hold opportunities, delivery and rho fixed.
Use the [revised runbook](deployment/needs-cohort-60/RUNBOOK.md) and new bundle in
a fresh server directory; earlier measured packages remain a separate version.

### Dynamic MAB reconstruction (27 November 2026)

The new [model design](deployment/mab-dynamic/DESIGN.md) implements three optional
mechanisms: feedback-derived adaptive learning, persistent response states with
joint choice/omission/recorded-RT likelihood, and separate repetition/reward-history/
exploration terms. Eight candidates compare each mechanism separately and together.
Training-prefix prediction, full reconstruction, fresh behavior and conditional
recovery remain distinct. Profile labels and desired score rankings are excluded
from fitting. The original reconstructed actors and frozen studies are preserved.

The [server runbook](deployment/mab-dynamic/RUNBOOK.md) provides a separate common-60
snapshot, partial pooling, analytic gradients, preflight gates, checkpointed fitting,
64-worker stages, numerical replay and portable exports. These research actors use
a joint sampler and are intentionally not installed into the legacy assistance
interface. The full-cohort comparison must establish predictive fidelity and
mechanism recoverability before interpreting the new models or rerunning support.

### Switching-focused content pilot (27 November 2026)

The [new pilot design](deployment/switching-content/DESIGN.md) tests whether a cue
addressing observed MAB switching adds value at common prompt opportunities.
Frozen H actors are primary, OH supplies a sensitivity analysis, and the original
TBS actors remain separate. Each branch receives one cue and then completes the
task unaided; this isolates content and its downstream consequences without
changing later prompt delivery. It is not a repeated-assistance policy experiment.

Generic, individual-targeted and untargeted review cues share evidence, accepted
graph reasons, exposure, receptiveness and total review budget. Targeted focus
requires both an attributed historical prefix and current public observations;
the assistant never receives fitted actor coefficients. Response strengths
include a focus-ignored control and can yield benefit or interference. Direct
content contrasts and TBS targeted-versus-generic contrasts are structural zeros,
while assistance-versus-A outcomes are evaluated in both tasks. The
[compute-01 runbook](deployment/switching-content/RUNBOOK.md) describes a new
360-package frozen run, development preflight, measured start, 64-worker launch,
replay verification and export. Previous experiments and actors are preserved.

### TBS feature ablation diagnostics (30 November 2026)

The separate [diagnostic runner](scripts/tbs_feature_ablation.py) uses the received,
verified fidelity-v2 TBS export and its archived runtime. Nine candidates isolate
previous-risky-choice × gain, lag-two risky choice and session progress; a fixed
tenfold progress penalty is a sensitivity check. Prefixes end at trials 64, 96 and
128, and each forecasts the next 64 trials. Feature scaling uses training data
only; profile labels are reporting metadata. The overlapping forecast windows
are exploratory checks on the previously examined cohort, not independent
replications or untouched validation.

With `profile-fidelity-v2-received/fidelity-v2-tbs-results` available, run:

```bash
.venv/bin/python -B scripts/tbs_feature_ablation.py --workers 4
.venv/bin/python -B scripts/tbs_feature_ablation_report.py
```

The environment must match the source manifest's NumPy/SciPy versions. The runner
resumes sealed participant checkpoints only when code, inputs and configuration
match. It checks the original four candidates against the saved v2 forecasts at
cutoff 128. Results, paired participant bootstrap intervals, per-trial forecasts,
`REPORT.txt` and `PARTICIPANTS.txt` are written under
`reports/profile-fidelity-v2/tbs-ablation/`. This diagnostic does not change the
v2 exports, install actors, run score simulations or launch assistance studies.

The follow-up [fresh-task runner](scripts/tbs_fresh_fidelity.py) compares the
shortlisted `goal_previous_gain` candidate with legacy, `latent_pair` and
`goal_pair`. After the full ablation completes, run:

```bash
.venv/bin/python -B scripts/tbs_fresh_fidelity.py --workers 4
```

It fits the new candidate on full histories for reconstruction and generates
256 fresh sessions per person using the same v2 task/choice/outcome streams.
Verified baseline draws are reused with deterministic spot replays. The sampler
embeds the selected feature set with zero coefficients for omitted features;
the candidate objective and prospective probabilities are checked. Reports under
`reports/profile-fidelity-v2/tbs-fresh/` include score, attainment and behavioural
errors, paired participant bootstrap intervals, profile comparisons and interval
coverage. Held-out choice losses remain from the separate prefix fits. Simulation
intervals condition on point estimates; this follow-up does not establish
mechanistic recovery, independent validation or an actor replacement.

The [estimation and drift comparison](scripts/tbs_estimation_drift.py) holds
`goal_pair` and `goal_previous_gain` features fixed while comparing joint
choice/gain likelihood with marginal choice-only likelihood. After those earlier
comparisons complete, run:

```bash
.venv/bin/python -B scripts/tbs_estimation_drift.py --workers 4
```

Both objectives retain uniform marginalization over missing offers, identical
ridge penalties and training-only scaling. Prefixes end at trials 64/96/128.
Conditional continuations start at positions 1 and 5 of held-out blocks, retain
the observed target, and generate future offers, actions and feedback. Horizons
are 1/2/4/8 trials at position 1 and 1/2/4 at position 5, with 128 replicas per
anchor. The conditioned comparator sees intermediate human feedback; a synthetic
leave-one-out calibration estimates the information advantage expected under the
fitted model. An observed free/conditioned gap alone is not evidence of drift.

Separate full-history fits generate 256 fresh sessions per participant and model;
joint-objective draws are reused and spot-replayed. Sealed checkpoints, reports,
all profile/cutoff comparisons and per-participant diagnostics are saved under
`reports/profile-fidelity-v2/tbs-estimation-drift/`. The analysis remains
exploratory, omits fitting uncertainty, and does not install new actors.

To place score errors beside the variability generated by those fitted models:

```bash
.venv/bin/python -B scripts/tbs_fidelity_noise_reference.py
```

`NOISE_REFERENCE.txt` and its sealed JSON compare empirical errors with
leave-one-out replica errors. This conditional reference is not an empirical
repeat-session estimate, a refit bootstrap, or proof of adequate fidelity.

The [final-state refinement](scripts/tbs_final_state_refinement.py) compares three
fixed changes in both goal-model families under joint choice/gain fitting:
remove `final_required_gain`, apply a tenfold ridge penalty to it, or apply that
penalty to pressure, final required gain and the horizon-aware goal contrast.
The reference models are reproduced before reusing their simulation results.

```bash
.venv/bin/python -B scripts/tbs_final_state_refinement.py --workers 4
```

Results under `reports/profile-fidelity-v2/tbs-final-state/` distinguish final and
nonfinal prefix prediction, Brier scores and fixed probability-bin calibration.
Matched fresh simulations and recorded-state continuation checks accompany the
paired participant comparisons. The wider state penalty affects earlier trials
as well as final trials. A smaller free/conditioned gap alone is not a success
criterion: absolute prediction and behavioural errors must improve coherently.
The ridge value is a fixed sensitivity, not a tuned or independently validated
hyperparameter; no actor is installed automatically.

The [candidate validation runner](scripts/tbs_candidate_validation.py) freezes
`goal_previous_gain/state_ridge10`, its parameters and source-code snapshots:

```bash
.venv/bin/python -B scripts/tbs_candidate_validation.py --workers 4
```

It fully replays the selected candidate's saved fits, predictions, fresh draws
and conditional continuations. Fixed two-block forecasts after cutoffs
48,64,...,176 assess time sensitivity; person/profile influence checks retain
everyone in the primary analysis. Five fixed fitting procedures receive 256
new-seed fresh runs per person and four synthetic recovery datasets per generating
procedure/person. Recovery refits each procedure on the first 128 trials and
evaluates the last 64. Coefficients are aligned to the generating standardization
before comparison, and policy recovery is reported separately from coefficient
recovery. Different ridge penalties do not define different psychological
mechanisms, so synthetic predictive selection counts must not be interpreted
as mechanism identification.

`reports/profile-fidelity-v2/tbs-candidate-validation/` contains `CANDIDATE.json`,
the fixed protocol, reports, checkpoints and code provenance. This is internal
validation on previously examined people; new seeds and forecast windows do not
supply independent human data. Numerical replay completion does not promote an
actor or launch assistance experiments.

### Direct/Socratic support with anticipation (29 November 2026)

This support experiment is deferred while the unassisted reconstruction is
refined. Start with [profile fidelity v2](deployment/profile-fidelity-v2/DESIGN.md)
and its [server runbook](deployment/profile-fidelity-v2/RUNBOOK.md). No replacement
actor is promoted or assistance study launched automatically.

The [anticipation pilot](deployment/anticipation/DESIGN.md) compares direct
advice with generic, individual-targeted and untargeted Socratic review, retaining
ignored-focus and ignored/misdirected-processing controls. An independent public
observer combines historical human-prefix evidence with a recent observation
window. Its typed reasoning trace records forecast uncertainty, task criteria,
provisional issues and native argument links. It never receives the generative
actor's coefficients, learned values, latent states or future outcomes.

Common opportunities isolate style/content; an additional anticipation gate and
an offline count-matched control test selection separately from exposure. The
study retains 60 people, six repetitions, H/OH sensitivity and one TBS evaluation,
with single-cue continuations and separate immediate/final outcomes. Chronological
human prediction assesses the observer rather than assuming calibration. The
[compute-01 runbook](deployment/anticipation/RUNBOOK.md) supplies a measured start,
64-worker launch, checkpointing, full replay and export. Engineering validation
and the portable bundle do not launch or establish scientific benefits.

### Repeated Socratic support over full tasks (30 November 2026)

The [repeated-support protocol](deployment/repeated-socratic/DESIGN.txt) is a
separate conditional simulation for the common 60 people, with six paired
repetitions of the complete 200-trial MAB and 192-trial TBS tasks. Generic and
individually targeted review receive the same ten fixed delivery slots. Each
arm continues on its own choices and feedback; later targeting uses that arm's
evolving public history. Unassisted, untargeted-focus, shuffled-history,
focus-ignored and ignored/misdirected-response controls qualify the comparison.

Primary actors are frozen MAB H and the internally validated shrunk TBS candidate;
OH and legacy TBS are separate sensitivity analyses. A common authored response
mechanism makes this a test of the declared simulation assumptions, not an
estimate of human support efficacy. Source actors and earlier studies are retained.

Run `bash deployment/repeated-socratic/run_study.sh`. The default output is
`reports/repeated-socratic/run-20261130/`, with frozen inputs, executable source,
per-cue public reasoning dossiers, complete trajectories, participant-level
contrasts, and `REPORT.txt`. Completion requires exact replay of every job and
the summary, recorded in `VERIFICATION.json`; rerunning reuses matching verified
results. The default launcher uses the repository `.venv` and four workers.

### MAB discrepancy and drift diagnostic (30 November 2026)

The [fixed-actor diagnostic protocol](deployment/mab-discrepancy-drift/DESIGN.txt)
tests score discrepancies against generated task variation, examines eight
25-trial windows, and compares held-out continuations of 1–50 trials with
forecasts conditioned on actual intermediate feedback. An exact four-state
environment filter uses only earlier chosen-arm outcomes and the audited swap
law; it does not reconstruct historical seeds or actual reversal sequences.
H and OH remain frozen, profile labels enter reporting only, and full-history
reconstruction is kept separate from train-through-150 prediction.

Run `bash deployment/mab-discrepancy-drift/run_study.sh`. Outputs under
`reports/profile-fidelity-v2/mab-discrepancy-drift/` retain the frozen protocol,
runtime, source draws, environment evidence, local reward decomposition,
continuation endpoint replicas and trajectory hashes. The runner uses `.venv`,
four workers, 64 fresh trajectory replays and 128 branches per anchor/model.
`VERIFICATION.json` requires exact replay of every participant and the summary.
The diagnostic does not fit new actors or launch assistance experiments.
After verification, `python scripts/mab_discrepancy_figures.py` renders standalone
Plotly figures from the sealed summary; that renderer requires Plotly and does
not import the numerical actor runtime. `FINDINGS.txt` records the interpretation.

### H choice-only versus joint fitting (30 November 2026)

The [controlled objective comparison](deployment/mab-objective-comparison/DESIGN.txt)
refits H's six policy parameters with and without the recorded-RT likelihood.
Both conditions use the same source prior and fixed omission/RT nuisance
parameters. The original joint fit is retained separately from the controlled
joint refit to expose optimizer changes. This is a conditional objective test,
not a separately repooled choice-only pipeline or an automatic actor replacement.

Run `bash deployment/mab-objective-comparison/run_study.sh`. The default output
is `reports/profile-fidelity-v2/mab-objective-comparison/`. It includes held-out
choice/Brier/RT losses, signed and absolute late-session value calibration,
256 matched fresh runs per person/condition, temporal windows, and calibrated
continuation checks. Fits, priors, runtime and source baselines are frozen;
verified completion requires replay of all new fits, simulations and summaries.
After verification, `python scripts/mab_objective_figures.py` creates standalone
Plotly figures. `.venv/bin/python scripts/mab_objective_audit.py` independently
checks aggregation and omission controls; the optimizer-probe script records
local checks for H's near-zero prediction-error boundaries. `FINDINGS.txt`
summarizes the comparison and its limitations.

### Whole-cohort H refit calibration (30 November 2026)

The [parametric refit protocol](deployment/mab-refit-calibration/DESIGN.txt)
generates 64 complete cohorts from the 60 fixed full-history H actors, with the
original volatile task and ordinary learning. Each cohort and the actual data
are refitted through trial 150, including all ten individual parameters and two
shared-prior updates. A fixed-base-prior sensitivity keeps regularization but
skips those iterative updates. Synthetic known-parameter forecasts distinguish
action-sampling variation from estimation effects; no oracle is assumed for
the observed human data.

Run `bash deployment/mab-refit-calibration/run_study.sh`. Results under
`reports/profile-fidelity-v2/mab-refit-calibration/` include whole-cohort null
references for late-session value bias, Monte Carlo uncertainty, original-solver
checks, complete fitting traces and generated histories. The observed and all
64 synthetic cohort jobs and the aggregation must replay before verified
completion. The calibration is conditional on the generating point estimates
and task/RT assumptions; it does not promote an actor or establish stationarity.
After verification, `python scripts/mab_refit_figures.py` renders standalone
Plotly figures. `.venv/bin/python scripts/mab_refit_audit.py` independently checks
prefix-only priors, shared-location updates, ten-parameter fits and value
statistics; the secondary-check script retains the separate raw-score-gap
description. `FINDINGS.txt` records the interpretation and limitations.

### Five-model MAB progress comparison (1 December 2026)

The [frozen protocol](deployment/mab-progress-comparison/DESIGN.txt) compares H,
weaker policy pooling, one signed linear choice-sensitivity trend, one signed
linear recorded-RT trend, and both trends. Whole-cohort fits use prefixes only.
Four rolling next-25 forecasts and the original 150-to-200 comparison are
reported separately, along with full-task reconstruction and synthetic recovery
of choice versus RT trends. Weaker H is a fitting sensitivity, not a distinct
generating mechanism. This comparison does not promote a replacement actor.

Run `bash deployment/mab-progress-comparison/run_study.sh`. The output is
`reports/profile-fidelity-v2/mab-progress-comparison/`. All 81 checkpoints,
18,900 fits, 76,800 complete fresh trajectories and aggregate summaries must
replay before `VERIFICATION.json` and complete/verified status are issued.
The 16 recovery cohorts add 960 simulated sessions, rather than new human
participants. After verification, `.venv/bin/python -B scripts/mab_trend_audit.py`
independently checks priors, loss components, conditional values, saved arrays
and participant-level aggregation. `python scripts/mab_trend_figures.py`
renders standalone Plotly figures without importing the fitting runtime.
`mab_trend_descriptive.py`, `mab_trend_timing_audit.py` and
`mab_trend_value_components.py` retain separate post-hoc profile/boundary,
source-timing and choice-versus-timeout diagnostics. `FINDINGS.txt` distinguishes
those diagnostics from the frozen five-model comparison and proposes the next
omission-calibration test; it does not claim that repair has already succeeded.

### Shared MAB omission calibration (1 December 2026)

The [frozen protocol](deployment/mab-omission-calibration/DESIGN.txt) tests one
shared linear change in timeout log odds, keeping H's conditional choice/RT
parameters fixed at each training cutoff. Archived H and a dedicated constant
omission refit provide controls. Chronological forecasts, value-component
calibration, 256 participant bootstrap refits, sparse-event recovery under four
generators and full fresh tasks are reported separately. This does not identify
a causal attention mechanism or promote a replacement actor.

Run `bash deployment/mab-omission-calibration/run_study.sh`. Results under
`reports/profile-fidelity-v2/mab-omission-calibration/` require exact replay of
all 581 checkpoints and the summary before complete/verified status is issued.
After verification, `.venv/bin/python -B scripts/mab_omission_audit.py` checks
priors, convex-head optimality, independent task values, source policy/array
projections, recovery data and cluster refits. `python scripts/mab_omission_figures.py`
creates standalone Plotly figures; `FINDINGS.txt` interprets the partial repair.

### Demographic-conditioned profiles (2 December 2026)

The [frozen protocol](deployment/demographic-profiles/DESIGN.txt) compares age,
recorded Sex, both, and one jointly shuffled-demographics control against the
same pooled priors. Five participant folds exclude the whole target fold from
population fitting and demographic centering/regression. Each individual uses
only their own prefix for chronological forecasts. Full-history reconstruction
is reported separately, including the MAB Dual-minus-Low score gap.

Run `bash deployment/demographic-profiles/run_study.sh`. Results under
`reports/profile-fidelity-v2/demographic-profiles-20261202/` require exact replay
of all 230 checkpoints, 6,900 individual fits, 184,320 full-task trajectories
and aggregate summaries before complete/verified status is issued. These
trajectories are simulations of the same 60 people, not additional participants.
After verification, `.venv/bin/python -B scripts/demographic_profile_audit.py`
independently checks heldout-fold separation, priors, loss components and saved
trajectories. `python scripts/demographic_profile_figures.py` creates standalone
Plotly figures without importing the fitting runtime. The separate
`.venv/bin/python -B scripts/demographic_profile_reference_check.py` retains
post-hoc comparison with the previous pipeline; `FINDINGS.txt` interprets the
small MAB reconstruction gain and absent general repair. This is exploratory
internal validation, with fixed regularization and conditional bootstrap
intervals; it does not establish causal demographic effects or assisted gains.

### Learned task-structured MAB beliefs (2 December 2026)

The [frozen protocol](deployment/mab-belief-learning/DESIGN.txt) compares H with
option-specific and colour-shared parity beliefs. Belief learners estimate
payoff templates only from eligible chosen feedback in their first 50 trials,
then filter gain/zero swaps using the declared task phase and hazards. Those
transition assumptions do not establish participant knowledge of the protocol;
no realised hidden parity or initial payoff probabilities enter the actor.
One signed expected-reward coefficient extends H; the zero setting nests H.
All H parameters can refit under the same target-fold-excluding H-derived
priors, with the shared timeout head fixed across conditions.

Run `bash deployment/mab-belief-learning/run_study.sh`. Results under
`reports/profile-fidelity-v2/mab-belief-learning-20261202/` require exact replay
of 60 participant jobs, 900 individual fits and 46,080 complete fresh tasks
before complete/verified status. Learned payoff templates start afresh inside
every simulation, and primary/rolling prediction and full-task reconstruction
are separate. `.venv/bin/python -B scripts/mab_belief_audit.py` independently
checks source-bound priors, a log-odds belief implementation, fit objectives,
forecasts, omission controls and fresh arrays. `python scripts/mab_belief_figures.py`
creates standalone Plotly figures; `FINDINGS.txt` interprets the results.
`mab_belief_diagnostics.py` retains separate post-hoc profile shifts, learned
coefficient signs and stable-phase feedback coverage without additional fits.
This is internal exploratory validation of a restricted belief learner, with
conditional bootstrap intervals; no assistance pilot or actor promotion.

The full comparison is complete and verified, with an independent audit and
93 passing MAB tests. Colour beliefs move the generated Dual–Low gap from
440.5 to 756.1 points, versus 2,070 observed, but individual score MAE increases
from 1,709.8 to 1,753.7 points at the point estimate. Future-choice NLL changes
by +0.001655 nats/choice, with conditional 95% interval [-0.006705, +0.011691].
Option-specific beliefs produce nearly the same gap movement. The retained
decision is to keep the current actors and preserve these as research variants;
see the [findings](reports/profile-fidelity-v2/mab-belief-learning-20261202/FINDINGS.txt)
and [detailed design](docs/synthetic_profile_design.md#retained-task-structured-belief-experiment).

### MAB window observation and bounded correction

The [observer guide](docs/mab_window_observer.md) and
[frozen protocol](deployment/mab-window-observer/DESIGN.txt) implement observation
around trials 26–100 and 151–175. A 20-trial buffer compares observed choices
with H forecasts and records reward-prediction errors. Past-only mismatch flags
can activate bounded corrections learned from other participants. Baseline,
observation-only, window-limited and always-eligible conditions share H parameters,
omission heads and matched streams; labels and desired scores never trigger a
correction. This is reconstruction research, with no live assistant changes.

Run `bash deployment/mab-window-observer/run_study.sh`; results are under
`reports/profile-fidelity-v2/mab-window-observer-20261202/`. The scientific scope
contains 100 checkpoints and 61,440 condition trajectories, including exact
observation-only baseline duplicates. `.venv/bin/python -B scripts/mab_window_audit.py`
checks lagged arithmetic, training exclusion, objectives, future losses and exact
controls. `python scripts/mab_window_figures.py` creates aggregate figures and a
standalone participant-level `OBSERVER.html` viewer. The periods were selected
from this same cohort, so any improvement remains exploratory internal evidence.

The completed, replayed and independently audited study improves choice NLL in
151–175 from 1.425872 to 1.417083, paired change -0.008789 with conditional 95%
interval [-0.018908, -0.001650]. The early-period gain is uncertain, and the
always-eligible control also helps outside these windows. Full-task score MAE
and the Dual–Low gap are essentially unchanged, so this is a forecast-correction
result rather than a reversal repair. See the
[findings](reports/profile-fidelity-v2/mab-window-observer-20261202/FINDINGS.txt)
and [observer viewer](reports/profile-fidelity-v2/mab-window-observer-20261202/OBSERVER.html).

### Recent choice sets and outcome streaks

The [set persistence guide](docs/mab_set_persistence.md) and
[frozen protocol](deployment/mab-set-persistence/DESIGN.txt) compare H, recent
set membership, the latest success/failure, and runs of 1/2/3-or-more outcomes.
Sets of sizes 1–3 are defined before the next choice, with a 20-position history;
zero reward resets a run and timeouts clear episodes. Joint action probabilities
and fold-trained shrinkage keep nested sets coherent and sparse cells pooled.
H parameters and the shared-time timeout head remain fixed controls.

Run `bash deployment/mab-set-persistence/run_study.sh`. All 100 checkpoints and
61,440 full-task sessions replayed; the independent audit and 107 MAB tests
passed. Primary choice NLL improves from 1.431178 to 1.406103. Streak length
adds a conditional -0.007153 nats/choice beyond the latest outcome alone,
95% interval [-0.015722, -0.000168], with a consistent rolling gain. Fresh
conditional persistence after long success runs is closer to observed, but
full-score improvement is uncertain and the Dual–Low gap remains compressed.
This remains internal research evidence, with no live actor promotion.

The [18-cell tables](reports/profile-fidelity-v2/mab-set-persistence-20261202/STAY_CELLS.html)
report opportunities and uncertainty, including sparse three-failure cells;
[findings](reports/profile-fidelity-v2/mab-set-persistence-20261202/FINDINGS.txt)
separate prediction, behavioural reconstruction and the unresolved reversal.

### Set duration and member-specific reinforcement

The [duration guide](docs/mab_set_duration.md) and
[frozen protocol](deployment/mab-set-duration/DESIGN.txt) compare the archived
H/streak references with episode duration, duration plus set-wide streaks, and
duration plus each member's own outcome run. Ages count eligible choices while
exact set membership stays unchanged, including neutral and negative rewards.
The member variant changes both the memory unit and where credit is applied.

Run `bash deployment/mab-set-duration/run_study.sh`. All 100 checkpoints and
76,800 full-task condition trajectories replayed; the independent audit and
116 MAB tests passed. Duration alone improves primary choice NLL from 1.406103
under the previous streak model to 1.387154; adding set-wide streaks reaches
1.379641, and member-specific runs reach 1.372635. The member-versus-set NLL
interval narrowly includes zero in the primary window, while rolling NLL and
primary Brier improve. Score MAE falls from 1,679.4 under the archived streak
model to 1,641.4, paired conditional 95% change [-69.8, -7.6] points.

This is partial progress: switching-rate fidelity worsens versus H and the
Dual–Low gap is still only 631 versus 2,070 observed. No live actor is promoted.
The user confirmed retaining `duration` as the simpler research comparator and
`duration_member` as the leading prediction candidate on 2 December 2026.
[Findings](reports/profile-fidelity-v2/mab-set-duration-20261202/FINDINGS.txt),
[figures](reports/profile-fidelity-v2/mab-set-duration-20261202/FIGURES.html) and
[outcome/duration tables](reports/profile-fidelity-v2/mab-set-duration-20261202/STAY_CELLS.html)
separate future prediction, fitted reconstruction and the remaining mismatch.

### Combined MAB actors: demographics, belief and correction

The [combined-actor guide](docs/mab_combined_actor.md) and
[protocol](deployment/mab-combined/DESIGN.txt) test all eight combinations of
age/recorded-sex conditioned H priors, learned colour-belief value and window
correction on the retained member-specific actor. H, always-eligible correction
and demographic timeout moderation provide three further controls. Member and
belief terms are fitted together; correction observes the uncorrected composite
policy. No held-out fold enters its population calibration.

Run `bash deployment/mab-combined/run_study.sh`. All 85 checkpoints and 168,960
full-task condition trajectories replayed exactly; all 122 MAB tests passed.
The independent audit passed all 7,075 new fitting procedures, 4,620 forecast
records, 2,640 cell records and all trajectory hash/score checks.
Shared cutoffs start at 100, so rolling forecasts cover 101–200. Early-window
correction is evaluated in generated full tasks, not held-out early forecasts.

The gains are not additive. Always-eligible combined improves primary NLL from
1.372635 member to 1.367146, paired conditional 95% change
[-0.010908, -0.000424]. Its full-score MAE is 1,730.3 versus 1,641.4 member,
without a demonstrated score improvement. Demographics add very little beyond
persistence; belief-containing actors increase score error at the point estimate
while moving the profile gap. The full window combination's gap is still only
831 versus 2,070 observed. Keep the retained duration/member candidates; no
replacement actor or assistance study is promoted.

[Findings](reports/profile-fidelity-v2/mab-combined-20261202/FINDINGS.txt) and
[standalone figures](reports/profile-fidelity-v2/mab-combined-20261202/FIGURES.html)
separate future prediction, component contributions and full-task fidelity.

### Recoverable engagement: fatigue/distraction proxies

The [engagement guide](docs/mab_engagement.md) and
[protocol](deployment/mab-engagement/DESIGN.txt) test random versus habitual
lapse choices, each with constant or signed time-dependent entry, on the
retained member actor. A timing/status-only control and archived H/member
references separate choice gains from response-model gains. Current RT updates
only subsequent state inference. Rewards still update learning in both states;
latent regimes are not measured fatigue or distraction labels.

Run `bash deployment/mab-engagement/run_study.sh`. All 100 checkpoints and
107,520 condition trajectories replayed exactly. The independent audit passed
all 4,520 new fit objectives, 3,360 forecasts and all saved trajectory checks;
all 130 MAB tests passed. Native C analytic sensitivities are checked against
an independent Python filter, finite differences and complete scalar samplers;
the compiler/source/binary and numerical packages are frozen.

Habit-time rolling choice NLL improves from 1.472391 member to 1.468676,
conditional change interval [-0.006158, -0.001154]. Primary RT NLL improves
from 0.828724 to 0.680341. Full-score MAE is essentially unchanged (1,641.4 to
1,637.9), while generated mean-RT MAE worsens (73.1 to 231.5 ms). Most fitted
time slopes decrease lapse entry and hit their negative bound; they do not
establish steadily increasing fatigue. Keep the retained duration/member actors
unchanged. [Findings](reports/profile-fidelity-v2/mab-engagement-20261202/FINDINGS.txt)
and [figures](reports/profile-fidelity-v2/mab-engagement-20261202/FIGURES.html)
separate timing gains, modest choice gains and unresolved full-task mismatch.

### Score-prioritised MAB reconstruction

The [score-priority guide](docs/mab_score_priority.md) and
[protocol](deployment/mab-score-priority/DESIGN.txt) fit each known participant's
full score explicitly, accepting behavioural costs. A fixed preference mixes
the retained member policy with one option. Weight caps 0.25/0.50/0.99 provide
mean-score variants; a separate variant optimises per-run absolute score error.
Rewards, task dynamics and score arithmetic remain original. Calibration uses
256 streams; evaluation retains all 1,024 disjoint new streams per person.

Run `bash deployment/mab-score-priority/run_study.sh`. All 120 checkpoints,
1,398,272 calibration trajectories and 307,200 evaluation trajectories replayed
exactly. The independent audit passed and all 135 MAB tests passed.

The moderate variant reduces individual mean-score MAE from 1,643.1 to 200.8
points (87.8%) and per-run MAE from 2,509.2 to 1,782.3 (29.0%). Historical
choice NLL worsens from 1.3585 to 1.4558, switching-rate MAE from 0.0257 to
0.0695, and pooled score SD from 2,663 to 3,339 versus 2,609 observed. Stronger
mean fitting reaches 140.2 points with much greater behavioural distortion.

These are known-score conditional emulators, not prospective human forecasts.
Closer group gaps after fitting individual totals do not independently repair
the reversal mechanism. Keep the behaviour-oriented actor as a separate
reference; application and assistance-pilot actors are unchanged.
[Findings](reports/profile-fidelity-v2/mab-score-priority-20261203/FINDINGS.txt)
and [figures](reports/profile-fidelity-v2/mab-score-priority-20261203/FIGURES.html)
report all score, behavioural, population-distribution and temporal tradeoffs.

## Dual participant support experiment for compute-01

Both MAB participant variants are retained: **member** for behavioural
reconstruction and **score_moderate** for the selected compromise in full-score
fidelity. The latter uses the frozen cap-0.50 score calibration, as selected for
this experiment; the stronger score-only alternatives remain in their original
study. These are separate research profiles, not replacements of the interactive
application actor.

The new [server experiment](deployment/dual-participant-support/DESIGN.md)
crosses both participants with two independent, prefix-150-fitted observers:
**combined_always** (best primary held-out choice NLL in the combined comparison)
and **member** as the simpler control. The assistant sees public history and its
own fitted estimates, never the participant's private full-fit parameters,
anchor, target total or future rewards. TBS retains one common state_ridge10
participant and its public contextual observer.

The full design has 60 people, six paired repetitions, 360 resumable jobs and
28,800 complete task sessions. Ten common review points compare generic,
targeted, untargeted, focus-ignored and shuffled-history support, with ignored
and misdirected response controls. A forecast-based intervention gate is logged
in shadow mode; it does not change delivery. Simulated response to support
remains an authored assumption, not measured human efficacy.

Use the [compute-01 runbook](deployment/dual-participant-support/RUNBOOK.md) and
the new bundle in `deployment/dual-participant-support/`. Transfer into a fresh
Linux guest directory, verify checksums, run preflight and a two-job measured
batch, then resume inside tmux. The bundle contains the selected verified inputs
and portable Python execution; no refitting chain, native compiler or external
model service is required. Completion requires full replay and `verified=true`.


## Participant-driven reconsideration experiment

The new [recipient response study](deployment/participant-reconsideration/DESIGN.md)
keeps **score_moderate** as the MAB participant and **combined_always** as the
prefix-fitted assistant observer. It compares the previous response mechanism
with reconsideration based on the recipient's own learned reward estimates,
repetition evidence and sampling uncertainty. Review is immediate or decays with
a half-life of 5 or 20 trial positions, while new feedback updates the evidence.
TBS keeps its retained actor and uses displayed-offer/target arithmetic for its
own review. Uptake 0.6, initial strength 0.5, review timing and generic/targeted
processing budgets remain common. All unassisted and legacy paths must exactly
reproduce the completed dual-participant study; assisted scores are not forced
back toward the known unassisted totals.

The full study has 60 people, six paired repetitions and 360 jobs (43,920 full
task sessions). Its [local runbook](deployment/participant-reconsideration/RUNBOOK.md)
provides a separate run pointer and an archived-code resume command. The new
research code sits outside the previous studies' frozen script set. Response
and persistence remain authored assumptions; carryover also increases cumulative
processing exposure, which is reported alongside outcomes. This exposure is a
unitless diagnostic; no additional reading-time or physical deadline cost is
estimated.

## Proactive A/C/D/E/F direct and Socratic pilot

The [new full-task pilot](deployment/proactive-style-pilot/DESIGN.md) compares
A unassisted, C generic direct, D generic Socratic, E personal direct and F
personal Socratic. It retains the moderate score-calibrated MAB participant,
prefix-fitted combined observer and own-evidence review with half-life 20.
MAB E/F predict the next response if no new advice arrives, including earlier
advice carryover, and intervene only when a public, recent-reward risk screen
passes evidence, cooldown and ten-prompt limits. Generic C/D and all TBS support
retain ten scheduled opportunities. Winning/losing means relative expected
points, not foreknowledge of the next random payoff.

The direct response combines instruction and own review within the same bounded
budget, with instruction-share sensitivities 0 and 1. Literal TBS advice applies
to its current offer only; the review focus persists into later offers. The
pilot includes exact-timing generic and style yokes, shuffled history, ignored
focus, ignored support and reversed-signal controls. It records evaluator-only
gate accuracy and grades forecasts against observed choices only on silent
trials. No hidden simulator values enter the intervention policy.

Use the [local/compute-01 runbook](deployment/proactive-style-pilot/RUNBOOK.md)
and `deployment/proactive-style-pilot/proactive-style-pilot-bundle.tar.gz`.
The scope is 60 people, six paired repeats, 360 resumable jobs, 3,600 primary
full-task sessions and 18,000 including controls. Preparation and engineering
validation do not launch the scientific pilot. Run from a normal terminal;
the saved running flag alone is insufficient to establish activity. Direct
response and gate thresholds remain authored assumptions, not human efficacy.

The separate [TBS proactive extension](deployment/proactive-tbs-style/DESIGN.md)
also evaluates personalised E/F before every TBS choice. It activates the retained
target-attainment shadow screen: intervene when forecast-weighted benchmark loss
is at least 1.5 percentage points, after eight current trial positions and enough
history, subject to ten-trial spacing and a ten-prompt task cap. Generic C/D keep
their scheduled reviews. The recipient’s own-evidence half-life remains 20.
The benchmark integrates the public offer law with ideal later choices; it does
not reveal actual future offers or predict human treatment benefit.

This extension reuses the verified previous pilot’s seeds, checks unchanged
A/C/D and MAB trajectories, and retains scheduled TBS E/F as matched controls.
It prepares 360 jobs / 18,720 sessions including controls, without replacing the
completed pilot. Use its [local/server runbook](deployment/proactive-tbs-style/RUNBOOK.md)
for the separate run and status pointer.

The completed [TBS assistant streak comparison](deployment/tbs-observer-streak/RESULTS.md)
tests predictors on empirical next choices while keeping synthetic participants
fixed. With 60 people and 3,815 choices in trials 129–192, duration plus latest
success/failure gives the best new mean log loss (0.549602 versus 0.553524 for the
retained contextual observer). The paired interval still includes zero; longer
outcome streaks add no clear gain and duration alone does not improve the retained
observer. Keep the contextual reference and retain `last_outcome` as a challenger
for a later assistant-only policy comparison. No frozen support bundle or actor
has been replaced. See the [design](deployment/tbs-observer-streak/DESIGN.md)
and [runbook](deployment/tbs-observer-streak/RUNBOOK.md) for all fits and safeguards.

The completed [paired TBS outcome test](deployment/tbs-observer-policy/RESULTS.md)
runs A/C/D/E/F with the current observer and the frozen duration-plus-latest-outcome
challenger: 60 people, six repeats, 360 verified jobs and 10,800 sessions including
controls, all replayed. A/C/D remain identical. Swapping observers yields six fewer
attained targets in E and one more in F across 8,640 blocks per condition; it does
not establish an assisted-outcome upgrade. Current-observer proactive E improves
over A by 0.532 percentage points, while F has no clear gain over A. Retain the
current observer for this policy; participant parameters, the moderate MAB
generator and prior frozen support bundles remain unchanged.

The [consolidated paired comparison](deployment/paired-support-report/RESULTS.md)
joins the verified retained MAB and proactive TBS results for the same 60 people
and six repetitions. No further simulation was required. It reports all ten
A/C/D/E/F paired contrasts overall and by the four original profiles, with
task-specific endpoints, paired intervals, individual help/harm, prompt exposure,
matched-clock controls and separately labelled TBS sensitivities. The local
[HTML report](reports/paired-support-comparison/20261204/report.html) adds profile
and comparison filters, individual effects and exploratory profile interactions.
MAB reward and TBS attainment are never combined into a pooled score. Source,
code and output hashes are recorded in the report's derivation receipt; the
[report runbook](deployment/paired-support-report/RUNBOOK.md) reproduces the tables.

The [offline visual report](reports/paired-support-comparison/20261204/visual_report.html)
adds recorded progress lines, profile/individual heatmaps, paired confidence
intervals, help/tie/loss bars, proactive timing maps, exposure and condition ranks.
It has profile and participant controls and exports figures as SVG. Plotly and
the data are embedded; no server or connection is needed. Numerical preparation
matches all 150 curve endpoints/intervals to the consolidated report and preserves
separate MAB reward/TBS attainment scales. The
[visual build instructions](deployment/paired-support-visuals/RUNBOOK.md) describe
the source checks and separate research/rendering environments.
