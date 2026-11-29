# Switching-focused content pilot

Prepared 27 November 2026. Research-only follow-up; previous studies and actors
remain unchanged. No scientific run is launched by building the bundle.

## Question and empirical illustration

Can support addressing a person's observed MAB switching tendency improve their
choices beyond task-aware guidance at the same opportunities? What interference
occurs, and how does task-aware assistance affect that person's TBS outcomes?

E005 is an illustration selected from already examined data, not a validation
participant selected for favourable treatment effects. Their recorded MAB switch
count is 181/193 eligible adjacent pairs (93.8%), with 4,600 reward points. They
reached 19/24 TBS targets. High switching alone is not a deficit: E011 switched
194/198 times and earned 14,000 points. No original profile ranking or score is
enforced by fitting or intervention. H reconstructs E005's switching closely but
still overestimates the recorded score; the compensation interpretation remains
conditional on imperfect reconstruction.

## Cohort, actors and assumptions

Use the same common 60, excluding E002/E003 from both tasks. Six repetitions give
360 independent actor/repetition work packages. Each package contains:

* Frozen full-data MAB H actor; frozen OH actor as a sensitivity analysis.
* The unchanged original TBS state/feedback actor, evaluated once rather than
  duplicated under the MAB variant label.

H/OH implement joint response-state, omission, choice and recorded-time sampling.
Their unaided trajectories must exactly reproduce the original dynamic sampler
on identical seeds and RT masks. After a guided choice, OH's forward state filter
uses the actual policy-conditioned emission, not the unaided emission. The
prompt changes no learning coefficient, reward, omission parameter or latent
state transition. Prompt reading time and physical deadline effects are not
simulated. TBS retains the earlier independent omission/placeholder-time model;
its generated time values are not timing-validation evidence.

Actor coefficients are private simulation inputs. The assistant receives only
public task events and an attributed summary of the first 150 historical MAB
trials. It does not receive reconstruction coefficients, later historical
trials, hidden probabilities or synthetic latent states. Full-data actors are
reconstruction models, not independent prospective validation participants.
Historical profile labels are analysis groups, not cue-selection rules.

## Common opportunities, not repeated prompting

MAB preparation points: 40, 80, 120 and 160. TBS points: 30, 63, 96, 126, 159
and 192, covering remaining-choice counts three, two and one in blocks 4/8/12/
16/20/24. The primary MAB comparison is H; OH does not change the TBS cohort.

Build a native ontology/argumentation snapshot from each unaided prefix. Both
styles must have a complete graph, accepted substantive reasons and eligible
common task-aware candidates. Use their intersection so style/content cannot
change exposure. Remove only the old periodic filter, because the experiment
supplies its own fixed preparation points. Performance, accepted comparison,
relevance and interruption requirements remain in force. If the common gate
fails, every style/content skips that opportunity.

Each delivered opportunity starts independent counterfactual branches: ONE
prompt, then unaided completion of the entire task. Branches share the exact
prefix, task state, opportunity, outcomes/random streams and response settings.
They never alter the A anchor or later anchor selection. Final scores are
single-cue continuation outcomes, not a repeated-assistance full-session policy.
There is no cross-task learning transfer. Skipped slots contribute zero to
scheduled-opportunity contrasts; conditional delivered-state results are labelled
separately. The count of slots does not increase the number of people.

## Content selector

Three content variants share the same accepted recommendation (direct), pair
(Socratic), criterion and graph proofs:

1. Task-aware: a balanced review of rewards and the three history influences.
2. Individual-targeted: review repetition/alternation only when BOTH the first
   150 historical trials and the last 24 current public trials show at least
   75% switching and 75% switching after gains, with at least 12 adjacent pairs
   and four positive-outcome pairs. Otherwise use the task-aware focus.
3. Untargeted: choose one of repetition, feedback history or sampling review
   independently of the person, using a frozen random key.

Do not bridge omissions when calculating these rates. Source observation IDs,
counts, thresholds and focus are retained. The cue is an authored attention
instruction attached to accepted task-level grounds; it does not assert a
cognitive deficit or change graph acceptance. Untargeted cues contain neutral
questions, never invented claims about the participant.

## Explicit content-response hypothesis

Receptiveness is fixed at 0.6 for all people, labels and styles. No extra
reactance, distraction or AI-induced omission is added. The MAB actor's baseline
logits contain learned value plus repetition, reward-modulated repetition and
sampling-count terms. A Socratic review allocates a fixed total attenuation
budget across these three terms:

* Task-aware: one third of the budget to each term.
* Focused: the entire same budget to its named term.
* Strengths 0, 0.5 and 1: focus-ignored control, partial and complete attenuation
  of the allocated term. In the generic condition, complete budget still means
  one-third attenuation per term.

Attenuate either coefficient sign. Reducing alternation may help OR harm; no
term is declared erroneous. The reviewed distribution is restricted to the
same two graph-supported alternatives, and mixed with the unaided distribution
at the same receptiveness. Population lapse mixing remains coherent in OH.
These are authored processing hypotheses, not responses estimated from human
AI use. The baseline H fit remains unchanged after the cue.
Equal attenuation budget is an implementation convention, not evidence of equal
human effort, comprehension or interruption burden.

Direct advice retains the same single-option processing target. Its content
contrasts MUST therefore be zero, though advice versus A may have effects.
This pilot does not claim to test extra direct wording benefit in humans.

TBS never inherits a MAB switching cue. Targeted and task-aware TBS content are
identical by design. Their incremental effect is a structural control, not
independent proof of preservation. Task-aware assistance versus A still tests
TBS improvement/interference. An untargeted expected-gain cue supplies a
task-level content sensitivity at nonfinal choices, without using the MAB
trait. At the final choice its response retains the task's attainment rule.

## Outcomes and analysis

Keep immediate expected/realized gain and immediate choice separate from final
MAB reward and TBS targets attained out of 24. Retain switching, feedback
contingencies, omissions and MAB recorded timing as diagnostics. Evaluator-only
true reward probabilities score expected immediate gain; they cannot select a
focus, recommendation or opportunity.

Contrasts: targeted minus task-aware; targeted minus untargeted; every content
variant minus A, separately by task, H/OH, style and strength. Average over the
scheduled opportunities within repetition, then over repetitions within person.
Report individual benefits and interference and historical profiles separately;
do not pool reward points with TBS attainment fractions. Repeated states,
continuations and Monte Carlo repetitions are not independent participants.
Report exposure, fallback and focus counts, including structural-zero cells.

## Preflight, freezing and replay

Preflight uses one development fixture per historical group. The fixtures are
selected from historical training prefixes to cover the tendency (TBS-specialised
and Low-expression fixtures where available) and fallback cases (first MAB and
Dual-regime fixtures); never from simulated assistance outcomes.
Preflight requires all four development fixtures, both selected and fallback
MAB focuses under H/OH, actual targeted-versus-generic response differences, and
delivered TBS states at all three horizons with active untargeted comparisons.
Structural controls and an independent A replay
must pass. Optimisation is not rerun. Input, runtime, dependency, manifest and
checkpoint hashes prevent silent code/configuration changes on resume.
Parallel verification rebuilds every graph, response and continuation before
export. Source datasets, reports and earlier frozen runs are never overwritten.
