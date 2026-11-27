# Common-60 revision and matched content comparison

23 November 2026. Supersedes the 62-person needs-cohort launch for new work.
The old deployment archive and results remain historical versions. Do not edit or
resume an old manifest with this source or silently pool its measured packages.

## Cohort and empirical interpretation

Exclude E002 and E003 at participant level from BOTH tasks. Independent checks
of canonical Step 03 observations confirm that all 138 non-timeout unknown TBS
choices are E002 (67) and E003 (71). The remaining 60 participants have 11,520
TBS trials and zero unknown choices; actual missed responses remain separately
recorded. Missing option-pair identity remains a latent variable even after
these exclusions. This is a data-quality exclusion, not an exclusion for poor
performance or an attempt to obtain a favourable assistance effect.

Original supplied profiles and continuous core z-scores remain frozen:

| Profile | Retained participants |
| --- | ---: |
| MAB-specialised | 20 |
| TBS-specialised | 23 |
| Dual-regime | 10 |
| Low-expression | 7 |
| Total | 60 |

Development 16 remain; the previously examined evaluation complement is now 44.
Neither subset is an untouched external validation sample. The data owner's
additional checks report 30 SSF/30 AE and a stable refitted profile solution;
those checks have not been independently recomputed by this code. We retain the
original labels and scores rather than recomputing standardized scores on 60.

The Dual-regime and Low-expression memberships are unchanged. Exclusion therefore
does NOT explain or repair the MAB reversal/attenuated separation between those
groups. Dedicated unassisted MAB validation remains necessary. Fresh actor-level
random streams do not depend on cohort size; original unassisted actors are not
refitted or rank-matched to the empirical group means.

## Three stages

1. MAB fidelity: `mab_fidelity_pilot.py --cohort common60`, full protocols, normally
   1,536 repetitions per actor and six diagnostic variants. The frozen original
   data are checked before selecting the analysis cohort. Pooled-parameter
   sensitivities use the median of the retained 60 and are not actor improvements.
2. TBS candidate reconstruction: `tbs_latent_fit.py --cohort common60`. All retained
   non-timeout choices are known. Pair identity is summed inside the joint
   choice/gain likelihood; positive gains constrain pairs and no-gain outcomes
   retain failure weights. Missing-action sensitivity is vacuous in the retained
   cohort; no guessed actions are inserted. Training and full-data fits remain
   separate; current gains are unavailable to pre-choice test prediction.
3. Assistance: original frozen actors, nine free-running arms A/C/D/E/F,
   E_prior/F_prior, E_needs/F_needs; six matched repetitions, rho=.6. There are
   360 actor/repetition packages, 6,480 comparison sessions, 720 calibrations and
   1,411,200 full-protocol trials including calibration. Candidate latent TBS
   actors remain separately exported rather than automatically promoted to the
   assistance baseline before their fidelity is reviewed.

The original needs-cohort design documents the public-information boundary,
weak attributed profile priors, evidence-driven focus, uptake and explicit
feedback, and bounded scheduling. Those free-running comparisons are retained
for longer-run task attainment, burden and interference. They do not isolate
content from scheduling.

## Added comparison: same state, same delivery, different content

At every fourth trial of each unassisted A comparison, construct direct and
Socratic research opportunities. This gives at most 70,560 style-specific paired
opportunities across the full study (360 x (50 MAB + 48 TBS) x 2 styles).

For each opportunity, calculate ONE common candidate and eligibility decision
using the same pre-choice public snapshot and generic task-level graph warrants.
The same graph/performance gate, threshold, interruption cost and four-trial
spacing govern all content variants. Personalized priority bonuses, relevance,
uptake, redundancy and cooldown adjustments cannot change delivery in this
comparison. If the common candidate is unavailable, ALL variants skip. If it is
available, ALL receive the same opportunity and delivered count, recommendation
or comparison set, and proof references. There are three content selections:

- Task-aware: fixed task/state focus (return evidence in MAB; displayed EV before
  the final TBS trial and conditional attainment on the final trial).
- Needs-focused: focus selected from individual observed behaviour and public task evidence
  in the refined assistant, without changing delivery. Profile scores are
  retained as baseline/context information, but do not diagnose a content need
  or choose a focus by themselves.
- Untargeted focus: choose from the same content library with a keyed random
  focus assignment independent of the profile. This helps distinguish selecting
  an appropriate focus from merely providing richer content.

The actor starts each branch with the SAME learned history, baseline choice
probabilities, omission probability and task state. Choice and outcome draws
are matched across content variants. The branches are evaluated for ONE choice
and never fed back into the unassisted actor, observer, graph or future states.
No extra prompt records are falsely presented as delivered to the A actor.
The original A trajectory must still match an independent unassisted replay.
This is a controlled local content comparison, not three new complete task runs.

This state matching is stronger than just offering prompts at the same trial
numbers in diverging full sessions: later eligibility and opportunities cannot
drift apart because an earlier hypothetical prompt changed a trajectory.

## How simulated participants respond

Every content label uses the SAME response function and rho=.6. The personalized
label does not increase receptiveness, comprehension or decision ability.
The function maps the communicated focus to an explicitly assumed processing
target, then mixes that target with the same baseline preferences.

For Socratic MAB probes, warranted public return estimates within the same ranked
pair are converted to a softmax. Fixed attention temperatures are 100 points for
ordinary evidence comparison, 50 for concentrating on accumulated evidence during
sampling-balance review, and 200 for broadening review in a change-focused cue.
These are authored hypotheses about attention, NOT empirically fitted human
responses. The identical focus produces the identical target whether it was
selected generically, personally or at random. A sharper focus can help or hurt
when public estimates are noisy; true probabilities never select the focus.

For Socratic TBS probes, expected-gain focus uses displayed probability x amount;
target-gap focus uses the existing gain/remaining-gap heuristic; final focus uses
both final branches and the win-conditional multiplier. All use the same map
regardless of content label. Direct advice continues to target its one common
recommended option, so extra direct wording alone has ZERO effect under this
actor model. Claiming direct wording benefit requires a different, justified
response model or human evidence.

A reference-processing sensitivity ignores the new focus distinction and uses
the original shared response rule. Content-only effects must be zero there;
this is a negative control and a reminder that apparent gains depend on response
assumptions. No simulated effect establishes human understanding or benefit.

## Outcomes, denominators and preservation

Report full-session MAB reward and TBS target-attainment percentage points
separately, retaining all four profiles and every individual's positive, zero
or negative paired effects. Repetitions are averaged within actor.

Report matched probes separately: expected/realized immediate gain, and final
TBS target-attainment probability on final trials only. Immediate TBS gain is
NOT eventual target success. Average eligible states within actor before group
summaries. Show actual actor and matched-state denominators; participants without
eligible matched states cannot be treated as zero-effect observations. Probe
states and Monte Carlo repetitions are not extra participants. Focus-only probe
effects must not be added to full-session scores.

For preservation analyses, annotate the relatively weaker task using the smaller
of each participant's supplied MAB/TBS core z-scores, keeping those scores fixed.
This is a descriptive baseline tendency, not a measured intervention need.
For each full-session contrast, retain both task effects and flag cases where
the weaker task improves while the stronger task does not deteriorate. Also
show trade-offs and harms; do not create a mixed-unit aggregate score. Equal
core scores have no assigned weaker task.

## Version and restart

Use `deployment/needs-cohort-60/needs-cohort-60-bundle.tar.gz` in a NEW
`~/needs-cohort-60-pilot` directory and a fresh study path. The original 62-person
bundle, staged results and scientific point estimates are not overwritten.
Earlier packages do not contain the new matched-state probes and do not count
as completed packages of the revised design. Do not launch the old 64-worker
command. The revised runbook gives staged commands and verified export steps.
