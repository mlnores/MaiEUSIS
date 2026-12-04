# TBS A/C/D/E/F observer comparison — 4 December 2026

**Keep the current contextual observer for the tested proactive policy. The
duration-plus-latest-outcome challenger does not improve assisted outcomes.**
Its direct E condition attains six fewer targets; its Socratic F condition
attains one more, across 8,640 blocks per condition. Synthetic participants,
their fitted scores and response assumptions are unchanged.

## Completed experiment

All 60 people, six paired repeats, full 192-trial TBS sessions. There are 360
verified jobs, each executing 30 sessions including controls: 10,800 logical
sessions, all numerically replayed. A/C/D are duplicated across observers only
to verify identical behaviour; the independent participant sample remains 60.
MAB is unchanged and was not rerun.

The [fixed protocol](DESIGN.md) changes only the assistant raw observer, using
the previously exported prefix-128 `last_outcome` coefficients without refitting.
Both assistants use the same public TBS gate, ten-prompt cap, ten-trial spacing,
uptake 0.6, strength 0.5, own-evidence half-life 20 and direct share 0.5. The same
named random streams are paired within person/repeat. Actual future offers,
random draws and private actor state remain unavailable to the assistant.

## Primary outcomes

Percentages below are attained targets out of 24 blocks, averaged over the six
repetitions within each person and then across people. Higher is better.

| Condition | Current observer | Challenger |
| --- | ---: | ---: |
| A unassisted | 67.071759% | 67.071759% |
| C generic direct | 67.141204% | 67.141204% |
| D generic Socratic | 67.048611% | 67.048611% |
| E personalised direct, proactive | **67.604167%** | 67.534722% |
| F personalised Socratic, proactive | 67.152778% | **67.164352%** |

| Challenger minus current | Target effect, percentage points | Paired 95% interval | Net targets | People higher/lower/tied |
| --- | ---: | --- | ---: | --- |
| E direct | −0.069444 | [−0.150463, 0.000000] | −6 | 2 / 7 / 51 |
| F Socratic | +0.011574 | [−0.023148, +0.057870] | +1 | 2 / 1 / 57 |

A/C/D observer differences are exactly zero in choices, outcomes, RT, omissions
and scores; delivered generic wording also matches. There is no demonstrated
support upgrade from the challenger. E's interval touches zero and F's includes
both signs; these exploratory results are not equivalence/noninferiority tests.

Secondary mean raw score changes, challenger minus current:

- E: **−17.464 points**, interval [−45.439, +9.767].
- F: **+1.671 points**, interval [−8.571, +15.409].

## What improves relative to unassisted A

Current-observer proactive E gains **+0.532407 percentage points** over A
[+0.324074, +0.752315], or 46 extra attained targets across 8,640 blocks.
It improves target attainment for 30 people, worsens it for five, and ties for 25.
Its mean raw-score gain is +157.486 points [+45.228, +276.720]. Challenger E also
improves over A, by +0.462963 percentage points [+0.266204, +0.671296], or 40 targets.

Socratic F does not show a clear improvement over A under either observer:

- Current F−A: +0.081019 percentage points [−0.046296, +0.196759], seven extra targets.
- Challenger F−A: +0.092593 percentage points [−0.034722, +0.208333], eight extra targets.

Generic C−A is +0.069444 percentage points [−0.081019, +0.219907]; generic D−A is
−0.023148 [−0.150463, +0.092593]. Neither gives a clear improvement in this batch.

These are simulated outcomes under authored response assumptions. They do not
establish that direct assistance is more effective for humans or that proactive
timing alone explains the whole E−A effect.

## Timing, forecasts and matched-clock controls

The challenger changes E's schedule in 232/360 sessions and its full trajectory
in 47/360; for F the counts are 231/360 and 14/360. Most timing changes therefore
do not change the sampled behaviour. Both observers use almost the full budget:

| Mean prompts per session | Current | Challenger |
| --- | ---: | ---: |
| E | 9.991667 | 9.980556 |
| F | 9.991667 | 9.983333 |

On identical A trajectories, mean forecast NLL is 0.590435 for current and
0.586424 for challenger. The paired difference −0.004011
[−0.010174, +0.001238] remains uncertain. E/F prediction losses are conditional
on different adaptive histories and silent opportunities, so they are not the
same paired prediction estimand.

Mean delivered-need fraction rises descriptively from 79.94% to 81.53% in E and
79.89% to 81.53% in F. Nevertheless, outcome benefit does not increase. This
need criterion is forecast-versus-private-choice expected loss under a public
ideal-continuation benchmark, not an estimated effect of actually delivering a
prompt. Better average risk screening need not select more beneficial prompts.

Both cross-observer fixed-clock yokes exactly reproduce their source-clock
primary trajectories. Under this TBS protocol, the observer swap affects the
recipient through delivery timing; it does not confer different private processing
or a different recipient model. Native delivered E/F focus is always target-gap
review, and offline personal yokes retain that focus even at non-native times.

Personal focus adds a small conditional gain over generic content on the same
E clock: current E−C_on_E +0.127315 percentage points [+0.023148, +0.231481];
challenger +0.115741 [+0.011574, +0.219907]. The corresponding Socratic F−D_on_F
contrasts remain less clear. Common-clock style controls continue to favour
direct support under the authored instruction-following rule; do not interpret
this as independently measured human style efficacy.

## Adverse movements and scope of harm

An adverse prompt means a negative change in the **current choice-distribution's
public target-attainment benchmark value** compared with no new prompt at the
same state. This is not a realised failed gamble or full causal session harm.

No such adverse movements occur in E with either observer. Socratic F has mean
adverse-prompt fractions 3.64% for current and 3.70% for challenger; generic D is
33.50% under both. The challenger does not reduce this diagnostic. Individual
session/participant losses remain visible even when the immediate benchmark
movement is nonnegative, because later choices and stochastic outcomes differ.

The mean current-choice benchmark gain per delivered E prompt is about 1.0053
percentage points for current and 1.0039 for challenger. F's gains are much
smaller, about 0.0219 and 0.0236 percentage points. These reflect the authored
recipient processing and ideal-continuation benchmark, not an empirical estimate
of what a human learns from direct advice or a Socratic question.

## Verification, artifacts and decision

The four existing development/profile fixtures pass the engineering pipeline,
including retained-parent current A/C/D/E/F equivalence. Five integration tests
pass, covering public/future boundaries, frozen inputs, unchanged participants,
zero-instruction-share style identity and all matched-clock/ignored controls.
All 360 scientific jobs and the full participant-first summary are replayed.
The numerical verification receipt covers 670 file hashes.

Output is `reports/tbs-observer-policy/run-20261204/`. Preserve manifest.json,
inputs/, provenance/, jobs/, PREFLIGHT.json, summary.json, REPORT.txt and
VERIFICATION.json together. The separate read-only endpoint audit in
`deployment/tbs-observer-policy/validation/` reconstructs raw scores and attained
targets from the public final feedback of every block and checks integer target
effects/help-harm labels independently of the summary code.

Retain the current observer for this support policy. Keep the challenger as a
documented prediction alternative, without replacing the synthetic actors or
promoting it into an existing support bundle. No model or threshold was retuned
after inspecting these outcomes. Intervals use exploratory, unadjusted paired
person bootstraps after six-repeat means; they omit fitted/response uncertainty.
This remains internal simulation on an examined cohort and seed namespace.
