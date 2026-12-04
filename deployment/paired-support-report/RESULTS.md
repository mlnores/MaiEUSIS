# Paired MAB reward and TBS attainment

4 December 2026. The same 60 reconstructed participants, six paired repetitions per condition.

**The required simulations are complete.** This report joins compatible verified results: the retained MAB pilot and the latest proactive TBS run using the current contextual observer. No new simulation or participant/assistant refit was performed. MAB reward and TBS attainment remain separate primary outcomes; there is no pooled performance score.

Direct C and E improve overall MAB reward over A in this simulation. Personalised proactive E also improves TBS attainment over A. Overall Socratic D/F gains over A remain uncertain. E versus C is inconclusive in MAB and positive in TBS. These are conditional synthetic effects, not measured human intervention efficacy.

## Conditions and retained configuration

| Condition | Support |
| --- | --- |
| A | Unassisted |
| C | Generic direct |
| D | Generic Socratic |
| E | Personalised direct proactive |
| F | Personalised Socratic proactive |

MAB uses the moderate known-score participant generator and the combined behavioural observer. TBS uses the retained state_ridge10 participant and the current contextual observer. C/D receive ten scheduled prompts. E/F evaluate risk proactively using task-specific criteria, with a common ten-prompt cap and ten-trial spacing. Uptake is 0.6, strength 0.5, own-evidence half-life 20, and direct instruction share 0.5. Actual prompt counts and probability movement differ across conditions; nominal strength is not an equal-dose guarantee.

Both sources use the same participant order, six repetitions, random-stream namespace, actor/task runtime and byte-identical actor, participant, historical-prefix and observer input files. MAB and TBS use task-specific streams within that common namespace. Each condition resets its session state; cross-condition or cross-task fatigue/carryover was not simulated.

The older MAB source also contains TBS sessions with scheduled E/F. Those are historical sensitivities only. The main TBS comparison uses the later verified proactive E/F sessions.

## Overall paired primary effects

Each effect is the six-repeat mean difference within a person, then the mean across people. Intervals are exploratory unadjusted 95% person-bootstrap intervals. Positive values favour the left condition. Improved/worsened/tied refers to people, not simulation trials.

### MAB total reward

reward points per 200-trial session.

| Contrast | Mean effect [95% interval] | Improved / worsened / tied |
| --- | --- | --- |
| C-A | +131.9 [+31.9, +235.0] | 38 / 21 / 1 |
| D-A | +21.1 [-40.0, +82.5] | 31 / 27 / 2 |
| E-A | +149.4 [+83.9, +217.8] | 46 / 12 / 2 |
| F-A | +25.8 [-25.0, +74.4] | 32 / 23 / 5 |
| E-C | +17.5 [-77.5, +113.1] | 28 / 32 / 0 |
| F-D | +4.7 [-67.5, +76.7] | 28 / 29 / 3 |
| C-D | +110.8 [+9.7, +215.0] | 35 / 23 / 2 |
| E-F | +123.6 [+54.7, +196.4] | 40 / 19 / 1 |
| E-D | +128.3 [+45.3, +212.2] | 37 / 22 / 1 |
| F-C | -106.1 [-213.1, -0.8] | 22 / 36 / 2 |

### TBS target attainment

percentage points across 24 blocks per 192-trial session.

| Contrast | Mean effect [95% interval] | Improved / worsened / tied |
| --- | --- | --- |
| C-A | +0.069 [-0.081, +0.220] | 15 / 10 / 35 |
| D-A | -0.023 [-0.150, +0.093] | 6 / 5 / 49 |
| E-A | +0.532 [+0.324, +0.752] | 30 / 5 / 25 |
| F-A | +0.081 [-0.046, +0.197] | 15 / 5 / 40 |
| E-C | +0.463 [+0.220, +0.718] | 32 / 11 / 17 |
| F-D | +0.104 [-0.012, +0.220] | 14 / 4 / 42 |
| C-D | +0.093 [-0.000, +0.197] | 12 / 5 / 43 |
| E-F | +0.451 [+0.266, +0.648] | 28 / 5 / 27 |
| E-D | +0.556 [+0.324, +0.799] | 31 / 7 / 22 |
| F-C | +0.012 [-0.127, +0.150] | 16 / 13 / 31 |

## Condition means overall and by profile

TBS entries are attained-target percentages, not relative percentage changes. MAB entries are final reward points.

### MAB reward points

| Profile | n | A | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| all | 60 | 8008.1 | 8140.0 | 8029.2 | 8157.5 | 8033.9 |
| MAB-specialised | 20 | 9315.0 | 9370.8 | 9365.8 | 9489.2 | 9372.5 |
| TBS-specialised | 23 | 7502.2 | 7671.7 | 7481.2 | 7581.9 | 7526.8 |
| Dual-regime | 10 | 7881.7 | 7971.7 | 7868.3 | 8131.7 | 7900.0 |
| Low-expression | 7 | 6116.7 | 6402.4 | 6240.5 | 6281.0 | 6066.7 |

### TBS attained targets percent

| Profile | n | A | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| all | 60 | 67.072 | 67.141 | 67.049 | 67.604 | 67.153 |
| MAB-specialised | 20 | 66.528 | 66.424 | 66.424 | 66.944 | 66.458 |
| TBS-specialised | 23 | 67.874 | 68.176 | 67.965 | 68.418 | 67.965 |
| Dual-regime | 10 | 70.139 | 70.000 | 70.069 | 70.764 | 70.278 |
| Low-expression | 7 | 61.607 | 61.706 | 61.508 | 62.302 | 62.004 |

## Paired effects versus A by profile

These are the original empirical reporting labels. They never enter a delivery gate. The groups contain 20 MAB-specialised, 23 TBS-specialised, 10 Dual-regime and seven Low-expression people. A significant-looking interval in one group and a wide interval in another does not itself establish that the groups respond differently.

### MAB reward points

| Profile | Condition minus A | Effect [95% interval] | Improved / worsened / tied |
| --- | --- | --- | --- |
| MAB-specialised | C-A | +55.8 [-149.2, +245.8] | 10 / 9 / 1 |
| MAB-specialised | D-A | +50.8 [-49.2, +150.9] | 11 / 8 / 1 |
| MAB-specialised | E-A | +174.2 [+60.8, +296.7] | 16 / 4 / 0 |
| MAB-specialised | F-A | +57.5 [-53.3, +149.2] | 13 / 7 / 0 |
| TBS-specialised | C-A | +169.6 [+47.1, +290.6] | 18 / 5 / 0 |
| TBS-specialised | D-A | -21.0 [-96.4, +54.3] | 11 / 11 / 1 |
| TBS-specialised | E-A | +79.7 [-8.0, +171.7] | 16 / 6 / 1 |
| TBS-specialised | F-A | +24.6 [-47.1, +93.5] | 12 / 9 / 2 |
| Dual-regime | C-A | +90.0 [-95.0, +260.0] | 6 / 4 / 0 |
| Dual-regime | D-A | -13.3 [-243.4, +230.0] | 3 / 7 / 0 |
| Dual-regime | E-A | +250.0 [+66.7, +446.7] | 9 / 1 / 0 |
| Dual-regime | F-A | +18.3 [-80.0, +116.7] | 5 / 4 / 1 |
| Low-expression | C-A | +285.7 [-85.7, +754.8] | 4 / 3 / 0 |
| Low-expression | D-A | +123.8 [+40.5, +221.4] | 6 / 1 / 0 |
| Low-expression | E-A | +164.3 [-21.4, +369.0] | 5 / 1 / 1 |
| Low-expression | F-A | -50.0 [-183.3, +64.3] | 2 / 3 / 2 |

### TBS attainment percentage points

| Profile | Condition minus A | Effect [95% interval] | Improved / worsened / tied |
| --- | --- | --- | --- |
| MAB-specialised | C-A | -0.104 [-0.382, +0.139] | 4 / 5 / 11 |
| MAB-specialised | D-A | -0.104 [-0.382, +0.139] | 2 / 2 / 16 |
| MAB-specialised | E-A | +0.417 [+0.069, +0.799] | 9 / 3 / 8 |
| MAB-specialised | F-A | -0.069 [-0.347, +0.139] | 3 / 3 / 14 |
| TBS-specialised | C-A | +0.302 [+0.060, +0.543] | 9 / 2 / 12 |
| TBS-specialised | D-A | +0.091 [-0.060, +0.242] | 3 / 1 / 19 |
| TBS-specialised | E-A | +0.543 [+0.151, +0.966] | 11 / 2 / 10 |
| TBS-specialised | F-A | +0.091 [-0.121, +0.272] | 6 / 2 / 15 |
| Dual-regime | C-A | -0.139 [-0.347, +0.000] | 0 / 2 / 8 |
| Dual-regime | D-A | -0.069 [-0.208, +0.000] | 0 / 1 / 9 |
| Dual-regime | E-A | +0.625 [+0.278, +1.042] | 6 / 0 / 4 |
| Dual-regime | F-A | +0.139 [+0.000, +0.347] | 2 / 0 / 8 |
| Low-expression | C-A | +0.099 [-0.496, +0.694] | 2 / 1 / 4 |
| Low-expression | D-A | -0.099 [-0.595, +0.298] | 1 / 1 / 5 |
| Low-expression | E-A | +0.694 [+0.198, +1.290] | 4 / 0 / 3 |
| Low-expression | F-A | +0.397 [+0.099, +0.595] | 4 / 0 / 3 |

## Reading the profile results

MAB personalised direct E has positive unadjusted intervals versus A for the MAB-specialised and Dual-regime groups. Generic direct C has a positive interval in the TBS-specialised group. This does not establish a between-profile difference: the direct interaction comparisons are a separate exploratory analysis.

TBS proactive E has positive unadjusted intervals versus A in all four profiles, with point gains from about 0.417 to 0.694 percentage points. E beyond generic C is clearest for the MAB-specialised and Dual-regime groups.

The seven-person Low-expression group illustrates why the endpoints and profiles must stay visible. In MAB, generic Socratic D gains about 123.8 reward points over A, while personal Socratic F is about 173.8 points below D. In TBS, personal Socratic F gains about 0.397 attainment percentage points over A and 0.496 over D. These are exploratory subgroup signals with small samples and multiple comparisons; they do not justify choosing a policy for a person from their profile label alone.

## Personalisation and style by profile

E-C and F-D compare the full personalised policy with generic support of the same style, including changed timing/dose. C-D and E-F compare direct with Socratic support. Offline matched-clock controls below address a different, narrower question.

### MAB reward points

| Profile | Contrast | Effect [95% interval] | Improved / worsened / tied |
| --- | --- | --- | --- |
| MAB-specialised | E-C | +118.3 [-63.3, +312.5] | 11 / 9 / 0 |
| MAB-specialised | F-D | +6.7 [-136.7, +145.8] | 10 / 9 / 1 |
| MAB-specialised | C-D | +5.0 [-196.7, +197.5] | 10 / 10 / 0 |
| MAB-specialised | E-F | +116.7 [-30.9, +281.7] | 13 / 7 / 0 |
| TBS-specialised | E-C | -89.9 [-195.7, +15.2] | 9 / 14 / 0 |
| TBS-specialised | F-D | +45.7 [-27.5, +121.0] | 11 / 11 / 1 |
| TBS-specialised | C-D | +190.6 [+62.3, +333.3] | 17 / 4 / 2 |
| TBS-specialised | E-F | +55.1 [-18.1, +133.3] | 14 / 9 / 0 |
| Dual-regime | E-C | +160.0 [-48.3, +381.7] | 5 / 5 / 0 |
| Dual-regime | F-D | +31.7 [-216.7, +268.3] | 6 / 4 / 0 |
| Dual-regime | C-D | +103.3 [-68.3, +273.3] | 6 / 4 / 0 |
| Dual-regime | E-F | +231.7 [+80.0, +403.3] | 8 / 2 / 0 |
| Low-expression | E-C | -121.4 [-473.8, +121.4] | 3 / 4 / 0 |
| Low-expression | F-D | -173.8 [-290.5, -66.7] | 1 / 5 / 1 |
| Low-expression | C-D | +161.9 [-185.7, +611.9] | 2 / 5 / 0 |
| Low-expression | E-F | +214.3 [+47.6, +400.0] | 5 / 1 / 1 |

### TBS attainment percentage points

| Profile | Contrast | Effect [95% interval] | Improved / worsened / tied |
| --- | --- | --- | --- |
| MAB-specialised | E-C | +0.521 [+0.174, +0.868] | 11 / 3 / 6 |
| MAB-specialised | F-D | +0.035 [-0.104, +0.174] | 3 / 2 / 15 |
| MAB-specialised | C-D | +0.000 [-0.174, +0.174] | 3 / 3 / 14 |
| MAB-specialised | E-F | +0.486 [+0.139, +0.868] | 10 / 3 / 7 |
| TBS-specialised | E-C | +0.242 [-0.211, +0.725] | 10 / 7 / 6 |
| TBS-specialised | F-D | +0.000 [-0.211, +0.181] | 4 / 2 / 17 |
| TBS-specialised | C-D | +0.211 [+0.030, +0.393] | 7 / 1 / 15 |
| TBS-specialised | E-F | +0.453 [+0.181, +0.785] | 10 / 1 / 12 |
| Dual-regime | E-C | +0.764 [+0.347, +1.181] | 7 / 0 / 3 |
| Dual-regime | F-D | +0.208 [+0.000, +0.417] | 3 / 0 / 7 |
| Dual-regime | C-D | -0.069 [-0.208, +0.000] | 0 / 1 / 9 |
| Dual-regime | E-F | +0.486 [+0.139, +0.833] | 5 / 0 / 5 |
| Low-expression | E-C | +0.595 [-0.198, +1.389] | 4 / 1 / 2 |
| Low-expression | F-D | +0.496 [+0.198, +0.893] | 4 / 0 / 3 |
| Low-expression | C-D | +0.198 [+0.000, +0.397] | 2 / 0 / 5 |
| Low-expression | E-F | +0.298 [-0.198, +0.794] | 3 / 1 / 3 |

## Prompt exposure and matched-clock controls

| Task | Condition | Mean prompts | Summed processing strength | Summed probability TV |
| --- | --- | --- | --- | --- |
| MAB | A | 0.000 | 0.000 | 0.000 |
| MAB | C | 10.000 | 66.553 | 4.035 |
| MAB | D | 10.000 | 66.553 | 1.160 |
| MAB | E | 3.647 | 28.127 | 1.932 |
| MAB | F | 3.678 | 28.138 | 0.604 |
| TBS | A | 0.000 | 0.000 | 0.000 |
| TBS | C | 10.000 | 64.741 | 1.126 |
| TBS | D | 10.000 | 64.741 | 0.704 |
| TBS | E | 9.992 | 63.854 | 1.547 |
| TBS | F | 9.992 | 63.824 | 1.121 |

Yokes use researcher-assigned clocks from a completed paired arm; they are offline diagnostics, not online policies with future timing information. For TBS, personal yokes preserve target-gap focus. Direct/Socratic differences depend on the authored instruction-following rule; equal nominal strength does not equalise actual choice movement.

| Task | Offline contrast | Effect [95% interval] |
| --- | --- | --- |
| MAB | E-C_yoke_E | +5.6 [-32.8, +40.0] |
| MAB | F-D_yoke_F | +16.1 [-40.3, +73.3] |
| MAB | F_yoke_E-E | -130.8 [-198.9, -65.8] |
| MAB | F-E_yoke_F | -125.3 [-206.4, -48.9] |
| MAB | E_ignored-A | +0.0 [+0.0, +0.0] |
| MAB | F_ignored-A | +0.0 [+0.0, +0.0] |
| MAB | E_misdirected-A | -145.3 [-231.7, -57.2] |
| MAB | F_misdirected-A | -61.4 [-129.7, +6.7] |
| TBS | E-C_on_E | +0.127 [+0.023, +0.231] |
| TBS | F-D_on_F | +0.081 [-0.012, +0.174] |
| TBS | F_on_E-E | -0.451 [-0.648, -0.266] |
| TBS | F-E_on_F | -0.451 [-0.648, -0.266] |
| TBS | E_ignored-A | +0.000 [+0.000, +0.000] |
| TBS | F_ignored-A | +0.000 [+0.000, +0.000] |
| TBS | E_misdirected-A | -0.694 [-0.938, -0.451] |
| TBS | F_misdirected-A | -0.231 [-0.382, -0.093] |

Ignored E/F reproduce A exactly. Misdirected support is a reversed-signal sensitivity, not an estimate of actual human misunderstanding. All profiles and controls remain available in the machine-readable results and HTML profile selector.

## TBS raw score secondary outcome

Raw TBS points are reported separately from attainment. They do not replace the target endpoint or enter a cross-task composite.

| Profile | Contrast | Mean points [95% interval] |
| --- | --- | --- |
| all | C-A | +14.5 [-53.3, +77.9] |
| all | D-A | -0.8 [-56.7, +50.6] |
| all | E-A | +157.5 [+45.2, +276.7] |
| all | F-A | +32.5 [-25.7, +89.6] |
| all | E-C | +143.0 [+26.9, +265.7] |
| all | F-D | +33.3 [-17.5, +88.2] |
| MAB-specialised | C-A | -37.5 [-141.1, +56.4] |
| MAB-specialised | D-A | -18.4 [-108.9, +64.9] |
| MAB-specialised | E-A | +113.0 [-83.1, +329.7] |
| MAB-specialised | F-A | -1.4 [-94.6, +84.1] |
| MAB-specialised | E-C | +150.5 [-48.8, +367.0] |
| MAB-specialised | F-D | +17.0 [-56.0, +93.9] |
| TBS-specialised | C-A | +69.9 [-17.4, +159.0] |
| TBS-specialised | D-A | +16.9 [-45.5, +77.4] |
| TBS-specialised | E-A | +157.3 [-35.2, +368.1] |
| TBS-specialised | F-A | +7.7 [-101.6, +119.3] |
| TBS-specialised | E-C | +87.4 [-106.5, +295.2] |
| TBS-specialised | F-D | -9.2 [-74.8, +60.5] |
| Dual-regime | C-A | -13.1 [-179.1, +147.6] |
| Dual-regime | D-A | +28.4 [-122.5, +158.3] |
| Dual-regime | E-A | +216.2 [+62.6, +377.1] |
| Dual-regime | F-A | +67.8 [-28.8, +158.2] |
| Dual-regime | E-C | +229.4 [+2.0, +471.2] |
| Dual-regime | F-D | +39.5 [-103.2, +196.8] |
| Low-expression | C-A | +20.6 [-309.4, +279.1] |
| Low-expression | D-A | -50.1 [-349.2, +171.4] |
| Low-expression | E-A | +201.2 [-106.2, +634.5] |
| Low-expression | F-A | +160.4 [+43.3, +308.4] |
| Low-expression | E-C | +180.5 [-164.8, +528.3] |
| Low-expression | F-D | +210.5 [+61.8, +444.6] |

## TBS observer and scheduling sensitivities

The current observer is the retained primary configuration. Challenger minus current shows no overall support upgrade. Scheduled minus proactive compares the older fixed TBS E/F policy with the newer retained policy under the same people, actors and seed worlds. This is a whole timing/focus-selection policy difference, not timing alone.

| Profile | Sensitivity | Attainment effect pp [95% interval] |
| --- | --- | --- |
| all | challenger-current E | -0.069 [-0.150, +0.000] |
| all | challenger-current F | +0.012 [-0.023, +0.058] |
| all | scheduled-proactive E | -0.428 [-0.671, -0.185] |
| all | scheduled-proactive F | -0.069 [-0.174, +0.035] |
| MAB-specialised | challenger-current E | +0.035 [-0.069, +0.139] |
| MAB-specialised | challenger-current F | +0.069 [+0.000, +0.174] |
| MAB-specialised | scheduled-proactive E | -0.417 [-0.799, -0.069] |
| MAB-specialised | scheduled-proactive F | +0.069 [-0.069, +0.208] |
| TBS-specialised | challenger-current E | -0.060 [-0.151, +0.000] |
| TBS-specialised | challenger-current F | +0.000 [+0.000, +0.000] |
| TBS-specialised | scheduled-proactive E | -0.242 [-0.694, +0.181] |
| TBS-specialised | scheduled-proactive F | -0.030 [-0.181, +0.151] |
| Dual-regime | challenger-current E | -0.208 [-0.486, +0.000] |
| Dual-regime | challenger-current F | +0.000 [+0.000, +0.000] |
| Dual-regime | scheduled-proactive E | -0.764 [-1.181, -0.347] |
| Dual-regime | scheduled-proactive F | -0.208 [-0.417, +0.000] |
| Low-expression | challenger-current E | -0.198 [-0.496, +0.000] |
| Low-expression | challenger-current F | -0.099 [-0.298, +0.000] |
| Low-expression | scheduled-proactive E | -0.595 [-1.389, +0.198] |
| Low-expression | scheduled-proactive F | -0.397 [-0.794, -0.099] |

## Profile interactions and individual effects

The HTML appendix and results.json contain all ten paired contrasts for every profile, all 60 individual mean effects, and 96 direct comparisons between profile-specific paired effects for the eight main contrasts. Profile interaction intervals use independent within-profile resamples and are post-hoc, exploratory and unadjusted for multiple comparisons. Small groups limit precision.

Direction-only joint tables describe whether the same person improves, ties or worsens in each task. They are descriptive counts, not a pooled efficacy endpoint.

## Interpretation and reproducibility

Known empirical outcomes informed participant reconstruction, including the moderate MAB score calibration. The assistance response assumptions are authored: no human trust/comprehension effect, additional reading time or deadline cost was estimated. The intervals condition on fitted participants and omit fitting, response and model-selection uncertainty. This is internal simulation on an examined cohort and seed namespace, not independent human validation.

The report regenerates 20,000 percentile bootstrap resamples with seed 20261204 (profile offsets are recorded in results.json), sharing each cohort’s person indices across tasks without mixing their numerical outcomes. Means reproduce all 120 available source group contrasts. Intervals can differ slightly from an earlier study’s published values because its bootstrap seed differed. TBS target counts and raw tenth-points remain integer until after within-person differencing, preserving ties.

| Selected endpoint | Verified source | Numerically replayed jobs | Source files checked |
| --- | --- | --- | --- |
| MAB | reports/proactive-style-pilot/local-20261203T155026Z | 360 | 644 |
| TBS | reports/tbs-observer-policy/run-20261204 | 360 | 670 |

The derived report contains results.json, REPORT.md, report.html, EXTRACTED.json.gz and DERIVATION.json with source, code and output hashes. Sources were read only; no participant, predictor, protocol, frozen result or support bundle was changed.
