# Dynamic MAB reconstruction comparison

27 November 2026. Model `mab-dynamic-reconstruction-1.0` and coordinator
`mab-dynamic-pilot-1.0`. This is a new, research-only reconstruction workflow.
It preserves all original models, input workbooks, frozen studies and reports.
TBS and assistance-response mechanisms are unchanged.

## Question and eight candidates

Can three additions preserve individuals' observed behavior more faithfully,
including the empirical Dual-regime/Low-expression MAB separation?
No desired score or profile ranking is imposed during fitting or selection.

| Variant | Adaptive learning S | Persistent response-state O | Choice history/exploration H |
|---|---|---|---|
| M0 | off | off | off |
| S | on | off | off |
| O | off | on | off |
| H | off | off | on |
| SO | on | on | off |
| SH | on | off | on |
| OH | off | on | on |
| SOH | on | on | on |

These are reconstruction model identifiers, not assistance conditions A/C/D/E/F.
Each has the same response-status and recorded-RT observation interface.
M0's choice and value updates exactly reduce to the legacy dual RW model for
the same alpha/beta parameters. Its newly fitted parameters can differ because
all eight candidates use the same joint observation objective and partial pooling.
Legacy supplied parameters are retained separately for common diagnostic metrics.

## Mechanisms

S retains positive/negative prediction-error learning rates but permits them to
vary with an option-specific statistic from previously observed prediction
errors. With exponential averages m and s of signed and squared errors,
e = (sqrt(m^2 + 1e-12) - 1e-6) / sqrt(s + 0.25), and the update rate is
sigmoid(base logit alpha + adaptation gain * e). The error averages update only
after feedback, with fixed weight 0.2. The gain is fitted and can have either
sign. This is a persistent-surprise heuristic, not a recovered true volatility
process; acquisition and persistent misprediction can also activate it. No true
reversal flags or trial-50 strategy switch is supplied to the actor. Values carry
across the session, and no unchosen option receives an outcome update.

H adds three terms to beta * Q in the option logits: a previous-trial repetition
term, one modulation of that term by the previous reward divided by 200, and an
exploration coefficient times centered 1/sqrt(1 + discounted choice count).
Counts retain 0.98 per elapsed trial. The terms have separate fitted coefficients;
negative repetition represents alternation, and a negative exploration coefficient
represents avoidance of less sampled options. This count proxy is not an exact
Bayesian uncertainty estimate. A missed/invalid choice clears the immediate
repetition term; elapsed trials still decay counts. A known choice can update
choice history even if its outcome is ineligible for value learning.

O is an exact two-state forward hidden Markov observation model. State 0 uses
the value/history distribution. State 1 mixes that distribution with uniform
responding, has an increased omission log-odds, and a fitted signed RT-location
shift. State 1 is therefore defined as lapse-prone; neither state is a diagnosis
of attention, fatigue or competence. The RT shift may indicate faster or slower
responses. State persistence and onset are fitted individually; a population
time-on-task slope affects onset. The initial distribution is the stationary
distribution of the initial transition matrix. Only past observations determine
the next prior state distribution; there is no future-state smoothing in prediction.

For tractable and identifiable first candidates, attention does not separately
change outcome encoding: every eligible reward updates the deterministic Q state.
Beta is constant within a session; O changes lapse/omission probabilities, while
S changes learning. These restrictions help distinguish the proposed mechanisms.

## Timing and missingness

The joint observation model is P(response status) * P(choice | response) *
P(recorded RT | response, choice). The shared latent state couples these factors.
Current RT is an observed outcome, never a pre-choice predictor. RT conflict is
the entropy of the pre-choice value/history distribution, with a fitted coefficient.
Missing RT is integrated out, without discarding the trial's choice/status.
Timeouts contribute status likelihood, with no fabricated RT density or Q update.

All 11,196 retained MAB RTs are preserved. One source-valid recorded RT is
5017.578125 ms. The lognormal observation model represents recorded latency
conditional on the recorded response status; it is not truncated into a physical
deadline model. A generated latency above five seconds does not create another
omission. The existing 700/5000 ms synthetic placeholders are never training data.
Future real-time deployment requires a separate deadline/measurement model.
Response-time missingness itself is not modeled as an attention signal.

## Fitting and information boundaries

The common cohort has 60 people, excluding E002/E003, with 200 MAB trials each.
Profile labels and continuous profile scores are not predictors, parameter priors,
or fitting targets. Four development participants, one per profile, are only
engineering/recovery fixtures. Profile groups are used after fitting for reporting.

Individual MAP estimates have shared Gaussian prior locations and fixed scales.
Population attention parameters (omission shift, lapse weight, RT shift and onset
time slope) are shared and estimated from the same fitting prefixes. Coordinate
updates alternate individual fits, the population attention fit and exact shared
location updates, followed by a final individual refit. The default budget is two
population rounds, three deterministic starts, and 250 local optimizer iterations.
Population optimization has a separate maximum of 100 iterations. The budget is
recorded; this is not a claim that a global optimum or population posterior was found.

Training uses trials 1-150. Joint, choice-only, omission and RT predictive losses
are evaluated on 151-200. Earlier test feedback and RT may update the next test
prediction, but no later event enters an earlier prediction. Full 200-trial fits
are separately labeled reconstruction fits and never score held-out prediction.
Population hyperparameters are also prefix-only for predictive evaluation.
The cohort was already examined; these are internal chronological checks.

All candidates predict the same available observations. Choice loss is reported
per eligible choice, omission loss per trial and RT loss per available response
time. Joint loss is per trial. RT densities use seconds, so negative RT NLL is
possible and is not an error. The assistant never receives private actor states.

## Simulation, recovery and verification

The joint sampler draws a persistent latent state, response status, choice and
recorded RT coherently. It uses the original MAB environment, but actual shifts
and unchosen outcomes remain evaluator-only. Common keyed random streams are
shared across candidate variants within actor and repetition. The default is
256 fresh sessions per actor/model. Both fresh-run comparisons and recovery use
the person's original recorded-RT availability mask, with generated timeouts
remaining missing too. This conditions on the observation pattern rather than
inferring a missingness mechanism. They are repeated simulations, not more people.
Original RW values define the exploration diagnostic consistently across every
candidate; raw switches, feedback contingencies, run lengths, omissions and timing
are reported too. Score order is evaluated, never forced or used as the fit target.

Conditional recovery generates eight datasets per candidate for each of four
development fixtures, preserving the original recorded-RT availability mask.
Every generated dataset is fitted with all eight candidates on its first 150
trials; later 50-trial joint predictions define a tie-aware confusion matrix.
Individual transformed-parameter errors are retained. Candidate population
parameters/prior locations stay fixed from real training fits in this recovery.
It therefore does NOT establish population-parameter recovery or quantify their
uncertainty. Weak recovery must be reported; it does not automatically relabel a
state, discard an inconvenient person or promote the most complex model.

Fit uncertainty is not propagated into the first fresh-run comparison. Partial
pooling is regularization, not a substitute for a full uncertainty analysis.
Population bootstrap/posterior uncertainty and richer RT/deadline alternatives
remain separate follow-up work if the candidate mechanisms are supported.

Mandatory preflight checks analytic gradients against finite differences, exact
legacy-RW reduction, prefix boundaries and full-mechanism optimizer convergence
on four real development prefixes. Unit tests additionally enumerate all latent
sequences on a short fixture and check generative/replay consistency.

Final verification replays fitted likelihoods/MAP objectives, every fresh session,
conditional-recovery predictions and confusion labels without refitting optimizers.
Sealed checkpoints, root leases, input/code/dependency hashes and an export digest
map protect resumption. A failed stage can resume; completed actor fits are reused.

## Explicit deployment boundary

These models have a joint sampler. They are intentionally rejected by the old
assistance actor interface, which draws omissions independently and supplies
placeholder timing. No frozen assistance study is silently changed. After the
reconstruction comparison and recovery checks, integrating a supported new actor
with assistance requires an explicit joint-sampling interface and another frozen run.

Methodological context: Behrens et al. (2007), doi:10.1038/nn1954;
Wilson and Collins (2019), doi:10.7554/eLife.49547;
Ashwood et al. (2022), doi:10.1038/s41593-021-01007-z.
