"""Research-only, one-prompt content experiment for history-based MAB actors.

Public history selects a cue. Private actor coefficients implement an explicit
response hypothesis; they never enter the assistant. The old actor/interface,
frozen studies, argument rules and delivery policies are unchanged.
"""
import copy
import math
from statistics import NormalDist

import numpy as np

from . import mab_dynamic as dynamic
from ..records import require
from ..simulation import Environment, select, uniform
from ..tasks.mab import ARMS

VERSION = 'switching-content-response-1.0'
FOCI = ('balanced_review', 'repetition_review', 'reward_history_review', 'sampling_review')
COMPONENTS = ('repetition', 'reward_repetition', 'exploration')
CONTENTS = ('task_aware', 'individual_targeted', 'untargeted')


def summary(history):
    """Only actual adjacent, valid observations; never bridge missed responses."""
    pairs = [(a, b) for a, b in zip(history, history[1:])
             if not a['timed_out'] and not b['timed_out']
             and a['choice'] in ARMS and b['choice'] in ARMS
             and b['index'] == a['index'] + 1]
    positive = [(a, b) for a, b in pairs if a['outcome'] > 0]
    switches = sum(a['choice'] != b['choice'] for a, b in pairs)
    after_gain = sum(a['choice'] != b['choice'] for a, b in positive)
    return {'adjacent_pairs': len(pairs), 'switches': switches,
            'switch_rate': switches / len(pairs) if pairs else None,
            'positive_pairs': len(positive), 'switches_after_gain': after_gain,
            'switch_after_gain_rate': after_gain / len(positive) if positive else None,
            'evidence': sorted({r.get('trial_id', str(r['index'])) for pair in pairs for r in pair})}


def qualifies(value, minimum_pairs=12, minimum_positive=4):
    return (value['adjacent_pairs'] >= minimum_pairs and value['positive_pairs'] >= minimum_positive
            and value['switch_rate'] >= .75 and value['switch_after_gain_rate'] >= .75)


def focus_set(task, baseline, public_history, seed, index):
    """Historical prefix AND current public evidence; labels/parameters absent.

TBS never inherits an MAB switching cue. Its targeted/generic equality is an
explicit structural control, not an independent demonstration of preservation.
"""
    if task == 'TBS':
        return {'task_aware': 'task_review', 'individual_targeted': 'task_review',
                'untargeted': 'expected_gain_review'}, {'applicable': False, 'reason': 'MAB tendency is not transferred to TBS.'}
    recent = summary(public_history[-24:])
    applicable = qualifies(baseline) and qualifies(recent)
    random_focus = FOCI[1 + min(2, int(3 * uniform(seed, 'untargeted-focus', index)))]
    return dict(zip(CONTENTS, ('balanced_review', 'repetition_review' if applicable else 'balanced_review', random_focus))), {
        'applicable': applicable, 'historical_prefix': baseline, 'recent_public_prefix': recent,
        'reason': 'Review the evidence for another switch; frequent switching is not itself an error.'}


def allocation(focus):
    if focus == 'balanced_review':
        return np.ones(3) / 3
    require(focus in FOCI[1:], 'Unknown review focus')
    return np.eye(3)[FOCI.index(focus) - 1]


def normalize(values):
    values = np.asarray(values, dtype=float)
    require(np.all(values >= 0) and np.isfinite(values).all() and values.sum() > 0, 'Invalid probabilities')
    return values / values.sum()


def conditional(values, options):
    require(len(options) >= 1 and set(options) <= set(ARMS), 'Unsupported comparison set')
    mask = np.array([a in options for a in ARMS], dtype=float)
    return normalize(np.asarray(values) * mask)


def response_states(actor, intervention, focus, strength, rho=.6):
    """Fixed total review budget, distributed across three history components.

Generic spreads the budget equally; targeted/untargeted focuses allocate it to
one component. Multipliers attenuate either sign; no coefficient is declared
harmful. Reward values, learning rates, lapse/omission/timing rules stay fixed.
Direct advice retains a point target: content effects are structural zeros.
Strength zero is the focus-ignored control, with assistance still present.
"""
    require(0 <= strength <= 1 and 0 <= rho <= 1, 'Invalid response setting')
    state = actor.state
    pred = state.predict(state.index + 1)
    if intervention['style'] == 'direct':
        recommended = intervention['recommendation']['option_id']
        q = np.zeros((2, 6)); q[:, ARMS.index(recommended)] = 1
    else:
        options = [c['option_id'] for c in intervention['comparisons']]
        require(len(options) == 2, 'MAB questions require the same two accepted alternatives')
        beta = math.exp(state.p['log_beta'])
        logits = beta * state.q.copy()
        repeat = np.eye(6)[state.previous] if state.previous is not None else np.zeros(6)
        novelty = 1 / np.sqrt(1 + state.counts); novelty -= novelty.mean()
        features = (repeat, repeat * state.previous_reward / 2, novelty)
        for name, feature, weight in zip(COMPONENTS, features, allocation(focus)):
            logits += state.p[name] * (1 - strength * weight) * feature
        base = normalize(np.exp(logits - logits.max()))
        lapse = float(dynamic.expit(state.g['lapse_logit'])) if 'O' in state.active else 0.
        q = np.array([conditional(base, options), conditional((1-lapse)*base+lapse/6, options)])
    result = (1-rho)*pred['choices'] + rho*q
    require(np.allclose(result.sum(axis=1), 1), 'Invalid state-specific assisted response')
    return result, q


class MABActor:
    """Joint sampler with policy-aware filtering after a guided choice."""
    def __init__(self, variant, parameters, population, seed, rt_mask, session_id):
        require(variant in ('H', 'OH'), 'Use the frozen H/OH reconstruction fits')
        self.state = dynamic.Filter(variant, parameters, population)
        self.env = Environment('MAB', 'full', seed)
        self.seed = seed; self.rt_mask = list(rt_mask); self.session_id = session_id
        require(len(self.rt_mask) == 200, 'Original RT mask must have 200 entries')
        self.history = []; self.events = []; self.z = 0; self._evaluation = None

    def evaluation(self):
        # Native environment evaluation applies this trial's stochastic change.
        # Calling it again would apply the same change twice. Reuse the actual
        # preparation snapshot for evidence, scoring and the eventual outcome.
        if self._evaluation is None:
            self._evaluation = self.env.evaluation(self.session_id, self.state.index+1)
        return copy.deepcopy(self._evaluation)

    def expected_gain(self, choices):
        pred = self.state.predict(self.state.index+1)
        private = self.env.evaluator_state()['probabilities']
        ev = self.evaluation()
        values = np.array([sum(p*v for p,v in zip(ps,o['outcomes'])) for ps,o in zip(private,ev['options'])])
        response = pred['prior']*(1-pred['omissions'])
        return float(np.sum(response[:,None]*choices*values)-200*np.dot(pred['prior'],pred['omissions']))

    def step(self, choices=None):
        index = self.state.index+1; ev = self.evaluation(); pred = self.state.predict(index)
        options = pred['choices'] if choices is None else np.asarray(choices)
        require(options.shape == (2,6) and np.allclose(options.sum(axis=1),1), 'Bad joint action distribution')
        if 'O' in self.state.active:
            if index == 1:
                self.z = int(uniform(self.seed,'dynamic-attention-initial',index)<pred['prior'][1])
            else:
                on, recovery, _, _ = self.state.transition(index)
                self.z = int(uniform(self.seed,'dynamic-attention-transition',index)<(on if self.z==0 else 1-recovery))
        missed = uniform(self.seed,'dynamic-omission',index)<pred['omissions'][self.z]
        choice = 'NO_RESPONSE' if missed else select(dict(zip(ARMS,map(float,options[self.z]))),uniform(self.seed,'dynamic-choice',index))
        rt = None
        if not missed:
            u = max(1e-12,min(1-1e-12,uniform(self.seed,'dynamic-recorded-rt',index)))
            rt = 1000*math.exp(pred['rt_locations'][self.z]+pred['rt_scale']*NormalDist().inv_cdf(u))
        fb = self.env.outcome(ev,choice)
        fb['response_ms'] = rt if self.rt_mask[index-1] else None
        row = dict(fb, choice_eligible=not missed, model_eligible=not missed)
        # Filtering must use the actual policy-conditioned choice emission.
        # Leaving baseline emissions here would mistake advice-following for a
        # change of latent state in OH. Derivative arrays have dimension zero.
        if choices is not None:
            self.state.cache = {**pred, 'choices': options.copy()}
        self.state.observe(row)
        self.history.append(row); self.events.extend((ev,fb))
        self._evaluation = None
        return fb


class TBSActor:
    """Unchanged original state/feedback actor; no MAB trait transfer."""
    def __init__(self, spec, seed, session_id):
        from ..agents import Participant
        self.actor = Participant(spec,'TBS','null')
        self.env = Environment('TBS','full',seed)
        self.seed=seed; self.session_id=session_id; self.events=[]; self.history=[]; self._evaluation=None

    def __deepcopy__(self, memo):
        # Participant holds imported task modules; reconstruct those immutable
        # adapters and copy only the evolving history/environment.
        result=TBSActor(copy.deepcopy(self.actor.spec,memo),self.seed,self.session_id)
        memo[id(self)]=result
        result.env=copy.deepcopy(self.env,memo)
        result.actor.history=copy.deepcopy(self.actor.history,memo)
        result.events=copy.deepcopy(self.events,memo)
        result.history=copy.deepcopy(self.history,memo)
        result._evaluation=copy.deepcopy(self._evaluation,memo)
        return result

    def evaluation(self):
        if self._evaluation is None:
            self._evaluation=self.env.evaluation(self.session_id,len(self.history)+1)
        return copy.deepcopy(self._evaluation)

    def baseline(self):
        base,_,effect=self.actor.distribution(self.evaluation(),None)
        return base,effect['omission_probability']

    def expected_gain(self, probabilities):
        _,omission=self.baseline();ev=self.evaluation()
        return (1-omission)*sum(probabilities[o['id']]*o['probability']*o['amount'] for o in ev['options'])

    def step(self, probabilities=None):
        ev=self.evaluation();base,omission=self.baseline()
        p=base if probabilities is None else probabilities
        choice=select(p,uniform(self.seed,'choice',ev['index']))
        if uniform(self.seed,'omission',ev['index'])<omission:choice='NO_RESPONSE'
        fb=self.env.outcome(ev,choice);self.actor.observe(ev,fb)
        self.history.append({**fb,'block':ev['block'],'remaining':ev['remaining']})
        self.events.extend((ev,fb));self._evaluation=None;return fb


def tbs_response(actor, intervention, focus, strength, rho=.6):
    from ..tasks.tbs_participant import assistance_target
    base,_=actor.baseline();ev=actor.evaluation()
    q=assistance_target(ev,base,intervention)
    if intervention['style']=='socratic' and focus=='expected_gain_review' and ev['remaining']>1:
        raw={o['id']:o['probability']*o['amount'] for o in ev['options']};total=sum(raw.values())
        other={a:v/total for a,v in raw.items()}
        q={a:(1-strength)*q[a]+strength*other[a] for a in q}
    return {a:(1-rho)*base[a]+rho*q[a] for a in base},q


def finish(actor, first_probabilities=None):
    """One cue, then unaided completion; no repeated prompts or learning transfer."""
    first = actor.step(first_probabilities)
    while not actor.env.done:
        actor.step()
    metrics=copy.deepcopy(actor.env.metrics())
    return first,metrics


def wording(task, style, focus, generic):
    if task=='TBS':
        return generic + (' Compare probability times gain, distinguishing immediate points from target attainment.'
                          if focus=='expected_gain_review' else '')
    cues={
        'balanced_review':'Review recorded rewards together with repetition, previous feedback and sampling history.',
        'repetition_review':'What evidence justifies another switch here, compared with retaining the better-supported alternative?',
        'reward_history_review':'How should the previous gain or loss influence your next choice, alongside accumulated evidence?',
        'sampling_review':'What does the sampling history leave uncertain about these alternatives?'}
    cue=cues[focus]
    if style=='direct':
        cue={
            'balanced_review':'Review recorded rewards together with repetition, previous feedback and sampling history.',
            'repetition_review':'Check the accumulated evidence before switching again; frequent switching alone does not establish an error.',
            'reward_history_review':'Weigh the previous gain or loss alongside accumulated evidence before choosing.',
            'sampling_review':'Review what the sampling history leaves uncertain about the alternatives.'}[focus]
    return generic+' '+cue if style=='direct' else cue
