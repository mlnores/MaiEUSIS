"""Public proactive policy and separate private/estimated recipient processing."""
import copy
import math
import numpy as np
from rdflib import Literal
from scipy.special import ndtr
import participant_response as retained
from socratic_prototype import repeated_socratic as review

CONDITIONS = {'A': ('none', False), 'C': ('direct', False), 'D': ('socratic', False),
              'E': ('direct', True), 'F': ('socratic', True)}
ARMS = tuple(review.observer.MAB)
SETTINGS = {'uptake': .6, 'strength': .5, 'half_life': 20, 'direct_share': .5,
            'value_half_life': 20, 'warmup_responses': 20, 'minimum_best_count': 3.,
            'poor_choice_mass': .5, 'expected_regret_points': 40., 'inferiority_margin_points': 20.,
            'superiority_probability': .8, 'cooldown_trials': 10, 'maximum_prompts': 10}
TBS_SETTINGS = {'historical_trials': 20, 'current_trials': 8, 'expected_regret': .015}


def tbs_risk(forecast, quality, context):
    """Activate the retained TBS shadow screen, without fitting new thresholds.

    Values integrate the public offer law with ideal later decisions. Regret is
    a benchmark loss conditional on responding, not predicted human treatment
    benefit or a claim that the next gamble will fail.
    """
    if set(forecast) != set(quality) or len(quality) != 2:
        raise ValueError('Two matching TBS alternatives required')
    p = np.array([forecast[a] for a in quality])
    q = np.array(list(quality.values()))
    if (not np.isfinite(p).all() or np.any(p < 0) or abs(float(p.sum()) - 1.) > 1e-10
            or not np.isfinite(q).all() or np.any(q < 0) or np.any(q > 1)):
        raise ValueError('Normalised forecast and attainment probabilities required')
    best = sorted(quality, key=lambda a: (-quality[a], a))[0]
    gaps = {a: quality[best] - quality[a] for a in quality}
    regret = sum(forecast[a] * gaps[a] for a in quality)
    enough = (context['historical_count'] >= TBS_SETTINGS['historical_trials']
              and context['count'] >= TBS_SETTINGS['current_trials'])
    return {'best': best, 'expected_regret': regret,
            'poor_choice_mass': sum(forecast[a] for a in quality if gaps[a] > 1e-12),
            'evidence_sufficient': enough,
            'wants_intervention': bool(enough and regret >= TBS_SETTINGS['expected_regret'])}


class PublicContext:
    def __init__(self, historical):
        h = review.observer.rows(historical)
        self.historical_count = len(h); self.historical_digest = review.digest(h)
        self.count = 0; self.last = None; self.digest = review.digest([])

    def observe(self, feedback):
        row = review.observer.rows([feedback])[0]
        if row['index'] != self.count + 1: raise ValueError('Sequential public context required')
        self.digest = review.digest([self.digest, row]); self.last = row; self.count += 1

    def view(self):
        return {'historical_count': self.historical_count, 'historical_digest': self.historical_digest,
                'count': self.count, 'last': copy.deepcopy(self.last), 'current_digest': self.digest}


class RewardEstimate:
    """Discounted public outcome counts with Dirichlet(1,1,1) smoothing.

    Variance is an approximate pseudo-posterior under forgetting, not guaranteed
    uncertainty coverage in the changing environment. No INITIAL/task truth.
    """
    def __init__(self):
        self.counts = np.zeros((6, 3)); self.index = 0; self.responses = 0

    def predict(self):
        alpha = 1. + self.counts
        total = alpha.sum(axis=1)
        p = alpha / total[:, None]
        rewards = np.array([[100, 0, -100]] * 3 + [[200, 0, -200]] * 3, dtype=float)
        mean = (p * rewards).sum(axis=1)
        variance = ((p * rewards ** 2).sum(axis=1) - mean ** 2) / (total + 1.)
        return {'means': mean.tolist(), 'variances': variance.tolist(),
                'effective_counts': self.counts.sum(axis=1).tolist(), 'responses': self.responses,
                'method': 'public discounted Dirichlet counts, half-life20; approximate uncertainty'}

    def observe(self, feedback):
        row = review.observer.rows([feedback])[0]
        if row['index'] != self.index + 1:
            raise ValueError('Public value updates must be sequential')
        self.counts *= 2. ** (-1 / SETTINGS['value_half_life'])
        if not row['timed_out'] and row['choice'] in ARMS:
            a = ARMS.index(row['choice']); gain = row['outcome']
            self.counts[a, 0 if gain > 0 else 1 if gain == 0 else 2] += 1
            self.responses += 1
        self.index = row['index']


def risk(forecast, estimate):
    p = np.array([forecast[a] for a in ARMS])
    if np.any(p < 0) or not np.isfinite(p).all() or abs(float(p.sum()) - 1.) > 1e-10:
        raise ValueError('Normalised response-conditional forecast required')
    mean = np.array(estimate['means']); variance = np.array(estimate['variances'])
    best = int(mean.argmax()); gaps = mean[best] - mean
    z = (gaps - SETTINGS['inferiority_margin_points']) / np.sqrt(np.maximum(1e-12, variance[best] + variance))
    confidence = ndtr(z); confidence[best] = 0.
    bad = confidence >= SETTINGS['superiority_probability']
    mass = float(p[bad].sum()); regret = float(p @ gaps)
    enough = estimate['responses'] >= SETTINGS['warmup_responses'] and estimate['effective_counts'][best] >= SETTINGS['minimum_best_count']
    wants = bool(enough and mass >= SETTINGS['poor_choice_mass'] and regret >= SETTINGS['expected_regret_points'])
    return {'best': ARMS[best], 'poor_choice_mass': mass, 'expected_regret': regret,
            'bad_options': [a for a, flag in zip(ARMS, bad) if flag],
            'superiority_probabilities': dict(zip(ARMS, map(float, confidence))),
            'evidence_sufficient': bool(enough), 'wants_intervention': wants}


def decide(task, index, context, event, forecast, estimate, last_prompt, prompt_count):
    """All arguments are public records or observer estimates; never an actor."""
    ev = review.observer.evaluation(task, event)
    if index != ev['index'] or context['count'] != index - 1 or (context['last'] and context['last']['index'] >= index):
        raise ValueError('Current/future choice in public prefix')
    if task == 'MAB':
        r = risk(forecast, estimate)
        quality = dict(zip(ARMS, estimate['means']))
        criterion = {'criterion': 'recent_expected_reward', 'units': 'points', 'estimate': estimate,
                     'uncertainty': 'Approximate normal superiority screen from discounted Dirichlet variance; not calibrated coverage.'}
        previous = context['last'].get('choice') if context['last'] and not context['last']['timed_out'] else None
        focus = ('repetition_review' if previous == r['best'] else 'evidence_review') if r['wants_intervention'] else 'balanced_review'
    else:
        quality, criterion = review.observer.quality('TBS', [], ev)
        r = tbs_risk(forecast, quality, context)
        focus = 'target_gap_review' if r['wants_intervention'] else 'balanced_review'
    spaced = last_prompt is None or index - last_prompt >= SETTINGS['cooldown_trials']
    room = prompt_count < SETTINGS['maximum_prompts']
    gate = bool(r['wants_intervention'] and spaced and room)
    result = {'task': task, 'index': index, 'focus': focus, 'recommendation': r['best'],
              'forecast': {'probabilities': dict(forecast), 'scope': 'Next response if no NEW advice; existing advice carryover included.'},
              'quality': quality, 'criterion': criterion, 'risk': r,
              'gate': {'deliver': gate, 'cooldown_ok': spaced, 'budget_ok': room, 'past_prompts': prompt_count},
              'reason': ('Forecast-weighted target-attainment benchmark loss at least 0.015; public-prefix and timing limits passed.'
                         if task == 'TBS' else 'Estimated disadvantage and credible alternative; timing limits applied.')
                        if gate else 'Withhold: low risk, insufficient evidence or timing limit.',
              'historical_digest': context['historical_digest'], 'current_digest': context['current_digest'],
              'boundary': 'Only public histories, visible task fields, own advice history and observer estimates.'}
    return result


def message(decision, condition):
    style, personalised = CONDITIONS[condition]
    focus = decision['focus'] if personalised else 'balanced_review'
    cue = {**decision, 'focus': focus, 'untargeted_focus': focus}
    if style == 'socratic':
        return review.observer.wording(cue, 'socratic_targeted' if personalised else 'socratic_generic')
    rationale = {'balanced_review': 'Review the task evidence and alternatives.',
                 'repetition_review': 'Check whether the evidence supports retaining the previous option.',
                 'evidence_review': 'Check the accumulated evidence for the alternatives.',
                 'target_gap_review': 'Check the target gap and remaining choices.'}[focus]
    return 'Consider ' + decision['recommendation'].upper() + ' under the current public criterion. ' + rationale + ' The estimate remains uncertain.'


def dossier(decision):
    triples = review.dossier(decision)
    scope = next(row for row in triples if row[1] == str(review.NS.scope))
    triples.remove(scope)
    root = scope[0]
    triples.append([root, str(review.NS.scope), Literal('Research delivery rule: ' + decision['delivery_basis'] + '; not a native ontology certification.').n3()])
    triples.append([root, str(review.NS.expectedRegret), Literal(decision['risk']['expected_regret']).n3()])
    triples.append([root, str(review.NS.riskWantsIntervention), Literal(decision['risk']['wants_intervention']).n3()])
    triples.append([root, str(review.NS.gateEligible), Literal(decision['gate']['deliver']).n3()])
    return sorted(triples)


class Processing:
    """Same class used with private recipient state or independent observer state.

    The calling boundary determines which state is supplied; neither state
    object is accepted. A skip leaves existing memory decaying normally.
    """
    def __init__(self, task, direct_share=.5):
        if task not in ('MAB', 'TBS') or not 0 <= direct_share <= 1:
            raise ValueError('Invalid processing configuration')
        self.task, self.direct_share = task, direct_share
        self.last = None; self.style = None; self.focus = None; self.recommendation = None; self.direction = 1.

    def receive(self, decision, condition, scenario='review', ignore_focus=False):
        style, personalised = CONDITIONS[condition]
        if style == 'none' or scenario not in ('review', 'ignored', 'misdirected') or decision['task'] != self.task:
            raise ValueError('Invalid delivered suggestion')
        if scenario == 'ignored': return
        self.last = decision['index']; self.style = style
        self.focus = decision['focus'] if personalised and not ignore_focus else 'balanced_review'
        self.recommendation = decision['recommendation']; self.direction = -1. if scenario == 'misdirected' else 1.

    def apply(self, index, baseline, *, q=None, counts=None, previous=None, event=None):
        if self.last is None: return copy.deepcopy(baseline), None
        age = index - self.last
        if age < 0: raise ValueError('Advice cannot influence an earlier trial')
        signals = retained.mab_signals(q, counts, previous) if self.task == 'MAB' else retained.tbs_signals(event)
        expected = ARMS if self.task == 'MAB' else tuple(o['id'] for o in event['options'])
        if tuple(baseline) != tuple(expected): raise ValueError('Baseline alternative order differs')
        own = sum((signals[f] * (1 / len(signals)) for f in signals), np.zeros(len(baseline))) if self.focus == 'balanced_review' else signals[self.focus]
        # A TBS point instruction concerns the displayed offer on that trial.
        # Afterwards the remembered review focus continues with current offers;
        # no new SAFE/RISKY instruction is silently issued by the simulator.
        instruction_applicable = self.style == 'direct' and (self.task == 'MAB' or age == 0)
        own = np.asarray(own); share = self.direct_share if instruction_applicable else 0.
        instruction = np.full(len(baseline), -1 / (len(baseline) - 1))
        instruction[list(baseline).index(self.recommendation)] = 1.
        signal = (1 - share) * own + share * instruction
        decay = 2. ** (-age / SETTINGS['half_life']); strength = SETTINGS['strength'] * decay
        values = np.array(list(baseline.values()))
        z = np.log(values) + self.direction * strength * signal
        reviewed = np.exp(z - z.max()); reviewed /= reviewed.sum()
        final = (1 - SETTINGS['uptake']) * values + SETTINGS['uptake'] * reviewed
        adjusted = dict(zip(baseline, map(float, final)))
        return adjusted, {'last_prompt': self.last, 'age': age, 'style': self.style, 'focus': self.focus,
                          'remembered_recommendation': self.recommendation, 'direct_share': share,
                          'instruction_applicable': instruction_applicable,
                          'strength': strength, 'uptake': SETTINGS['uptake'], 'signal': signal.tolist(),
                          'tv': .5 * sum(abs(adjusted[a] - baseline[a]) for a in baseline)}
