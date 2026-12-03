"""Independent participant execution and public-history observer for support study.

No fitting occurs here. Observer specifications contain prefix-150 fits only;
participant specifications contain full reconstruction fits and optional score
calibration. The two specifications are never passed to the same constructor.
"""
import copy
import math
from statistics import NormalDist

import numpy as np
from scipy.special import expit
import mab_combined_models as combined
import mab_duration_models as member
from socratic_prototype.reconstruction import mab_structure as model
from socratic_prototype.simulation import Environment, select, uniform
from socratic_prototype import repeated_socratic as review

GENERATORS = ('member', 'score_moderate')
OBSERVERS = ('member', 'combined_always')
ARMS = tuple(model.ARMS)


def public_row(row):
    out = review.observer.rows([row])[0]
    out['choice_eligible'] = not out['timed_out']
    out['model_eligible'] = not out['timed_out']
    return out


class Predictor:
    """Fixed prefix-fitted parameters; latent estimates follow current feedback.

    Calling predict twice before feedback is idempotent. Every update uses a
    projected public record, including assisted feedback; parameters stay fixed.
    A new session resets values, episodes, beliefs and mismatch buffers.
    """
    def __init__(self, specification, variant):
        if variant not in OBSERVERS:
            raise ValueError('Unknown observer')
        allowed = {'parameters', 'coefficients', 'gains', 'fit_prefix', 'fold', 'training_ids'}
        if set(specification) != allowed or specification['fit_prefix'] != 150:
            raise ValueError('Only a prefix-150 observer specification is accepted')
        self.variant = variant
        self.spec = copy.deepcopy(specification)
        self.state = model.Filter('H', self.spec['parameters'], model.GLOBAL_DEFAULT)
        self.episodes = member.Episodes()
        self.belief = combined.belief.Belief('colour_belief')
        self.monitor = combined.window.Observer()
        self.theta = np.asarray(self.spec['coefficients'])
        self.index = 0
        self.cache = None

    def predict(self):
        if self.cache is not None:
            return self.cache['probabilities'].copy()
        index = self.index + 1
        base = self.state.predict(index)['choices'][0]
        record = {**self.episodes.predict(index),
                  'belief_values': self.belief.predict(index).tolist()}
        extra = combined.features([record], self.variant)[0] @ self.theta
        if np.any(extra):
            logits = np.log(base) + extra
            base = np.exp(logits - logits.max())
            base /= base.sum()
        correction = self.monitor.predict(index)
        probabilities, _, applied = combined.window.correct(
            base, correction, self.spec['gains'], combined.CONFIG[self.variant][2])
        self.cache = {'base': base, 'probabilities': probabilities, 'applied': applied}
        return probabilities.copy()

    def observe(self, feedback):
        row = public_row(feedback)
        if row['index'] != self.index + 1:
            raise ValueError('Out-of-order public feedback')
        self.predict()
        self.monitor.observe(row, ARMS, self.cache['base'], self.state.q.copy())
        self.episodes.observe(row, ARMS)
        self.belief.observe(row, ARMS)
        self.state.observe(row)
        self.index += 1
        self.cache = None


class Participant:
    """Member participant with an optional frozen moderate score preference."""
    def __init__(self, specification, variant, seed, session_id):
        if variant not in GENERATORS:
            raise ValueError('Unknown participant variant')
        self.variant = variant
        self.spec = copy.deepcopy(specification)
        self.parameters = self.spec['parameters']
        self.state = model.Filter('H', self.parameters, model.GLOBAL_DEFAULT)
        self.episodes = member.Episodes()
        self.env = Environment('MAB', 'full', seed)
        self.seed, self.session_id = seed, session_id
        self.history = []
        self._evaluation = None

    def evaluation(self):
        if self._evaluation is None:
            self._evaluation = self.env.evaluation(self.session_id, len(self.history) + 1)
        return copy.deepcopy(self._evaluation)

    def baseline(self):
        index = len(self.history) + 1
        base = self.state.predict(index)['choices'][0]
        extra = member.features([self.episodes.predict(index)], 'duration_member')[0] @ np.asarray(self.spec['coefficients'])
        if np.any(extra):
            logits = np.log(base) + extra
            base = np.exp(logits - logits.max())
            base /= base.sum()
        if self.variant == 'score_moderate':
            weight, anchor = self.spec['score']['weight'], self.spec['score']['anchor']
            if not 0 <= weight <= .5 or not 0 <= anchor < 6:
                raise ValueError('Not the retained moderate score calibration')
            base = (1 - weight) * base
            base[anchor] += weight
        return dict(zip(ARMS, map(float, base)))

    def step(self, probabilities=None):
        event = self.evaluation()
        index = event['index']
        probabilities = self.baseline() if probabilities is None else probabilities
        # A supplied response still requires a prediction before state feedback.
        self.state.predict(index)
        a, b = self.spec['heads']
        missed = uniform(self.seed, 'dynamic-omission', index) < expit(a + b * ((index - 1) / 199 - .5))
        choice = 'NO_RESPONSE' if missed else select(probabilities, uniform(self.seed, 'dynamic-choice', index))
        rt = None
        if not missed and self.spec['rt_mask'][index - 1]:
            u = max(1e-12, min(1 - 1e-12, uniform(self.seed, 'dynamic-recorded-rt', index)))
            prob = np.array(list(probabilities.values()))
            entropy = -float(prob @ np.log(prob)) / math.log(6)
            p = self.parameters
            rt = 1000 * math.exp(p['rt_location'] + p['rt_conflict'] * (entropy - .5)
                                 + math.exp(p['log_rt_scale']) * NormalDist().inv_cdf(u))
        feedback = self.env.outcome(event, choice)
        row = {'index': index, 'choice': choice, 'timed_out': bool(missed),
               'choice_eligible': not missed, 'model_eligible': not missed,
               'outcome': float(feedback['outcome']), 'response_ms': rt,
               'score_after': feedback['score_after']}
        self.episodes.observe(row, ARMS)
        self.state.observe(row)
        self.history.append(row)
        self._evaluation = None
        return row


def decision(task, historical, current, event, key, probabilities):
    """Public-only targeting with a common, logged shadow intervention gate.

    All support arms still receive ten reviews. Thresholds are authored and
    descriptive; the gate is not an empirically validated benefit estimator.
    """
    h = review.observer.rows(historical)
    c = review.observer.rows(current)
    ev = review.observer.evaluation(task, event)
    quality, criterion = review.observer.quality(task, c, ev)
    probabilities = dict(probabilities)
    if set(probabilities) != set(quality) or abs(sum(probabilities.values()) - 1) > 1e-9:
        raise ValueError('Invalid public forecast')
    best = sorted(quality, key=lambda a: (-quality[a], a))[0]
    regret = sum(probabilities[a] * (quality[best] - quality[a]) for a in quality)
    threshold = 40. if task == 'MAB' else .015
    if task == 'MAB':
        # Public reward estimates pool outcomes and can lag reversals. Minimum
        # counts are an evidence guard, not calibrated posterior confidence.
        count = criterion['estimates'][best]['observations']
        enough = len(c) >= 20 and count >= 4
    else:
        enough = len(h) >= 20 and len(c) >= 8
    gate = bool(enough and regret >= threshold)
    previous = c[-1].get('choice') if c and not c[-1]['timed_out'] else None
    focus = ('repetition_review' if previous == best else 'evidence_review') if task == 'MAB' else 'target_gap_review'
    focus = focus if gate else 'balanced_review'
    signals = review.bounded_signals(task, c, ev, quality)
    untargeted = tuple(signals)[int(review.digest([key, 'untargeted'])[:12], 16) % len(signals)]
    result = {'task': task, 'index': ev['index'], 'focus': focus,
              'reason': 'Forecast-weighted disadvantage exceeds the public-evidence threshold.' if gate else 'Balanced review; public-evidence threshold not met.',
              'untargeted_focus': untargeted,
              'forecast': {'probabilities': probabilities, 'historical_observations': len(h),
                           'scope': 'Public-prefix-fitted observer; no participant parameters or target scores.'},
              'quality': quality, 'criterion': criterion, 'pair': list(quality), 'signals': signals,
              'evidence': {'expected_public_disadvantage': regret, 'threshold': threshold,
                           'evidence_guard': enough, 'shadow_intervene': gate,
                           'gate_changes_delivery': False},
              'historical_digest': review.digest(h), 'current_digest': review.digest(c),
              'boundary': 'Only public histories, visible task options and observer forecasts.'}
    result['reasoning_graph'] = review.dossier(result)
    return result


def score_prediction(probabilities, row, alternatives):
    if row['timed_out']:
        return None
    p = np.array([probabilities[a] for a in alternatives])
    a = alternatives.index(row['choice'])
    chosen = float(p[a])
    return {'nll': -math.log(max(chosen, 1e-300)),
            'brier': float(np.sum((p - np.eye(len(p))[a]) ** 2)),
            'confidence': float(p.max()), 'correct': int(int(p.argmax()) == a)}
