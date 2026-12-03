"""Private recipient reconsideration: own estimates, shared uptake, decaying focus.

No selector, fitted score target, true task probabilities or outcome-to-come is
accepted here. Focus is a question category, never an action recommendation.
"""
import copy
import math
from collections import Counter, deque
import numpy as np
from socratic_prototype import repeated_socratic as review

MODES = ('legacy', 'own_immediate', 'own_half5', 'own_half20')
HALF_LIFE = {'own_immediate': 0, 'own_half5': 5, 'own_half20': 20}
FOCI = {'MAB': ('evidence_review', 'repetition_review', 'sampling_review'),
        'TBS': ('target_gap_review', 'expected_gain_review', 'pressure_review')}


def centered(values, scale):
    values = np.asarray(values, dtype=float)
    return np.clip((values - values.mean()) / scale, -1., 1.)


def mab_signals(q, counts, previous):
    """H's own learned reward/100 and discounted counts, before this choice.

    Repetition depends on estimated evidence for the previous option; it can
    encourage leaving it. Sampling weighs novelty against estimated regret.
    Fixed scales retain magnitude; no per-vector min/max normalisation.
    """
    q, counts = np.asarray(q, dtype=float), np.asarray(counts, dtype=float)
    if q.shape != (6,) or counts.shape != (6,) or np.any(counts < 0) or not np.all(np.isfinite(q)) or not np.all(np.isfinite(counts)):
        raise ValueError('Six own estimates and nonnegative counts required')
    repetition = np.zeros(6)
    if previous is not None:
        advantage = float(np.clip((q[previous] - np.delete(q, previous).mean()) / 4., -1., 1.))
        repetition[:] = -advantage / 5
        repetition[previous] = advantage
    novelty = 1 / np.sqrt(1 + counts)
    exploration = novelty - np.maximum(0., q.max() - q) / 4.
    return {'evidence_review': centered(q, 4.), 'repetition_review': repetition,
            'sampling_review': centered(exploration, 1.)}


def tbs_signals(event):
    """Recipient arithmetic from visible offers; no future-offer DP or actor fit.

    Target coverage, displayed expected gain, and proximity to the required
    average gain. These are authored heuristics, not an optimal policy.
    """
    options = event['options']
    gap = max(0., event['target'] / event['multiplier'] - event['points'])
    need = gap / max(1, event['remaining'])
    amounts = np.array([o['amount'] for o in options], dtype=float)
    chances = np.array([o['probability'] for o in options], dtype=float)
    coverage = chances * np.minimum(1., amounts / max(1., gap)) if gap > 0 else np.zeros(len(options))
    return {'target_gap_review': centered(coverage, .5),
            'expected_gain_review': centered(chances * amounts, 100.),
            'pressure_review': centered(chances * amounts / (1 + np.abs(amounts - need)), 100.)}


class Reconsideration:
    def __init__(self, mode, task, uptake=.6, strength=.5):
        if mode not in MODES or task not in FOCI or not 0 <= uptake <= 1 or not 0 <= strength <= 1:
            raise ValueError('Invalid response configuration')
        self.mode, self.task, self.uptake, self.strength = mode, task, uptake, strength
        self.last_index, self.weights, self.direction = None, None, 1.

    def receive(self, index, decision, arm, scenario):
        if arm not in review.ARMS or scenario not in review.SCENARIOS:
            raise ValueError('Unknown support condition')
        if decision['index'] != index or decision['task'] != self.task:
            raise ValueError('Question/event mismatch')
        if self.mode == 'legacy':
            return
        # A new question replaces the previous focus; it never adds another
        # unrestricted bias. Ignored sessions cannot create a response trace.
        if scenario == 'ignored' or self.uptake == 0 or self.strength == 0:
            self.last_index, self.weights = None, None
            return
        focus = ('balanced_review' if arm in ('generic', 'focus_ignored') else
                 decision['untargeted_focus'] if arm == 'untargeted' else decision['focus'])
        self.weights = ({f: 1 / len(FOCI[self.task]) for f in FOCI[self.task]} if focus == 'balanced_review' else {focus: 1.})
        if not set(self.weights) <= set(FOCI[self.task]):
            raise ValueError('Invalid recipient review focus')
        self.last_index, self.direction = index, -1. if scenario == 'misdirected' else 1.

    def decay(self, index):
        if self.last_index is None:
            return 0.
        elapsed = index - self.last_index
        if elapsed < 0:
            raise ValueError('Review cannot affect earlier trials')
        half = HALF_LIFE[self.mode]
        return float(elapsed == 0) if half == 0 else 2. ** (-elapsed / half)

    def apply(self, index, baseline, *, q=None, counts=None, previous=None, event=None,
              decision=None, arm=None, scenario=None):
        if self.mode == 'legacy':
            if decision is None:
                return copy.deepcopy(baseline), None
            adjusted = review.response(baseline, decision, arm, scenario, self.uptake, self.strength)
            return adjusted, {'mode': self.mode, 'decay': 1. if scenario != 'ignored' else 0.,
                              'strength': self.strength if scenario != 'ignored' else 0.,
                              'uptake': self.uptake, 'source': 'legacy assistant-public signal',
                              'tv': .5 * sum(abs(adjusted[a] - baseline[a]) for a in baseline)}
        decay = self.decay(index)
        if not decay or self.uptake == 0 or self.strength == 0:
            return copy.deepcopy(baseline), None
        signals = mab_signals(q, counts, previous) if self.task == 'MAB' else tbs_signals(event)
        expected = review.observer.MAB if self.task == 'MAB' else tuple(o['id'] for o in event['options'])
        if tuple(baseline) != tuple(expected):
            raise ValueError('Baseline order must match recipient alternatives')
        signal = sum((weight * signals[focus] for focus, weight in self.weights.items()), np.zeros(len(baseline)))
        # Re-evaluate the current own estimates on every trial. Only focus and
        # strength persist; the recommended action or old evidence never does.
        values = np.array(list(baseline.values()), dtype=float)
        if np.any(values <= 0) or abs(float(values.sum()) - 1.) > 1e-10:
            raise ValueError('Strictly positive normalised baseline required')
        z = np.log(values) + self.direction * self.strength * decay * signal
        reviewed = np.exp(z - z.max()); reviewed /= reviewed.sum()
        values = (1 - self.uptake) * values + self.uptake * reviewed
        adjusted = dict(zip(baseline, map(float, values)))
        return adjusted, {'mode': self.mode, 'last_question_index': self.last_index,
                          'decay': decay, 'strength': self.strength * decay, 'uptake': self.uptake,
                          'focus_weights': dict(self.weights), 'signal': signal.tolist(),
                          'source': 'own learned Q/counts/previous choice' if self.task == 'MAB' else 'visible offer/target arithmetic',
                          'tv': .5 * sum(abs(adjusted[a] - baseline[a]) for a in baseline)}


class ContextForecast:
    """Exact incremental evaluation of the existing TBS contextual observer.

    Same smoothing and floating-point operations as anticipation.forecast;
    avoids repeatedly recounting the historical prefix. No fitting or new model.
    """
    choices = ('safe', 'risky', 'NO_RESPONSE')

    def __init__(self, historical):
        self.long_total, self.long_matched = Counter(), Counter()
        previous = []
        for row in review.observer.rows(historical):
            choice = 'NO_RESPONSE' if row.get('timed_out') else row.get('choice')
            key = review.observer.context('TBS', previous, {**row, 'points': row.get('points_before', 0)})
            if choice in self.choices:
                self.long_total[choice] += 1; self.long_matched[key, choice] += 1
            previous = [row]
        self.recent_total, self.recent_matched = Counter(), Counter()
        self.buffer = deque(); self.n = 0; self.previous = []

    def _probabilities(self, total, matched, key):
        denominator = sum(total.values()) + .5 * len(self.choices)
        prior = {c: (total[c] + .5) / denominator for c in self.choices}
        count = sum(matched[key, c] for c in self.choices)
        return {c: (matched[key, c] + 5 * prior[c]) / (count + 5) for c in self.choices}

    def predict(self, event):
        key = review.observer.context('TBS', self.previous, review.observer.evaluation('TBS', event))
        long = self._probabilities(self.long_total, self.long_matched, key)
        recent = self._probabilities(self.recent_total, self.recent_matched, key)
        weight = min(.75, self.n / (self.n + 32)) if self.n else 0.
        p = {c: (1 - weight) * long[c] + weight * recent[c] for c in self.choices}
        mass = p['safe'] + p['risky']
        return {c: p[c] / mass for c in ('safe', 'risky')}

    def observe(self, feedback):
        row = review.observer.rows([feedback])[0]
        key = review.observer.context('TBS', self.previous, {**row, 'points': row.get('points_before', 0)})
        choice = 'NO_RESPONSE' if row.get('timed_out') else row.get('choice')
        self.buffer.append((key, choice))
        if choice in self.choices:
            self.recent_total[choice] += 1; self.recent_matched[key, choice] += 1
        if len(self.buffer) > 32:
            key_old, choice_old = self.buffer.popleft()
            if choice_old in self.choices:
                self.recent_total[choice_old] -= 1; self.recent_matched[key_old, choice_old] -= 1
        self.previous = [row]; self.n += 1
