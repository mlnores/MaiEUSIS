"""Isolated continuation of the retained MAB actor and public support policy.

No original runtime, fitted coefficient or trial-1..200 rule is modified.
"""
import copy
import math
from statistics import NormalDist

import numpy as np
from scipy.special import expit
import dual_participant_models as models
import proactive_policy as policy
from socratic_prototype.simulation import select, uniform

HORIZON = 500
ORIGINAL_HORIZON = 200
MAXIMUM_PROMPTS = 25


def omission_probability(heads, index):
    a, b = heads
    return expit(a + b * ((min(index, ORIGINAL_HORIZON) - 1) / 199 - .5))


class Participant(models.Participant):
    def __init__(self, specification, seed, session_id):
        super().__init__(specification, 'score_moderate', seed, session_id)
        self.env.total = HORIZON

    def step(self, probabilities=None):
        # Original calculation/order through 200; only omission-time covariate
        # and recording-mask lookup need explicit out-of-calibration rules.
        event = self.evaluation()
        index = event['index']
        probabilities = self.baseline() if probabilities is None else probabilities
        self.state.predict(index)
        missed = uniform(self.seed, 'dynamic-omission', index) < omission_probability(self.spec['heads'], index)
        choice = 'NO_RESPONSE' if missed else select(probabilities, uniform(self.seed, 'dynamic-choice', index))
        rt = None
        # Repeat availability metadata, not human RT values. H has no attention
        # mechanism and this availability cannot alter its choice/learning state.
        if not missed and self.spec['rt_mask'][(index - 1) % ORIGINAL_HORIZON]:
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
        self.episodes.observe(row, models.ARMS)
        self.state.observe(row)
        self.history.append(row)
        self._evaluation = None
        return row


def decide(index, context, event, forecast, estimate, last_prompt, prompt_count):
    candidate = policy.decide('MAB', index, context, event, forecast, estimate, last_prompt, prompt_count)
    if index > ORIGINAL_HORIZON:
        room = prompt_count < MAXIMUM_PROMPTS
        gate = bool(candidate['risk']['wants_intervention'] and candidate['gate']['cooldown_ok'] and room)
        candidate['gate'].update(deliver=gate, budget_ok=room)
        candidate['reason'] = ('Estimated disadvantage and credible alternative; timing limits applied.' if gate else
                               'Withhold: low risk, uncertain evidence or timing limit.')
    return candidate


def run_session(data, cfg, who, repeat, condition, ignored=False):
    personal = policy.CONDITIONS[condition][1]
    seed = f'{cfg["seed"]}:{who}:{repeat}:MAB'
    sid = 'style_' + models.review.digest([who, repeat, 'MAB'])[:20]
    context = policy.PublicContext(data['public'][who]['MAB'])
    value_model = policy.RewardEstimate()
    actor = Participant(data['private'][who]['MAB'], seed, sid)
    observer = models.Predictor(data['observers'][who]['combined_always'], 'combined_always')
    recipient, memory = (policy.Processing('MAB', .5) for _ in range(2))
    cues, trials = [], []
    strength = tv = 0.
    while not actor.env.done:
        event = actor.evaluation()
        index = event['index']
        public_event = models.review.observer.evaluation('MAB', event)
        raw = dict(zip(policy.ARMS, map(float, observer.predict())))
        forecast, _ = memory.apply(index, raw, q=observer.state.q, counts=observer.state.counts,
                                    previous=observer.state.previous, event=public_event)
        candidate = decide(index, context.view(), public_event, forecast, value_model.predict(),
                           cues[-1]['index'] if cues else None, len(cues))
        deliver = condition != 'A' and (candidate['gate']['deliver'] if personal else index % 20 == 0)
        # Private actor state is first read after the public decision is fixed.
        baseline = actor.baseline()
        actual = {'q': actor.state.q, 'counts': actor.state.counts, 'previous': actor.state.previous, 'event': public_event}
        if deliver:
            candidate = copy.deepcopy(candidate)
            candidate['focus'] = candidate['focus'] if personal else 'balanced_review'
            candidate['delivery_basis'] = 'proactive_MAB_risk_gate' if personal else 'common_scheduled_review'
            if not personal:
                candidate['reason'] = ('Review delivered by ' + candidate['delivery_basis'] +
                    '; individual risk estimates are shadow diagnostics, not the delivery warrant.')
            candidate['reasoning_graph'] = models.review.dossier(candidate)
            recipient.receive(candidate, condition, 'ignored' if ignored else 'review')
            memory.receive(candidate, condition, 'review')
            cues.append({'index': index, 'decision': candidate, 'message': policy.message(candidate, condition),
                         'historical_source': who, 'schedule_forced': False,
                         'operative_focus': recipient.focus, 'condition': condition})
        executed, trace = recipient.apply(index, baseline, **actual)
        if trace is not None:
            strength += trace['strength']; tv += trace['tv']
        actor.step(executed)
        row = models.public_row(actor.history[-1])
        trials.append({**row, 'raw_forecast': raw, 'silent_forecast': forecast, 'new_prompt': bool(deliver)})
        observer.observe(row)
        context.observe(row)
        value_model.observe(row)
    indices = [c['index'] for c in cues]
    if condition == 'A':
        assert not indices
    elif not personal:
        assert indices == list(range(20, HORIZON + 1, 20))
    else:
        assert len(indices) <= MAXIMUM_PROMPTS and sum(i <= 200 for i in indices) <= 10
        assert all(b - a >= 10 for a, b in zip(indices, indices[1:]))
    assert len(trials) == HORIZON
    return {'condition': condition, 'trials': trials, 'cues': cues,
            'exposure': {'prompts': len(indices), 'sum_strength': strength, 'sum_tv': tv}}
