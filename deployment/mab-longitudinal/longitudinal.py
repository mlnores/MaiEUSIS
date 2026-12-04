"""Longitudinal closed-loop support and matched fixed-trajectory forecast audit."""
import copy
import math

import numpy as np
import extended_models as base
from calibration import Calibration, features

models, policy = base.models, base.policy
ARMS = models.ARMS


def vector(p):
    return np.array([p[a] for a in ARMS])


def design(observer, offset):
    return features(vector(offset), q=observer.state.q, counts=observer.state.counts,
                    previous=observer.state.previous, previous_reward=observer.state.previous_reward)


def scores(predictions):
    if not predictions:
        return {'n': 0, 'nll': None, 'brier': None, 'accuracy': None}
    p = np.array([r[0] for r in predictions])
    a = np.array([r[1] for r in predictions])
    return {'n': len(a), 'nll': float(-np.log(p[np.arange(len(a)), a]).mean()),
            'brier': float(np.sum((p - np.eye(6)[a]) ** 2, axis=1).mean()),
            'accuracy': float((p.argmax(axis=1) == a).mean())}


def source_scores(session):
    pairs = [(vector(row['silent_forecast']), ARMS.index(row['choice'])) for row in session['trials']
             if not row['new_prompt'] and not row['timed_out']]
    return scores(pairs)


def run_session(data, cfg, who, repeat, condition, calibration):
    start = calibration.begin(repeat)
    personal = policy.CONDITIONS[condition][1]
    seed = f'{cfg["seed"]}:{who}:{repeat}:MAB'
    sid = 'style_' + models.review.digest([who, repeat, 'MAB'])[:20]
    # All task/observer/advice states restart; only calibration is supplied.
    context = policy.PublicContext(data['public'][who]['MAB'])
    values = policy.RewardEstimate()
    actor = base.Participant(data['private'][who]['MAB'], seed, sid)
    observer = models.Predictor(data['observers'][who]['combined_always'], 'combined_always')
    recipient, memory = (policy.Processing('MAB', .5) for _ in range(2))
    if observer.index != 0 or observer.state.previous is not None or memory.last is not None:
        raise ValueError('Task-specific state was not reset')
    cues, trials, uncalibrated, calibrated = [], [], [], []
    strength = tv = 0.
    while not actor.env.done:
        event = actor.evaluation()
        index = event['index']
        public_event = models.review.observer.evaluation('MAB', event)
        raw = dict(zip(ARMS, map(float, observer.predict())))
        offset, _ = memory.apply(index, raw, q=observer.state.q, counts=observer.state.counts,
                                previous=observer.state.previous, event=public_event)
        x = design(observer, offset)
        forecast = dict(zip(ARMS, map(float, calibration.predict(vector(offset), x))))
        candidate = base.decide(index, context.view(), public_event, forecast, values.predict(),
                                cues[-1]['index'] if cues else None, len(cues))
        deliver = condition != 'A' and (candidate['gate']['deliver'] if personal else index % 20 == 0)
        # Current private execution is downstream of the sealed public decision.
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
            recipient.receive(candidate, condition, 'review')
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
        calibration.observe(row, vector(offset), x, deliver)
        if not deliver and not row['timed_out']:
            target = ARMS.index(row['choice'])
            uncalibrated.append((vector(offset), target))
            calibrated.append((vector(forecast), target))
        observer.observe(row)
        context.observe(row)
        values.observe(row)
    if calibration.snapshot()['coefficients'] != start['coefficients']:
        raise ValueError('Calibration changed during a session')
    fit = calibration.end()
    indices = [c['index'] for c in cues]
    if condition == 'A':
        assert not indices
    elif not personal:
        assert indices == list(range(20, 501, 20))
    else:
        assert len(indices) <= 25 and sum(i <= 200 for i in indices) <= 10
        assert all(b - a >= 10 for a, b in zip(indices, indices[1:]))
    return {'condition': condition, 'trials': trials, 'cues': cues,
            'exposure': {'prompts': len(indices), 'sum_strength': strength, 'sum_tv': tv},
            'calibration': fit, 'prediction': {'uncalibrated_same_path': scores(uncalibrated),
                                            'calibrated_same_path': scores(calibrated)}}


def shadow_session(specification, session, repeat, calibration):
    """Forecast identical saved choices with/without accumulated calibration.

    No new action, gate, prompt or environment outcome is executed here.
    """
    calibration.begin(repeat)
    observer = models.Predictor(specification, 'combined_always')
    before, after = [], []
    forecasts = []
    for row in session['trials']:
        raw = vector(row['raw_forecast'])
        actual_raw = observer.predict()
        if not np.array_equal(raw, actual_raw):
            raise ValueError('Saved observer state/forecast mismatch in fixed-path replay')
        offset = row['silent_forecast']
        x = design(observer, offset)
        calibrated = calibration.predict(vector(offset), x)
        forecasts.append(calibrated.tolist())
        calibration.observe(row, vector(offset), x, row['new_prompt'])
        if not row['new_prompt'] and not row['timed_out']:
            target = ARMS.index(row['choice'])
            before.append((vector(offset), target)); after.append((calibrated, target))
        observer.observe(row)
    return {'baseline': scores(before), 'persistent': scores(after), 'calibration': calibration.end(),
            'forecasts_sha256': models.review.digest(forecasts)}
