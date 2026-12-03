"""Fixed-actor MAB diagnostics; no changes to the archived task/actor runtime.

The task's two colour-wide probability swaps form an exact four-state HMM.
Filtering uses chosen-arm feedback only, never reconstructed future reversals.
"""
import copy
import hashlib
import json
import math
from statistics import NormalDist, mean

import numpy as np

VERSION = 'mab-discrepancy-diagnostics-1.0'
ARMS = ('blue1', 'blue2', 'blue3', 'red1', 'red2', 'red3')
INITIAL = np.array([[.7, .2, .1], [.5, .3, .2], [.34, .33, .33],
                    [.5, .3, .2], [.34, .33, .33], [.7, .2, .1]])
STATES = ((0, 0), (0, 1), (1, 0), (1, 1))
HAZARDS = (1 / 16, 1 / 4)
ANCHORS = {151: (1, 5, 10, 25, 50), 161: (1, 5, 10, 25), 176: (1, 5, 10, 25)}
WINDOWS = tuple((i, i + 24) for i in range(1, 201, 25))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def transition(index):
    require(1 <= index <= 200, 'Invalid task index')
    if index <= 50:
        return np.eye(4)
    return np.array([[np.prod([h if a != b else 1 - h for a, b, h in zip(s, t, HAZARDS)])
                      for t in STATES] for s in STATES])


EMISSIONS = np.array([[p[[1, 0, 2]] if state[int(i >= 3)] else p
                      for i, p in enumerate(INITIAL)] for state in STATES])
REWARDS = np.array([[100, 0, -100]] * 3 + [[200, 0, -200]] * 3)


class EnvironmentBelief:
    """Exact past-only filtering, conditional on the supplied task version/law."""
    def __init__(self):
        self.posterior = np.array([1., 0., 0., 0.])
        self.index = 0

    def predict(self, index):
        require(index == self.index + 1, 'Only next-prefix environment predictions are supported')
        return self.posterior @ transition(index)

    def observe(self, row):
        prior = self.predict(row['index'])
        if row['timed_out']:
            require(row['outcome'] == -200, 'Invalid timeout penalty')
            posterior, probability, expected, variance = prior, 1., -200., 0.
        else:
            arm = ARMS.index(row['choice'])
            values = REWARDS[arm]
            indices = np.flatnonzero(values == row['outcome'])
            require(len(indices) == 1, 'Invalid chosen-arm outcome')
            distribution = prior @ EMISSIONS[:, arm]
            probability = float(distribution[indices[0]])
            require(probability > 0, 'Feedback impossible under the declared task law')
            expected = float(distribution @ values)
            variance = float(distribution @ (values ** 2) - expected ** 2)
            posterior = prior * EMISSIONS[:, arm, indices[0]] / probability
        self.posterior, self.index = posterior, row['index']
        return {'index': self.index, 'state_prior': prior.tolist(), 'state_posterior': posterior.tolist(),
                'chosen_expected_reward': expected, 'chosen_reward_variance': max(0., variance),
                'observed_reward_probability': probability, 'reward_residual': float(row['outcome'] - expected)}


def arm_values(prior):
    return np.sum(np.tensordot(np.asarray(prior), EMISSIONS, axes=(0, 0)) * REWARDS, axis=1)


def local_audit(model, history, variant, fit, role):
    rows = model.canonical(history)
    parameters, population = fit['actors'], fit['population']
    state = model.Filter(variant, parameters, population)
    environment = EnvironmentBelief()
    records = []
    for row in rows:
        pred = state.predict(row['index'])
        prior = environment.predict(row['index'])
        values = arm_values(prior)
        response = pred['prior'] * (1 - pred['omissions'])
        joint_choices = np.sum(response[:, None] * pred['choices'], axis=0)
        policy_value = float(joint_choices @ values - 200 * pred['omission_probability'])
        reward = environment.observe(row)
        eligible = not row['timed_out'] and row['choice_eligible']
        probabilities = pred['conditional_choices']
        target = ARMS.index(row['choice']) if eligible else None
        loss = -math.log(max(1e-12, float(probabilities[target]))) if eligible else None
        brier = float(np.sum((probabilities - np.eye(6)[target]) ** 2)) if eligible else None
        choice_residual = reward['chosen_expected_reward'] - policy_value
        require(abs(row['outcome'] - policy_value - reward['reward_residual'] - choice_residual) < 1e-9,
                'Reward decomposition failed')
        records.append({**reward, 'role': role, 'choice': row['choice'], 'timed_out': row['timed_out'],
            'observed_reward': row['outcome'], 'policy_expected_reward': policy_value,
            'choice_value_residual': choice_residual, 'choice_probabilities': probabilities.tolist(),
            'omission_probability': pred['omission_probability'], 'choice_loss': loss, 'brier': brier})
        state.observe(row)
    return records


def window_metrics(history, first, last):
    selected = [r for r in history if first <= r['index'] <= last]
    require(len(selected) == last - first + 1, 'Incomplete analysis window')
    valid = [r for r in selected if not r['timed_out']]
    pairs = [(a, b) for a, b in zip(selected, selected[1:]) if not a['timed_out'] and not b['timed_out']]
    gains = [(a, b) for a, b in pairs if a['outcome'] > 0]
    return {'score': float(sum(r['outcome'] for r in selected)),
        'omission_rate': 1 - len(valid) / len(selected),
        'switch_rate': mean(a['choice'] != b['choice'] for a, b in pairs) if pairs else None,
        'post_gain_stay': mean(a['choice'] == b['choice'] for a, b in gains) if gains else None,
        'red_rate': mean(r['choice'].startswith('red') for r in valid) if valid else None}


def prefix_state(model, history, variant, parameters, population, start):
    require(1 <= start <= 200 and len(history) >= start - 1, 'Incomplete prefix')
    # Project the prefix BEFORE canonicalization. No future row is read here.
    prefix = model.canonical(history[:start - 1])
    actor = model.Filter(variant, parameters, population)
    environment = EnvironmentBelief()
    for row in prefix:
        actor.observe(row)
        environment.observe(row)
    return actor, environment.predict(start), digest(prefix)


def mixture(probabilities, response_weights):
    p, w = np.asarray(probabilities), np.asarray(response_weights)
    require(p.ndim == 2 and p.shape[1] == 6 and np.all(w > 0), 'Invalid response mixture')
    return (p * w[:, None]).sum(axis=0) / w.sum()


def branch(model, base, environment_prior, start, seed, horizons, missing_rt_rate):
    """One conditional continuation, with no historical suffix argument."""
    from socratic_prototype.simulation import uniform, select
    require(base.index == start - 1 and max(horizons) <= 201 - start, 'Invalid branch anchor/horizon')
    require(0 <= missing_rt_rate <= 1, 'Invalid training-only timing missingness')
    state = copy.deepcopy(base)
    environment = select(dict(enumerate(environment_prior)), uniform(seed, 'environment-initial', start))
    attention = 0
    score, records, endpoints = 0., [], {}
    for step in range(1, max(horizons) + 1):
        index = start + step - 1
        if step > 1 and index > 50:
            blue, red = STATES[environment]
            blue ^= uniform(seed, 'jump', index, 'blue') < HAZARDS[0]
            red ^= uniform(seed, 'jump', index, 'red') < HAZARDS[1]
            environment = 2 * int(blue) + int(red)
        pred = state.predict(index)
        if 'O' in state.active:
            if step == 1:
                attention = int(uniform(seed, 'dynamic-attention-initial', index) < pred['prior'][1])
            else:
                onset, recovery, _, _ = state.transition(index)
                attention = int(uniform(seed, 'dynamic-attention-transition', index) < (onset if attention == 0 else 1 - recovery))
        missed = uniform(seed, 'dynamic-omission', index) < pred['omissions'][attention]
        choice = select(dict(zip(ARMS, pred['choices'][attention])), uniform(seed, 'dynamic-choice', index))
        response_ms = None
        if missed:
            choice, gain = 'NO_RESPONSE', -200.
        else:
            arm = ARMS.index(choice)
            u = uniform(seed, 'outcome', index, choice)
            probabilities = EMISSIONS[environment, arm]
            gain = float(REWARDS[arm, 0 if u < probabilities[0] else 1 if u < probabilities[0] + probabilities[1] else 2])
            if uniform(seed, 'rt-missingness', index) >= missing_rt_rate:
                u_rt = min(1 - 1e-12, max(1e-12, uniform(seed, 'dynamic-recorded-rt', index)))
                response_ms = 1000 * math.exp(pred['rt_locations'][attention] + pred['rt_scale'] * NormalDist().inv_cdf(u_rt))
        score += gain
        if step in horizons:
            endpoints[step] = {'choice_probabilities': pred['conditional_choices'].tolist(),
                'response_probability': 1 - pred['omission_probability'],
                'realized_choice': None if missed else ARMS.index(choice), 'score_delta': score}
        row = {'index': index, 'choice': choice, 'timed_out': bool(missed), 'response_ms': response_ms,
               'choice_eligible': not missed, 'model_eligible': not missed, 'outcome': gain}
        state.observe(row)
        records.append(row)
    return {'endpoints': endpoints, 'trajectory_sha256': digest(records), 'trials': len(records)}


def anchor_audit(model, history, variant, parameters, population, start, seeds, horizons, missing_rt_rate):
    require(len(seeds) >= 4, 'At least four continuations are required')
    base, prior, prefix_hash = prefix_state(model, history, variant, parameters, population, start)
    branches = [branch(model, base, prior, start, seed, horizons, missing_rt_rate) for seed in seeds]
    conditioned = copy.deepcopy(base)
    conditioned_predictions = {}
    # Actual suffixes enter ONLY this labelled feedback-conditioned comparator.
    for row in model.canonical(history[:start + max(horizons) - 1])[start - 1:]:
        horizon = row['index'] - start + 1
        if horizon in horizons:
            conditioned_predictions[horizon] = conditioned.predict(row['index'])['conditional_choices'].copy()
        conditioned.observe(row)
    output = []
    for horizon in horizons:
        replicas = [b['endpoints'][horizon] for b in branches]
        probabilities = np.array([r['choice_probabilities'] for r in replicas])
        weights = np.array([r['response_probability'] for r in replicas])
        free = mixture(probabilities, weights)
        cond = conditioned_predictions[horizon]
        if horizon == 1:
            require(np.max(np.abs(free - cond)) < 1e-12, 'One-step free/conditioned forecasts differ')
        loo = ((probabilities * weights[:, None]).sum(axis=0)[None, :] - probabilities * weights[:, None]) / (weights.sum() - weights)[:, None]
        reference = [None if r['realized_choice'] is None else
            math.log(max(1e-12, probabilities[i, r['realized_choice']])) - math.log(max(1e-12, loo[i, r['realized_choice']]))
            for i, r in enumerate(replicas)]
        endpoint = history[start + horizon - 2]
        eligible = not endpoint['timed_out'] and endpoint['choice_eligible']
        choice = ARMS.index(endpoint['choice']) if eligible else None
        deltas = np.array([r['score_delta'] for r in replicas])
        observed_delta = float(sum(r['outcome'] for r in history[start - 1:start + horizon - 1]))
        low, high = np.quantile(deltas, [.025, .975])
        output.append({'start_index': start, 'horizon': horizon, 'endpoint_index': start + horizon - 1,
            'prefix_sha256': prefix_hash, 'environment_prior': prior.tolist(), 'eligible_choice': bool(eligible),
            'observed_choice': choice, 'free_probabilities': free.tolist(), 'conditioned_probabilities': cond.tolist(),
            'free_choice_loss': -math.log(max(1e-12, free[choice])) if eligible else None,
            'conditioned_choice_loss': -math.log(max(1e-12, cond[choice])) if eligible else None,
            'free_brier': float(np.sum((free - np.eye(6)[choice]) ** 2)) if eligible else None,
            'conditioned_brier': float(np.sum((cond - np.eye(6)[choice]) ** 2)) if eligible else None,
            'model_expected_information_gap': mean(x for x in reference if x is not None),
            'reference_gap_replicates': reference,
            'observed_score_delta': observed_delta, 'predicted_score_delta': float(deltas.mean()),
            'score_interval': [float(low), float(high)], 'score_covered': bool(low <= observed_delta <= high),
            'endpoint_replicates': replicas})
    return {'start_index': start, 'prefix_sha256': prefix_hash, 'environment_prior': prior.tolist(), 'diagnostics': output,
        'branch_trajectory_hashes': [b['trajectory_sha256'] for b in branches],
        'generated_trials': sum(b['trials'] for b in branches)}
