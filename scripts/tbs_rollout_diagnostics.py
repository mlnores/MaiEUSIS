"""Conditional TBS continuation checks, separate from the frozen task runtime.

Branches retain the observed target and multiplier within a block. Future offers,
choices, omissions and gains are newly sampled. Observed future feedback is used
only in the explicitly conditioned comparator, never in a generated branch.
"""
import importlib
import math

import numpy as np

import tbs_feature_ablation as ab

HORIZONS = {1: (1, 2, 4, 8), 5: (1, 2, 4)}


def embed_parameters(model, parameters):
    names = parameters['features']
    allowed = [ab.feature_names(model, v) for v in ('goal_pair', 'goal_previous_gain')]
    ab.require(names in allowed, 'Unsupported feature set')
    ab.require(all(len(parameters[k]) == len(names) for k in ('coefficients', 'means', 'scales')), 'Incomplete parameters')
    ab.require(all(x > 0 for x in parameters['scales']), 'Nonpositive scale')
    full = list(model.feature_names('goal_history_pair'))
    values = dict(zip(names, zip(parameters['coefficients'], parameters['means'], parameters['scales'])))
    return {'features': full, 'intercept': parameters['intercept'],
            'coefficients': [values.get(k, (0., 0., 1.))[0] for k in full],
            'means': [values.get(k, (0., 0., 1.))[1] for k in full],
            'scales': [values.get(k, (0., 0., 1.))[2] for k in full]}


def marginal(model, parameters, event, past):
    return sum(model.probability(model.features('goal_history_pair', event, past, pair), parameters) for pair in model.PAIRS) / len(model.PAIRS)


def branch(model, parameters, observed, start, seed, omission, horizons):
    """Generate one continuation from observed[start], never reading later rows."""
    execution = importlib.import_module('socratic_prototype.tasks.tbs_execution')
    random = importlib.import_module('socratic_prototype.simulation')
    anchor = observed[start]
    ab.require(start == anchor['index'] - 1, 'Nonconsecutive observation sequence')
    ab.require(max(horizons) <= anchor['remaining'], 'A branch cannot cross a block boundary')
    env = execution.Environment('full', seed, random.uniform)
    env.index = anchor['index'] - 1
    env.points = anchor['points_before']
    past = list(observed[:start])
    outcomes, generated = {}, []
    for step in range(1, max(horizons) + 1):
        event = env.evaluation('diagnostic_branch', env.index + 1)
        event.update(target=anchor['target'], multiplier=anchor['multiplier'])
        endpoint_probability = marginal(model, parameters, event, past) if step in horizons else None
        pair = [(o['amount'], o['probability']) for o in event['options']]
        probability = model.probability(model.features('goal_history_pair', event, past, pair), parameters)
        potential_choice = random.select({'safe': 1 - probability, 'risky': probability}, random.uniform(seed, 'choice', event['index']))
        choice = 'NO_RESPONSE' if random.uniform(seed, 'omission', event['index']) < omission else potential_choice
        before = event['points']
        feedback = env.outcome(event, choice)
        row = {**feedback, 'block': event['block'], 'remaining': event['remaining'], 'target': event['target'],
               'multiplier': event['multiplier'], 'points_before': before,
               'choice_eligible': not feedback['timed_out'], 'model_eligible': not feedback['timed_out']}
        past.append(row)
        generated.append(row)
        if step in horizons:
            outcomes[step] = {'risky_probability': endpoint_probability, 'conditional_choice': int(potential_choice == 'risky'),
                              'points_before': before, 'points_after': feedback['points_after']}
    return outcomes, generated


def loss(probability, choice):
    return -math.log(max(1e-12, probability if choice else 1 - probability))


def anchor_diagnostics(model, parameters, observed, start, seeds, omission, horizons):
    replicas = [branch(model, parameters, observed, start, seed, omission, horizons)[0] for seed in seeds]
    rows = []
    for horizon in horizons:
        endpoint = observed[start + horizon - 1]
        probabilities = np.array([r[horizon]['risky_probability'] for r in replicas])
        free = float(probabilities.mean())
        conditioned = marginal(model, parameters, model.evaluation('TBS', endpoint), observed[:start + horizon - 1])
        if horizon == 1:
            ab.require(abs(free - conditioned) < 1e-12, 'One-step conditioned and free forecasts differ')
        points = np.array([r[horizon]['points_before'] for r in replicas])
        low, high = np.quantile(points, [.025, .975])
        eligible = not endpoint['timed_out'] and endpoint.get('choice') in ('safe', 'risky')
        choice = int(endpoint['choice'] == 'risky') if eligible else None
        # A conditioning advantage exists even for a correctly specified model.
        # Calibrate its size with synthetic endpoint choices and a leave-one-out
        # forecast of their risk probability. Endpoint choice is conditional on
        # response; preceding simulated omissions still change branch states.
        loo = (probabilities.sum() - probabilities) / (len(replicas) - 1)
        reference_gaps = [loss(float(q), r[horizon]['conditional_choice']) - loss(float(p), r[horizon]['conditional_choice'])
                          for q, p, r in zip(loo, probabilities, replicas)]
        rows.append({'start_index': observed[start]['index'], 'anchor_position': (observed[start]['index'] - 1) % 8 + 1,
            'horizon': horizon, 'endpoint_index': endpoint['index'], 'eligible_choice': eligible,
            'observed_risky': choice, 'free_risky_probability': free, 'conditioned_risky_probability': conditioned,
            'free_choice_loss': loss(free, choice) if eligible else None,
            'conditioned_choice_loss': loss(conditioned, choice) if eligible else None,
            'free_brier': (free - choice) ** 2 if eligible else None,
            'conditioned_brier': (conditioned - choice) ** 2 if eligible else None,
            'observed_points_before': endpoint['points_before'], 'predicted_points_before': float(points.mean()),
            'points_simulation_95_interval': [float(low), float(high)],
            'points_covered': bool(low <= endpoint['points_before'] <= high),
            'reference_gap_replicates': reference_gaps if eligible else None})
    return rows


def summarize_anchors(rows):
    result = []
    for position, horizons in HORIZONS.items():
        for horizon in horizons:
            subset = [r for r in rows if r['anchor_position'] == position and r['horizon'] == horizon]
            eligible = [r for r in subset if r['eligible_choice']]
            ab.require(subset and eligible, 'No eligible endpoint choices')
            reference = np.mean([r['reference_gap_replicates'] for r in eligible], axis=0)
            free = float(np.mean([r['free_choice_loss'] for r in eligible]))
            conditioned = float(np.mean([r['conditioned_choice_loss'] for r in eligible]))
            expected_gap = float(reference.mean())
            result.append({'anchor_position': position, 'horizon': horizon, 'anchors': len(subset), 'eligible_choices': len(eligible),
                'free_choice_loss': free, 'conditioned_choice_loss': conditioned, 'observed_information_gap': free - conditioned,
                'model_expected_information_gap': expected_gap, 'excess_information_gap': free - conditioned - expected_gap,
                'reference_gap_replicates': reference.tolist(),
                'free_brier': float(np.mean([r['free_brier'] for r in eligible])),
                'conditioned_brier': float(np.mean([r['conditioned_brier'] for r in eligible])),
                'points_mae': float(np.mean([abs(r['observed_points_before'] - r['predicted_points_before']) for r in subset])),
                'points_interval_coverage': float(np.mean([r['points_covered'] for r in subset]))})
    return result
