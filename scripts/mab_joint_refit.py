"""All-ten-parameter H joint fitting for cohort-level refit calibration.

Same likelihood, bounds, priors, starts and optimizer budget as fidelity v2.
Vectorized emissions reuse the independently verified six-policy derivatives;
omission and all recorded-RT nuisance parameters are estimated here as well.
"""
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import mab_objective_fit as policy

VERSION = 'mab-full-joint-refit-1.0'


def design(model, history, cutoff):
    data = policy.design(model, history, cutoff)
    data['missed'] = np.array([r['timed_out'] for r in model.canonical(history[:cutoff])])
    return data


def evaluate(model, theta, data):
    keys = model.names('H')
    parameters = dict(zip(keys, theta))
    positions = [keys.index(k) for k in policy.KEYS]
    result = policy.evaluate(theta[positions], data, parameters)
    n, misses = len(data['missed']), int(data['missed'].sum())
    omission = parameters['omission_logit']
    omission_nll = float(misses * np.logaddexp(0, -omission) + (n - misses) * np.logaddexp(0, omission))
    gradient = np.zeros(len(keys))
    gradient[positions] = result['choice_gradient'] + result['rt_gradient']
    gradient[keys.index('omission_logit')] = n * expit(omission) - misses
    p = result['probabilities']
    entropy = -(p * np.log(p)).sum(axis=1) / math.log(6)
    valid = data['timing']
    x = data['log_rt'][valid]
    offset = entropy[valid] - .5
    residual = parameters['rt_location'] + parameters['rt_conflict'] * offset - x
    sigma = math.exp(parameters['log_rt_scale'])
    gradient[keys.index('rt_location')] = float(residual.sum() / sigma ** 2)
    gradient[keys.index('log_rt_scale')] = float((1 - (residual / sigma) ** 2).sum())
    gradient[keys.index('rt_conflict')] = float((residual * offset).sum() / sigma ** 2)
    components = {'choice_nll': result['choice_nll'], 'rt_nll': result['rt_nll'], 'omission_nll': omission_nll}
    return {'joint_nll': sum(components.values()), 'gradient': gradient, 'components': components,
            'probabilities': p}


def objective(theta, model, data, means, scales):
    result = evaluate(model, theta, data)
    error = (theta - means) / scales
    return result['joint_nll'] + .5 * float(error @ error), result['gradient'] + error / scales


def check_reference(model, history, parameters, population, cutoff):
    data = design(model, history, cutoff)
    keys = model.names('H')
    custom = evaluate(model, np.array([parameters[k] for k in keys]), data)
    reference = model.likelihood(history[:cutoff], 'H', parameters, population, gradient=True, trace=True)
    expected = np.array([[r['choices'][a] for a in model.ARMS] for r in reference['predictions']])
    p_error = float(np.max(np.abs(custom['probabilities'] - expected)))
    g_error = float(np.max(np.abs(custom['gradient'] - reference['gradient'][:len(keys)])))
    policy.require(p_error < 1e-12 and g_error < 1e-7, 'Full H probability/gradient projection differs')
    for key in custom['components']:
        policy.require(abs(custom['components'][key] - reference['components'][key]) < 1e-8, 'Full H likelihood differs: ' + key)
    return {'maximum_probability_error': p_error, 'maximum_gradient_error': g_error}


def fit(model, history, prior, population, seed, starts=3, maxiter=500, initial=None, check=True):
    keys = model.names('H')
    data = design(model, history, len(history))
    means = np.array([prior[k] for k in keys])
    scales = np.array([model.PRIOR_SCALES[k] for k in keys])
    bounds = [model.BOUNDS[k] for k in keys]
    random = np.random.default_rng(seed)
    candidates = [means if initial is None else np.array([initial[k] for k in keys])]
    candidates.extend(np.clip(means + random.normal(0, .35, len(keys)),
        [b[0] for b in bounds], [b[1] for b in bounds]) for _ in range(starts - 1))
    results = [minimize(objective, start, args=(model, data, means, scales), jac=True, method='L-BFGS-B', bounds=bounds,
        options={'maxiter': maxiter, 'ftol': 1e-10, 'gtol': 1e-5, 'maxls': 30}) for start in candidates]
    converged = [r for r in results if r.success and math.isfinite(r.fun)]
    rescued = False
    if not converged:
        # Numerical rescue is triggered by optimizer failure only, never by a
        # test statistic. No participant or synthetic cohort is discarded.
        rescued = True
        results.extend(minimize(objective, start, args=(model, data, means, scales), jac=True, method='L-BFGS-B', bounds=bounds,
            options={'maxiter': 4 * maxiter, 'ftol': 1e-10, 'gtol': 1e-5, 'maxls': 60}) for start in candidates)
        converged = [r for r in results if r.success and math.isfinite(r.fun)]
    policy.require(bool(converged), 'No converged full H fit: ' + str([str(r.message) for r in results]))
    best = min(converged, key=lambda r: r.fun)
    parameters = dict(zip(keys, map(float, best.x)))
    value, gradient = objective(best.x, model, data, means, scales)
    policy.require(abs(value - best.fun) < 1e-9, 'Saved full H objective differs')
    likelihood = evaluate(model, best.x, data)
    projected = gradient.copy()
    for i, (lo, hi) in enumerate(bounds):
        if best.x[i] <= lo + 1e-7 and gradient[i] > 0 or best.x[i] >= hi - 1e-7 and gradient[i] < 0:
            projected[i] = 0.
    result = {'parameters': parameters, 'converged': True, 'objective': value, 'joint_nll': likelihood['joint_nll'],
        'components': likelihood['components'], 'iterations': int(best.nit), 'converged_starts': len(converged), 'numerical_rescue': rescued,
        'optimizer_messages': [str(r.message) for r in results], 'projected_gradient_max': float(np.max(np.abs(projected))),
        'boundary_parameters': [k for k, x, (lo, hi) in zip(keys, best.x, bounds) if min(x-lo, hi-x) < 1e-4*(hi-lo)]}
    if check:
        result['reference_check'] = check_reference(model, history, parameters, population, len(history))
    return result


def cohort_fit(model, histories, identities, mode, seed_for, rounds=2, starts=3, maxiter=500, cutoff=150, first_round=None):
    policy.require(mode in ('pooled', 'fixed_base'), 'Unknown pooling procedure')
    # Slice before even the population initialization reads observations.
    training = {who: model.canonical(histories[who][:cutoff]) for who in identities}
    base = model.default_prior([training[who] for who in identities])
    prior = dict(base)
    population = dict(model.GLOBAL_DEFAULT)
    previous, trace = {}, []
    for iteration in range(rounds + 1):
        fits = first_round if iteration == 0 and first_round is not None else {
            who: fit(model, training[who], prior, population, seed_for(who), starts, maxiter,
                initial=previous[who]['parameters'] if who in previous else None) for who in identities}
        policy.require(set(fits) == set(identities), 'Incomplete cohort fitting round')
        trace.append({'iteration': iteration, 'prior': dict(prior), 'fits': fits})
        if iteration < rounds:
            prior = model.pooled_prior([fits[who]['parameters'] for who in identities], base, 'H') if mode == 'pooled' else dict(base)
        previous = fits
    return {'mode': mode, 'base_prior': base, 'final_prior': prior, 'population': population,
            'trace': trace, 'actors': previous, 'cutoff': cutoff,
            'scope': 'All ten H parameters refitted, including omission and recorded-RT nuisance parameters.'}
