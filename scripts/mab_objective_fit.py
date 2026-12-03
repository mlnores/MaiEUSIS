"""H-only choice objective with exact analytic derivatives.

Six policy parameters vary; omission and recorded-RT parameters remain fixed.
Prediction equivalence is checked against the archived actor, not assumed.
"""
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

VERSION = 'mab-objective-fit-1.0'
KEYS = ('alpha_plus_logit', 'alpha_minus_logit', 'log_beta', 'repetition', 'reward_repetition', 'exploration')
OBJECTIVES = ('joint_refit', 'choice_only')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def design(model, history, cutoff):
    """Slice before reading: fitting never accesses held-out rows."""
    rows = model.canonical(history[:cutoff])
    require(len(rows) == cutoff and cutoff >= 1, 'Incomplete fitting prefix')
    features = np.zeros((cutoff, 6, 3))
    counts, previous, reward = np.zeros(6), None, 0.
    actions, update, eligible, rewards, timing, log_rt = [], [], [], [], [], []
    for i, row in enumerate(rows):
        novelty = 1 / np.sqrt(1 + counts)
        features[i, :, 2] = novelty - novelty.mean()
        if previous is not None:
            features[i, previous, 0] = 1.
            features[i, previous, 1] = reward / 2
        valid = not row['timed_out'] and row['choice'] in model.ARMS
        action = model.ARMS.index(row['choice']) if valid else -1
        actions.append(action)
        update.append(valid and row['model_eligible'])
        eligible.append(valid and row['choice_eligible'])
        rewards.append(row['outcome'] / 100)
        available = not row['timed_out'] and row['response_ms'] is not None
        timing.append(available)
        log_rt.append(math.log(row['response_ms'] / 1000) if available else 0.)
        counts *= model.SETTINGS['count_retention']
        if valid and row['choice_eligible']:
            counts[action] += 1
            previous, reward = action, row['outcome'] / 100
        else:
            previous, reward = None, 0.
    return {'features': features, 'actions': np.array(actions), 'updates': np.array(update),
            'eligible': np.array(eligible), 'rewards': np.array(rewards), 'timing': np.array(timing), 'log_rt': np.array(log_rt)}


def evaluate(theta, data, fixed):
    n = len(data['actions'])
    values, derivatives = np.zeros((n, 6)), np.zeros((n, 6, 2))
    q, dq = np.zeros(6), np.zeros((6, 2))
    alpha = expit(theta[:2])
    for i in range(n):
        values[i], derivatives[i] = q, dq
        if data['updates'][i]:
            action = data['actions'][i]
            delta = data['rewards'][i] - q[action]
            key = 0 if delta >= 0 else 1
            dq[action] *= 1 - alpha[key]
            dq[action, key] += alpha[key] * (1 - alpha[key]) * delta
            q[action] += alpha[key] * delta
    beta = math.exp(theta[2])
    logits = beta * values + data['features'] @ theta[3:]
    dlogits = np.empty((n, 6, 6))
    dlogits[:, :, :2] = beta * derivatives
    dlogits[:, :, 2] = beta * values
    dlogits[:, :, 3:] = data['features']
    logp = logits - logsumexp(logits, axis=1)[:, None]
    p = np.exp(logp)
    dlogp = dlogits - (p[:, :, None] * dlogits).sum(axis=1)[:, None, :]
    indices = np.flatnonzero(data['eligible'])
    chosen = data['actions'][indices]
    choice_nll = -float(logp[indices, chosen].sum())
    choice_gradient = -dlogp[indices, chosen].sum(axis=0)
    entropy = -(p * logp).sum(axis=1) / math.log(6)
    dentropy = -(p[:, :, None] * dlogp * (logp + 1)[:, :, None]).sum(axis=1) / math.log(6)
    mu = fixed['rt_location'] + fixed['rt_conflict'] * (entropy - .5)
    sigma = math.exp(fixed['log_rt_scale'])
    rt_indices = np.flatnonzero(data['timing'])
    x = data['log_rt'][rt_indices]
    residual = mu[rt_indices] - x
    rt_nll = float((x + math.log(sigma) + .5 * math.log(2 * math.pi) + .5 * (residual / sigma) ** 2).sum())
    rt_gradient = (residual[:, None] / sigma ** 2 * fixed['rt_conflict'] * dentropy[rt_indices]).sum(axis=0)
    return {'choice_nll': choice_nll, 'rt_nll': rt_nll, 'choice_gradient': choice_gradient,
            'rt_gradient': rt_gradient, 'probabilities': p}


def objective(theta, data, fixed, prior_mean, prior_scales, rt_weight):
    result = evaluate(theta, data, fixed)
    difference = (theta - prior_mean) / prior_scales
    return (result['choice_nll'] + rt_weight * result['rt_nll'] + .5 * float(difference @ difference),
            result['choice_gradient'] + rt_weight * result['rt_gradient'] + difference / prior_scales)


def check_reference(model, history, parameters, population, cutoff):
    data = design(model, history, cutoff)
    theta = np.array([parameters[k] for k in KEYS])
    custom = evaluate(theta, data, parameters)
    reference = model.likelihood(history[:cutoff], 'H', parameters, population, gradient=True, trace=True)
    expected = np.array([[r['choices'][a] for a in model.ARMS] for r in reference['predictions']])
    error = float(np.max(np.abs(custom['probabilities'] - expected)))
    require(error < 1e-12, 'H prediction projection differs from frozen runtime')
    for key in ('choice_nll', 'rt_nll'):
        require(abs(custom[key] - reference['components'][key]) < 1e-8, 'H component likelihood differs: ' + key)
    positions = [list(model.names('H')).index(k) for k in KEYS]
    gradient_error = float(np.max(np.abs(custom['choice_gradient'] + custom['rt_gradient'] - reference['gradient'][positions])))
    require(gradient_error < 1e-7, 'H joint gradient differs from frozen runtime')
    return {'maximum_probability_error': error, 'maximum_gradient_error': gradient_error}


def fit(model, history, source_fit, who, mode, cutoff, seed, starts=3, maxiter=500):
    require(mode in OBJECTIVES, 'Unknown objective')
    parameters = source_fit['actors'][who]['parameters']
    prior = source_fit['prior']
    data = design(model, history, cutoff)
    initial = np.array([parameters[k] for k in KEYS])
    means = np.array([prior[k] for k in KEYS])
    scales = np.array([model.PRIOR_SCALES[k] for k in KEYS])
    bounds = [model.BOUNDS[k] for k in KEYS]
    random = np.random.default_rng(seed)
    candidates = [initial, means]
    candidates.extend(np.clip(means + random.normal(0, .35, len(KEYS)),
        [b[0] for b in bounds], [b[1] for b in bounds]) for _ in range(max(0, starts - 2)))
    candidates = candidates[:starts]
    rt_weight = float(mode == 'joint_refit')
    arguments = (data, parameters, means, scales, rt_weight)
    results = [minimize(objective, x, args=arguments, jac=True, method='L-BFGS-B', bounds=bounds,
        options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-7, 'maxls': 40}) for x in candidates]
    converged = [r for r in results if r.success and math.isfinite(r.fun)]
    require(bool(converged), 'No converged H objective fit: ' + who + ' ' + mode)
    best = min(converged, key=lambda r: r.fun)
    final_value, gradient = objective(best.x, *arguments)
    require(abs(final_value - best.fun) < 1e-9, 'Saved objective recomputation failed')
    initial_value = objective(initial, *arguments)[0]
    require(final_value <= initial_value + 1e-7, 'Refit is worse than its source initialization')
    fitted = {**parameters, **dict(zip(KEYS, map(float, best.x)))}
    require(all(fitted[k] == parameters[k] for k in parameters if k not in KEYS), 'Nuisance parameters changed')
    consistency = check_reference(model, history, fitted, source_fit['population'], cutoff)
    projected = gradient.copy()
    for i, (lo, hi) in enumerate(bounds):
        if best.x[i] <= lo + 1e-7 and gradient[i] > 0 or best.x[i] >= hi - 1e-7 and gradient[i] < 0:
            projected[i] = 0.
    return {'parameters': fitted, 'objective': mode, 'cutoff': cutoff, 'converged': True,
        'converged_starts': len(converged), 'optimizer_messages': [str(r.message) for r in results],
        'iterations': int(best.nit), 'penalized_objective': final_value, 'source_point_objective': initial_value,
        'projected_gradient_max': float(np.max(np.abs(projected))), 'reference_consistency': consistency,
        'boundary_parameters': [key for key, value, (lo, hi) in zip(KEYS, best.x, bounds) if min(value - lo, hi - value) < 1e-4 * (hi - lo)],
        'condition': 'Same six policy parameters, fixed source joint prior/scales and fixed source omission/RT nuisance parameters.'}
