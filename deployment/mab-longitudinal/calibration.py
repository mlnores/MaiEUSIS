"""Public-only residual choice calibration retained across completed sessions."""
import copy
import hashlib
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

ARMS = ('blue1', 'blue2', 'blue3', 'red1', 'red2', 'red3')
NAMES = (*('bias_' + a for a in ARMS), 'value', 'repetition',
         'reward_repetition', 'exploration', 'confidence')
PRIOR_SD = np.array([.75] * 6 + [.5] * 5)
BOUNDS = [(-3., 3.)] * 6 + [(-1.5, 1.5)] * 4 + [(-3., 3.)]
SETTINGS = {'names': list(NAMES), 'prior_sd': PRIOR_SD.tolist(), 'bounds': [list(b) for b in BOUNDS],
            'update': 'between completed sessions only', 'fit': 'all past silent response trials; no forgetting',
            'maxiter': 500, 'rescue_maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-6}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def features(probabilities, *, q, counts, previous, previous_reward):
    """Only current public-observer estimates and a no-new-advice forecast.

    Q is in reward/100 units; previous_reward is the previous observed reward/100.
    No participant parameters, anchor, profile, true task state or future input.
    """
    p = np.asarray(probabilities, dtype=float)
    q, counts = np.asarray(q, dtype=float), np.asarray(counts, dtype=float)
    if p.shape != (6,) or q.shape != (6,) or counts.shape != (6,):
        raise ValueError('Six public probabilities, estimates and counts required')
    if np.any(p <= 0) or not np.isfinite(p).all() or abs(p.sum() - 1.) > 1e-9:
        raise ValueError('Strictly positive normalised public forecast required')
    if not np.isfinite(q).all() or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError('Finite public estimates and nonnegative counts required')
    repeat = np.zeros(6) if previous is None else np.eye(6)[previous]
    x = np.column_stack((np.eye(6), q / 2., repeat,
                         repeat * previous_reward / 2., 1 / np.sqrt(1 + counts), np.log(p) / 4.))
    # All columns are centred over actions; the ridge identifies the six biases.
    return x - x.mean(axis=0)


def objective(theta, x, offsets, targets):
    z = offsets + x @ theta
    lp = z - logsumexp(z, axis=1)[:, None]
    error = np.exp(lp)
    error[np.arange(len(targets)), targets] -= 1.
    value = -float(lp[np.arange(len(targets)), targets].sum()) + .5 * float(np.sum((theta / PRIOR_SD) ** 2))
    gradient = np.einsum('na,nak->k', error, x) + theta / PRIOR_SD ** 2
    return value, gradient


class Calibration:
    """One independent person × condition × evaluation chain.

    Pending public records do not change prediction coefficients. Only end()
    fits the next session's calibration. Session-start state is independently
    created by the task runner, never stored here.
    """
    def __init__(self):
        self.theta = np.zeros(len(NAMES))
        self.completed = 0
        self.active = False
        self.samples = []
        self.fit_record = None

    def snapshot(self):
        return {'completed_sessions': self.completed, 'training_responses': len(self.samples),
                'coefficients': self.theta.tolist(), 'fit': copy.deepcopy(self.fit_record)}

    def begin(self, session):
        if self.active or session != self.completed:
            raise ValueError('Only the next chronological session may start')
        self.active = True
        self.index = 0
        self.pending = []
        self.start = self.snapshot()
        return copy.deepcopy(self.start)

    def predict(self, probabilities, x):
        if not self.active:
            raise ValueError('Begin a session before predicting')
        p = np.asarray(probabilities, dtype=float)
        # Exact identity, including floating point, in the first session.
        if not np.any(self.theta):
            return p.copy()
        z = np.log(p) + x @ self.theta
        return np.exp(z - logsumexp(z))

    def observe(self, row, probabilities, x, delivered):
        if not self.active or row['index'] != self.index + 1:
            raise ValueError('Chronological current public feedback required')
        self.index += 1
        if not delivered and not row['timed_out'] and row['choice'] in ARMS:
            self.pending.append((np.asarray(x).copy(), np.log(probabilities).copy(), ARMS.index(row['choice'])))

    def end(self):
        if not self.active or self.index != 500:
            raise ValueError('Complete the full session before updating calibration')
        self.samples.extend(self.pending)
        if self.samples:
            x = np.array([s[0] for s in self.samples])
            offsets = np.array([s[1] for s in self.samples])
            targets = np.array([s[2] for s in self.samples])
            def fit(budget):
                return minimize(objective, self.theta, args=(x, offsets, targets), jac=True,
                                method='L-BFGS-B', bounds=BOUNDS,
                                options={'maxiter': budget, 'ftol': SETTINGS['ftol'], 'gtol': SETTINGS['gtol'], 'maxls': 50})
            result = fit(SETTINGS['maxiter'])
            rescued = not result.success
            if rescued:
                result = fit(SETTINGS['rescue_maxiter'])
            if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
                raise ValueError('Calibration did not converge: ' + str(result.message))
            self.theta = result.x.copy()
            value, gradient = objective(self.theta, x, offsets, targets)
            projected = gradient.copy()
            for i, (lo, hi) in enumerate(BOUNDS):
                if self.theta[i] <= lo + 1e-9 and gradient[i] > 0 or self.theta[i] >= hi - 1e-9 and gradient[i] < 0:
                    projected[i] = 0.
            self.fit_record = {'converged': True, 'objective': value, 'iterations': int(result.nit),
                               'projected_gradient_max': float(np.abs(projected).max()), 'rescued': rescued,
                               'training_sha256': digest({'x': x.tolist(), 'offsets': offsets.tolist(), 'targets': targets.tolist()})}
        self.completed += 1
        self.active = False
        after = self.snapshot()
        return {'before': copy.deepcopy(self.start), 'after': after,
                'added_responses': len(self.pending), 'session_index': self.completed - 1}
