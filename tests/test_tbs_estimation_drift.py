import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import tbs_estimation_drift as study
import tbs_rollout_diagnostics as rollout
import tbs_feature_ablation as ab
from socratic_prototype.reconstruction import tbs_structure as model


class TBSEstimationDriftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = dict(intercept=0., coefficients=[0.] * 7, means=[0.] * 7, scales=[1.] * 7)
        cls.history, _ = model.simulate(p, 'legacy', 'estimation-drift-tests', .02)
        cls.data = ab.matrix(model, cls.history, 'goal_previous_gain')

    def parameters(self):
        names = ab.feature_names(model, 'goal_previous_gain')
        return dict(features=names, intercept=.1, coefficients=[.01] * (len(names) - 1) + [.7],
                    means=[0.] * len(names), scales=[1.] * len(names))

    def test_choice_mixture_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(17, 8, 5))
        z[:, :, 0] = 1.
        y = rng.integers(0, 2, size=17)
        beta = np.linspace(-.3, .3, 5)
        penalty = np.array([.001, 1., 1., 1., 1.])
        value, gradient = study.choice_objective(beta, z, y, penalty)
        for i in range(len(beta)):
            high, low = beta.copy(), beta.copy()
            high[i] += 1e-5
            low[i] -= 1e-5
            fd = (study.choice_objective(high, z, y, penalty)[0] - study.choice_objective(low, z, y, penalty)[0]) / 2e-5
            self.assertAlmostEqual(fd, gradient[i], delta=1e-6)

    def test_choice_objective_marginalizes_before_taking_log(self):
        z = np.array([[[1., -2.], [1., 2.]]])
        value, gradient = study.choice_objective(np.array([0., 1.]), z, np.array([1]), np.zeros(2))
        self.assertAlmostEqual(value, math.log(2))
        self.assertAlmostEqual(gradient[1], 0.)
        # Averaging the two conditional losses would give a different answer.
        self.assertLess(value, np.logaddexp(0, np.array([2., -2.])).mean())

    def test_choice_objective_is_finite_at_extreme_logits(self):
        z = np.ones((2, 8, 1))
        value, gradient = study.choice_objective(np.array([1000.]), z, np.array([0, 1]), np.array([.001]))
        self.assertTrue(math.isfinite(value))
        self.assertTrue(np.isfinite(gradient).all())

    def test_choice_estimation_ignores_current_gain_constraints(self):
        changed = {**self.data, 'gains': np.zeros_like(self.data['gains'])}
        a, _ = study.fit(model, self.data, 'goal_previous_gain', 'choice', 64)
        b, _ = study.fit(model, changed, 'goal_previous_gain', 'choice', 64)
        self.assertEqual(a, b)

    def test_both_estimators_exclude_future_trials_and_scaling(self):
        changed = {**self.data, 'x': self.data['x'].copy(), 'y': self.data['y'].copy(), 'gains': self.data['gains'].copy()}
        future = changed['indices'] > 64
        changed['x'][future] = 10000.
        changed['y'][future] = 1 - changed['y'][future]
        changed['gains'][future] = 0.
        for objective in study.OBJECTIVES:
            a, _ = study.fit(model, self.data, 'goal_previous_gain', objective, 64)
            b, _ = study.fit(model, changed, 'goal_previous_gain', objective, 64)
            self.assertEqual(a, b)

    def test_branches_ignore_observed_future_choices_gains_and_states(self):
        changed = copy.deepcopy(self.history)
        for row in changed[69:]:
            row.update(choice='risky', outcome=99999, points_before=-99999, target=99999)
        p = rollout.embed_parameters(model, self.parameters())
        a = rollout.branch(model, p, self.history, 68, 'no-future-leak', .02, (1, 2, 4))
        b = rollout.branch(model, p, changed, 68, 'no-future-leak', .02, (1, 2, 4))
        self.assertEqual(a, b)

    def test_within_block_branch_retains_anchor_state_and_target(self):
        p = rollout.embed_parameters(model, self.parameters())
        before = copy.deepcopy(self.history)
        endpoints, rows = rollout.branch(model, p, self.history, 68, 'anchor-state', .02, (1, 2, 4))
        self.assertEqual(endpoints[1]['points_before'], self.history[68]['points_before'])
        self.assertEqual([r['index'] for r in rows], [69, 70, 71, 72])
        self.assertTrue(all(r['target'] == self.history[68]['target'] for r in rows))
        self.assertTrue(all(r['multiplier'] == self.history[68]['multiplier'] for r in rows))
        self.assertEqual(self.history, before)
        with self.assertRaisesRegex(ValueError, 'block boundary'):
            rollout.branch(model, p, self.history, 68, 'invalid-horizon', .02, (8,))

    def test_one_step_free_and_conditioned_forecasts_and_reference_gap_agree(self):
        p = rollout.embed_parameters(model, self.parameters())
        rows = rollout.anchor_diagnostics(model, p, self.history, 68, [f'one-step-{i}' for i in range(8)], .02, (1, 2, 4))
        first = rows[0]
        self.assertAlmostEqual(first['free_risky_probability'], first['conditioned_risky_probability'], places=13)
        self.assertLess(abs(np.mean(first['reference_gap_replicates'])), 1e-12)


if __name__ == '__main__':
    unittest.main()
