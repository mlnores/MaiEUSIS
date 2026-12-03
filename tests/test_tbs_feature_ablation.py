import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import tbs_feature_ablation as ablation
from socratic_prototype.reconstruction import tbs_structure as model


class TBSFeatureAblationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parameters = dict(intercept=0., coefficients=[0.] * 7, means=[0.] * 7, scales=[1.] * 7)
        cls.history, _ = model.simulate(parameters, 'legacy', 'ablation-contract-tests', 0.)
        cls.full = ablation.matrix(model, cls.history, 'goal_history_pair')

    def test_history_without_progress_keeps_the_two_history_effects(self):
        names = ablation.feature_names(model, 'goal_history_no_progress')
        self.assertNotIn('session_progress', names)
        self.assertIn('previous_risky_x_gain', names)
        self.assertIn('lag2_risky', names)
        single = ablation.feature_names(model, 'goal_progress')
        self.assertIn('session_progress', single)
        self.assertNotIn('lag2_risky', single)

    def test_zero_extra_coefficients_nest_goal_pair_forecasts(self):
        base = ablation.select_matrix(self.full, ablation.feature_names(model, 'goal_pair'))
        p = dict(intercept=.1, coefficients=[.2] * len(base['names']), means=[0.] * len(base['names']), scales=[1.] * len(base['names']))
        extended = {**p, 'coefficients': p['coefficients'] + [0.] * 3,
                    'means': p['means'] + [0.] * 3, 'scales': p['scales'] + [1.] * 3}
        np.testing.assert_allclose(ablation.probabilities(base, p), ablation.probabilities(self.full, extended), atol=1e-14, rtol=0)

    def test_current_and_future_gains_cannot_change_earlier_forecasts(self):
        changed = copy.deepcopy(self.history)
        changed[128]['outcome'] = 99999
        changed[160]['outcome'] = -99999
        poisoned = ablation.matrix(model, changed, 'goal_history_pair')
        p = dict(intercept=.1, coefficients=[.2] * len(self.full['names']), means=[0.] * len(self.full['names']), scales=[1.] * len(self.full['names']))
        # The first held-out event cannot condition on its own gain. Later
        # events may legitimately respond to earlier observed feedback.
        a = ablation.predict_rows(self.full, p, 128, 64)
        b = ablation.predict_rows(poisoned, p, 128, 64)
        self.assertEqual(a[0], b[0])

    def test_future_feature_values_and_labels_do_not_enter_fit_or_scaling(self):
        data = ablation.select_matrix(self.full, ablation.feature_names(model, 'goal_progress'))
        changed = {**data, 'x': data['x'].copy(), 'y': data['y'].copy(), 'gains': data['gains'].copy()}
        future = changed['indices'] > 64
        changed['x'][future] = 10000.
        changed['y'][future] = 1 - changed['y'][future]
        changed['gains'][future] = 0.
        a, _ = ablation.fit_matrix(model, data, 'goal_progress', 64)
        b, _ = ablation.fit_matrix(model, changed, 'goal_progress', 64)
        self.assertEqual(a, b)
        self.assertLess(a['means'][-1], .2)

    def test_forecast_window_is_bounded_and_observation_denominators_match(self):
        p = dict(intercept=0., coefficients=[0.] * len(self.full['names']), means=[0.] * len(self.full['names']), scales=[1.] * len(self.full['names']))
        rows = ablation.predict_rows(self.full, p, 64, 64)
        self.assertEqual([r['index'] for r in rows], list(range(65, 129)))
        self.assertTrue(all(r['true_choice_probability'] == .5 for r in rows))
        self.assertAlmostEqual(np.mean([r['choice_log_loss'] for r in rows]), np.log(2))

    def test_stronger_progress_penalty_has_correct_objective_gradient(self):
        names = self.full['names']
        penalty = ablation.penalty_for(names, 'goal_history_progress_ridge10')
        ordinary = ablation.penalty_for(names, 'goal_history_pair')
        progress = names.index('session_progress') + 1
        self.assertEqual(penalty[progress], 10.)
        self.assertEqual(ordinary[progress], 1.)
        x = self.full['x'][:32]
        z = np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=2)
        beta = np.linspace(-.1, .1, z.shape[-1])
        value, gradient = model.latent.objective(beta, z, self.full['y'][:32], self.full['gains'][:32], penalty)
        plus, minus = beta.copy(), beta.copy()
        plus[progress] += 1e-5
        minus[progress] -= 1e-5
        high = model.latent.objective(plus, z, self.full['y'][:32], self.full['gains'][:32], penalty)[0]
        low = model.latent.objective(minus, z, self.full['y'][:32], self.full['gains'][:32], penalty)[0]
        self.assertAlmostEqual((high - low) / 2e-5, gradient[progress], delta=1e-5)

    def test_checkpoint_seal_rejects_changed_results(self):
        original = ablation.seal({'manifest_sha256': 'example', 'result': {'loss': .5}})
        copied = json.loads(json.dumps(original))
        self.assertEqual(ablation.checked(copied), original)
        copied['result']['loss'] = 0.
        with self.assertRaisesRegex(ValueError, 'seal'):
            ablation.checked(copied)


if __name__ == '__main__':
    unittest.main()
