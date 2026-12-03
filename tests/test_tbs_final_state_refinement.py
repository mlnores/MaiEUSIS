from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import tbs_feature_ablation as ab
import tbs_final_state_refinement as study
from socratic_prototype.reconstruction import tbs_structure as model


class TBSFinalStateRefinementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = dict(intercept=0., coefficients=[0.] * 7, means=[0.] * 7, scales=[1.] * 7)
        cls.history, _ = model.simulate(p, 'legacy', 'final-state-tests', .01)
        cls.all_data = ab.matrix(model, cls.history, 'goal_history_pair')

    def test_reduced_model_removes_only_required_gain(self):
        for family in study.FAMILIES:
            data = study.design(model, self.all_data, family, 'drop_final_gain')
            expected = ab.feature_names(model, family)
            expected.remove('final_required_gain')
            self.assertEqual(data['names'], expected)
            self.assertIn('pressure', data['names'])
            self.assertIn('is_final', data['names'])
            self.assertIn('offer_goal_attainment_difference', data['names'])

    def test_penalty_changes_only_prespecified_features(self):
        names = ab.feature_names(model, 'goal_previous_gain')
        base = study.penalty(names, 'reference')
        final = study.penalty(names, 'final_gain_ridge10')
        state = study.penalty(names, 'state_ridge10')
        self.assertEqual(base[0], .001)
        self.assertEqual(final[0], .001)
        self.assertEqual({names[i] for i in np.flatnonzero(final[1:] != base[1:])}, {'final_required_gain'})
        self.assertEqual({names[i] for i in np.flatnonzero(state[1:] != base[1:])},
                         {'pressure', 'final_required_gain', 'offer_goal_attainment_difference'})
        self.assertEqual(state[1 + names.index('is_final')], 1.)

    def test_reference_fit_reproduces_existing_estimator(self):
        data = study.design(model, self.all_data, 'goal_previous_gain', 'reference')
        old, _ = ab.fit_matrix(model, data, 'goal_previous_gain', 64)
        new, _ = study.fit(model, data, 'reference', 64)
        np.testing.assert_allclose(ab.probabilities(data, old), ab.probabilities(data, new), atol=1e-12, rtol=0)

    def test_removed_feature_embeds_as_exact_zero_with_identical_predictions(self):
        for family in study.FAMILIES:
            data = study.design(model, self.all_data, family, 'drop_final_gain')
            n = len(data['names'])
            p = dict(features=data['names'], intercept=.1, coefficients=[.1] * n, means=[0.] * n, scales=[1.] * n)
            projected = study.sampler_parameters(model, p, family)
            self.assertEqual(projected['coefficients'][projected['features'].index('final_required_gain')], 0.)
            predicted = model.predictive(self.history, 'goal_history_pair', projected, cutoff=0)
            np.testing.assert_allclose(ab.probabilities(data, p), [r['risky_probability'] for r in predicted], atol=1e-14, rtol=0)

    def test_future_trials_do_not_enter_ridge_fit_or_scaling(self):
        data = study.design(model, self.all_data, 'goal_previous_gain', 'state_ridge10')
        changed = {**data, 'x': data['x'].copy(), 'y': data['y'].copy(), 'gains': data['gains'].copy()}
        future = changed['indices'] > 64
        changed['x'][future] = 99999.
        changed['y'][future] = 1 - changed['y'][future]
        changed['gains'][future] = 0.
        a, _ = study.fit(model, data, 'state_ridge10', 64)
        b, _ = study.fit(model, changed, 'state_ridge10', 64)
        self.assertEqual(a, b)

    def test_final_and_nonfinal_metrics_have_separate_denominators(self):
        rows = [dict(index=i, observed_risky=y, risky_probability=p, choice_log_loss=loss, brier=brier)
                for i, y, p, loss, brier in [(7, 0, .1, .2, .01), (8, 1, .2, 2., .64), (15, 0, .3, .4, .09), (16, 1, .4, 1., .36)]]
        groups = study.prediction_strata(rows)
        self.assertEqual(groups['final']['choices'], 2)
        self.assertEqual(groups['nonfinal']['choices'], 2)
        self.assertEqual(groups['final']['choice_loss'], 1.5)
        self.assertAlmostEqual(groups['nonfinal']['choice_loss'], .3)
        self.assertAlmostEqual(groups['final']['signed_risk_calibration_error'], -.7)

    def test_targeted_ridge_gradient_matches_numerical_derivative(self):
        data = study.design(model, self.all_data, 'goal_previous_gain', 'state_ridge10')
        x, y, gains = data['x'][:32], data['y'][:32], data['gains'][:32]
        scales = x.reshape(-1, x.shape[-1]).std(axis=0)
        scales[scales < 1e-12] = 1.
        z = np.concatenate([np.ones((*x.shape[:2], 1)), (x - x.mean(axis=(0, 1))) / scales], axis=2)
        beta = np.linspace(-.1, .1, z.shape[-1])
        penalty = study.penalty(data['names'], 'state_ridge10')
        value, gradient = model.latent.objective(beta, z, y, gains, penalty)
        for name in study.SCHEMES['state_ridge10']['shrink']:
            i = 1 + data['names'].index(name)
            high, low = beta.copy(), beta.copy()
            high[i] += 1e-5
            low[i] -= 1e-5
            fd = (model.latent.objective(high, z, y, gains, penalty)[0] - model.latent.objective(low, z, y, gains, penalty)[0]) / 2e-5
            self.assertAlmostEqual(fd, gradient[i], delta=1e-5)


if __name__ == '__main__':
    unittest.main()
