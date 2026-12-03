import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import tbs_candidate_validation as validation
import tbs_feature_ablation as ab
from socratic_prototype.reconstruction import tbs_structure as model


class TBSCandidateValidationTest(unittest.TestCase):
    def test_parameter_alignment_preserves_the_recovered_raw_logit(self):
        truth = dict(features=['x', 'y'], intercept=0., coefficients=[.6, -.8], means=[5., -2.], scales=[2., 4.])
        recovered = dict(features=['x', 'y'], intercept=.7, coefficients=[.3, -.4], means=[1., 3.], scales=[1., 2.])
        aligned = validation.align_parameters(recovered, truth)
        self.assertAlmostEqual(aligned['x'], .6)
        self.assertAlmostEqual(aligned['y'], -.8)
        self.assertAlmostEqual(aligned['intercept'], 2.9)
        for x in ([0., 0.], [10., -5.], [-1., 4.]):
            raw = recovered['intercept'] + sum(c * (v - m) / s for c, v, m, s in zip(recovered['coefficients'], x, recovered['means'], recovered['scales']))
            transformed = aligned['intercept'] + sum(aligned[k] * (v - m) / s for k, v, m, s in zip(truth['features'], x, truth['means'], truth['scales']))
            self.assertAlmostEqual(raw, transformed)

    def test_parameter_alignment_rejects_changed_feature_order(self):
        a = dict(features=['x'], intercept=0., coefficients=[1.], means=[0.], scales=[1.])
        with self.assertRaisesRegex(ValueError, 'feature orders'):
            validation.align_parameters(a, {**a, 'features': ['y']})

    def test_predictive_ties_share_weight_without_declaring_a_mechanism(self):
        weights = validation.winner_weights({'a': .5, 'b': .5 + 1e-10, 'c': .7})
        self.assertEqual(weights, {'a': .5, 'b': .5})
        self.assertEqual(validation.PROCEDURES['previous_gain_reference']['family'], validation.PROCEDURES[validation.CANDIDATE]['family'])

    def test_policy_error_separates_probability_error_from_realized_choices(self):
        self.assertEqual(validation.policy_error([.2, .8], [.2, .8]), {'probability_rmse': 0., 'probability_mae': 0., 'bernoulli_kl': 0.})
        value = validation.policy_error([.5], [.25])
        self.assertEqual(value['probability_rmse'], .25)
        self.assertAlmostEqual(value['bernoulli_kl'], .5 * math.log(.5 / .25) + .5 * math.log(.5 / .75))

    def test_influence_removes_the_largest_improvements_only_for_sensitivity(self):
        values = [-.2, -.1, 0.]
        original = values.copy()
        result = validation.influence(values)
        np.testing.assert_allclose(result['leave_one_out_mean_range'], [-.15, -.05])
        self.assertEqual(result['removed_for_sensitivity_only'], 2)
        self.assertEqual(result['mean_after_removing_largest_five_improvements'], 0.)
        self.assertEqual(values, original)

    def test_forward_test_windows_are_disjoint_and_cover_the_declared_suffix(self):
        indices = [i for cutoff in validation.ROLLING_CUTOFFS for i in range(cutoff + 1, cutoff + 17)]
        self.assertEqual(indices, list(range(49, 193)))
        self.assertEqual(len(indices), len(set(indices)))

    def test_replay_comparison_rejects_numeric_changes_and_bool_coercion(self):
        validation.close({'x': [1., 2.], 'ok': True}, {'x': [1. + 1e-12, 2.], 'ok': True})
        with self.assertRaises(ValueError):
            validation.close({'x': [1., 2.]}, {'x': [1., 3.]})
        with self.assertRaises(ValueError):
            validation.close(True, 1)

    def test_rolling_fits_do_not_use_future_trials(self):
        p = dict(intercept=0., coefficients=[0.] * 7, means=[0.] * 7, scales=[1.] * 7)
        history, _ = model.simulate(p, 'legacy', 'validation-prefix-boundary', 0.)
        changed = copy.deepcopy(history)
        for row in changed[48:]:
            row['choice'] = 'risky' if row['choice'] == 'safe' else 'safe'
            row['outcome'] = 99999
        a_data = ab.matrix(model, history, 'goal_history_pair')
        b_data = ab.matrix(model, changed, 'goal_history_pair')
        for procedure in ('legacy', validation.CANDIDATE):
            a, _ = validation.fit_procedure(model, history, a_data, procedure, 48)
            b, _ = validation.fit_procedure(model, changed, b_data, procedure, 48)
            self.assertEqual(a, b)
            rows = validation.forecasts(model, history, a_data, a, procedure, 48, 16)
            self.assertEqual([r['index'] for r in rows], list(range(49, 65)))


if __name__ == '__main__':
    unittest.main()
