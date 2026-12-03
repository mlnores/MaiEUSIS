import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import mab_objective_fit as fit
from socratic_prototype.reconstruction import mab_dynamic as model
from test_mab_dynamic import parameters


class MABObjectiveFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = parameters('H')
        cls.p.update(rt_conflict=.7, rt_location=-.1)
        cls.history, _ = model.simulate('H', cls.p, model.GLOBAL_DEFAULT, 'objective-fit-tests')
        cls.prior = model.default_prior([cls.history[:150]])
        cls.source = dict(actors={'person': {'parameters': cls.p}}, prior=cls.prior, population=model.GLOBAL_DEFAULT)

    def test_probabilities_components_and_joint_gradient_match_frozen_actor(self):
        result = fit.check_reference(model, self.history, self.p, model.GLOBAL_DEFAULT, 150)
        self.assertLess(result['maximum_probability_error'], 1e-12)
        self.assertLess(result['maximum_gradient_error'], 1e-7)

    def test_choice_and_joint_objective_gradients_match_finite_differences(self):
        data = fit.design(model, self.history, 100)
        theta = np.array([self.p[k] for k in fit.KEYS])
        means = np.array([self.prior[k] for k in fit.KEYS])
        scales = np.array([model.PRIOR_SCALES[k] for k in fit.KEYS])
        for weight in (0., 1.):
            value, gradient = fit.objective(theta, data, self.p, means, scales, weight)
            for j in range(len(theta)):
                high, low = theta.copy(), theta.copy()
                high[j] += 1e-5
                low[j] -= 1e-5
                numeric = (fit.objective(high, data, self.p, means, scales, weight)[0]
                         - fit.objective(low, data, self.p, means, scales, weight)[0]) / 2e-5
                self.assertAlmostEqual(gradient[j], numeric, delta=1e-5)

    def test_missing_timing_and_omission_do_not_change_choice_history_semantics(self):
        history = copy.deepcopy(self.history)
        history[3].update(choice='NO_RESPONSE', outcome=-200., timed_out=True, choice_eligible=False, model_eligible=False, response_ms=None)
        history[8]['response_ms'] = None
        fit.check_reference(model, history, self.p, model.GLOBAL_DEFAULT, 150)

    def test_choice_objective_is_invariant_to_current_and_past_recorded_rt(self):
        altered = copy.deepcopy(self.history)
        for row in altered:
            if not row['timed_out']:
                row['response_ms'] = 4900. if row['index'] % 2 else None
        theta = np.array([self.p[k] for k in fit.KEYS])
        a = fit.evaluate(theta, fit.design(model, self.history, 150), self.p)
        b = fit.evaluate(theta, fit.design(model, altered, 150), self.p)
        self.assertEqual(a['choice_nll'], b['choice_nll'])
        np.testing.assert_array_equal(a['choice_gradient'], b['choice_gradient'])
        self.assertNotEqual(a['rt_nll'], b['rt_nll'])

    def test_refits_ignore_future_and_preserve_nuisance_parameters(self):
        altered = copy.deepcopy(self.history)
        altered[100:] = [{'invalid': 'future must never be read'}] * 100
        for mode in fit.OBJECTIVES:
            a = fit.fit(model, self.history, self.source, 'person', mode, 100, seed=42)
            b = fit.fit(model, altered, self.source, 'person', mode, 100, seed=42)
            self.assertEqual(a, b)
            self.assertTrue(a['converged'])
            self.assertLessEqual(a['penalized_objective'], a['source_point_objective'] + 1e-7)
            for key in self.p:
                if key not in fit.KEYS:
                    self.assertEqual(a['parameters'][key], self.p[key])

    def test_choice_only_fitted_policy_is_invariant_to_recorded_rt_given_fixed_nuisances(self):
        altered = copy.deepcopy(self.history)
        for row in altered[:100]:
            if not row['timed_out']:
                row['response_ms'] = 4700. if row['index'] % 2 else None
        a = fit.fit(model, self.history, self.source, 'person', 'choice_only', 100, seed=17)
        b = fit.fit(model, altered, self.source, 'person', 'choice_only', 100, seed=17)
        self.assertEqual(a['parameters'], b['parameters'])
        self.assertEqual(a['penalized_objective'], b['penalized_objective'])


if __name__ == '__main__':
    unittest.main()
