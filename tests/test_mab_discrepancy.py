import copy
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import mab_discrepancy_diagnostics as d
from socratic_prototype.reconstruction import mab_dynamic as model
from test_mab_dynamic import parameters


class MABDiscrepancyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history, _ = model.simulate('OH', parameters('OH'), model.GLOBAL_DEFAULT, 'mab-diagnostic-tests')

    def test_task_law_has_stable_prefix_and_correct_independent_colour_hazards(self):
        np.testing.assert_array_equal(d.transition(50), np.eye(4))
        np.testing.assert_allclose(d.transition(51).sum(axis=1), 1.)
        self.assertAlmostEqual(d.transition(51)[0, 3], 1 / 64)
        np.testing.assert_array_equal(d.EMISSIONS[0], d.INITIAL)
        np.testing.assert_array_equal(d.EMISSIONS[3, :, 2], d.INITIAL[:, 2])
        np.testing.assert_array_equal(d.EMISSIONS[3, :, 0], d.INITIAL[:, 1])

    def test_environment_filter_matches_enumeration_of_hidden_paths(self):
        belief = d.EnvironmentBelief()
        belief.index = 50
        observations = [('red3', 200), ('blue1', 0), ('red1', 0)]
        weights = []
        for path in itertools.product(range(4), repeat=3):
            probability, previous = 1., 0
            for step, (arm, gain) in enumerate(observations):
                z = path[step]
                a = d.ARMS.index(arm)
                category = list(d.REWARDS[a]).index(gain)
                probability *= d.transition(51 + step)[previous, z] * d.EMISSIONS[z, a, category]
                previous = z
            weights.append((path[-1], probability))
        exact = np.array([sum(w for z, w in weights if z == i) for i in range(4)])
        exact /= exact.sum()
        for index, (arm, gain) in enumerate(observations, 51):
            result = belief.observe(dict(index=index, choice=arm, outcome=gain, timed_out=False))
        np.testing.assert_allclose(belief.posterior, exact, atol=1e-14)
        self.assertAlmostEqual(sum(result['state_posterior']), 1.)

    def test_timeout_and_negative_reward_do_not_falsely_reveal_swap_state(self):
        belief = d.EnvironmentBelief()
        belief.index = 50
        prior = belief.predict(51)
        result = belief.observe(dict(index=51, choice='NO_RESPONSE', outcome=-200, timed_out=True))
        np.testing.assert_array_equal(result['state_posterior'], prior)
        self.assertEqual(result['reward_residual'], 0.)
        prior = belief.predict(52)
        result = belief.observe(dict(index=52, choice='red1', outcome=-200, timed_out=False))
        np.testing.assert_allclose(result['state_posterior'], prior, atol=1e-14)

    def test_full_continuation_reproduces_original_H_and_OH_sampler_exactly(self):
        for variant in ('H', 'OH'):
            pars = parameters(variant)
            original, _ = model.simulate(variant, pars, model.GLOBAL_DEFAULT, 'exact-original-law')
            base = model.Filter(variant, pars, model.GLOBAL_DEFAULT)
            result = d.branch(model, base, [1., 0., 0., 0.], 1, 'exact-original-law', (1, 50, 200), 0.)
            self.assertEqual(result['trajectory_sha256'], d.digest(model.canonical(original)))
            self.assertEqual(result['endpoints'][200]['score_delta'], sum(r['outcome'] for r in original))

    def test_prefix_filter_ignores_arbitrary_future_and_private_fields(self):
        altered = copy.deepcopy(self.history)
        for row in altered[:150]:
            row.update(profile='winner', hidden_environment=3, future_reward=999999)
        altered[150:] = [{'broken': 'unreadable future'}] * 50
        a, ea, ha = d.prefix_state(model, self.history, 'OH', parameters('OH'), model.GLOBAL_DEFAULT, 151)
        b, eb, hb = d.prefix_state(model, altered, 'OH', parameters('OH'), model.GLOBAL_DEFAULT, 151)
        self.assertEqual(ha, hb)
        np.testing.assert_array_equal(ea, eb)
        np.testing.assert_array_equal(a.predict(151)['conditional_choices'], b.predict(151)['conditional_choices'])

    def test_continuations_and_rt_missingness_do_not_read_the_actual_suffix(self):
        altered = copy.deepcopy(self.history)
        for row in altered[150:]:
            row.update(choice='blue1', outcome=-100, timed_out=False, choice_eligible=True, model_eligible=True, response_ms=None)
        kwargs = dict(variant='OH', parameters=parameters('OH'), population=model.GLOBAL_DEFAULT,
                      start=151, seeds=[f'no-future-{i}' for i in range(8)], horizons=(1, 5), missing_rt_rate=.2)
        a = d.anchor_audit(model, self.history, **kwargs)
        b = d.anchor_audit(model, altered, **kwargs)
        self.assertEqual(a['branch_trajectory_hashes'], b['branch_trajectory_hashes'])
        self.assertEqual(a['environment_prior'], b['environment_prior'])
        self.assertEqual([r['free_probabilities'] for r in a['diagnostics']], [r['free_probabilities'] for r in b['diagnostics']])

    def test_one_step_forecasts_and_synthetic_information_gap_agree(self):
        for variant in ('H', 'OH'):
            result = d.anchor_audit(model, self.history, variant, parameters(variant), model.GLOBAL_DEFAULT, 151,
                [f'one-step-{i}' for i in range(16)], (1, 5), .1)
            first = result['diagnostics'][0]
            np.testing.assert_allclose(first['free_probabilities'], first['conditioned_probabilities'], atol=1e-14)
            self.assertLess(abs(first['model_expected_information_gap']), 1e-12)

    def test_endpoint_forecast_weights_states_by_probability_of_response(self):
        p = np.array([[1., 0., 0., 0., 0., 0.], [0., 1., 0., 0., 0., 0.]])
        np.testing.assert_allclose(d.mixture(p, [.2, .8]), [.2, .8, 0., 0., 0., 0.])
        self.assertFalse(np.allclose(d.mixture(p, [.2, .8]), p.mean(axis=0)))

    def test_local_decomposition_is_exact_and_reward_part_is_actor_independent(self):
        local = {}
        for variant in ('H', 'OH'):
            local[variant] = d.local_audit(model, self.history, variant,
                dict(actors=parameters(variant), population=model.GLOBAL_DEFAULT), 'full')
            for row in local[variant]:
                self.assertAlmostEqual(row['observed_reward'] - row['policy_expected_reward'],
                    row['reward_residual'] + row['choice_value_residual'], places=10)
        self.assertEqual([r['reward_residual'] for r in local['H']], [r['reward_residual'] for r in local['OH']])
        self.assertEqual([r['state_prior'] for r in local['H']], [r['state_prior'] for r in local['OH']])

    def test_window_scores_partition_the_full_score(self):
        windows = [d.window_metrics(self.history, a, b) for a, b in d.WINDOWS]
        self.assertEqual(sum(w['score'] for w in windows), sum(r['outcome'] for r in self.history))


if __name__ == '__main__':
    unittest.main()
