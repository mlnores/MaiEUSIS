"""Boundary checks for extension assumptions and paired interval arithmetic."""
import copy
from pathlib import Path
import unittest

import study
import extended_models as extension
import summarize
import numpy as np
from scipy.special import expit


class ExtensionTests(unittest.TestCase):
    def test_time_covariate_preserves_prefix_and_stops_extrapolating(self):
        heads = [-2., 3.]
        for i in range(1, 201):
            self.assertEqual(extension.omission_probability(heads, i), expit(heads[0] + heads[1] * ((i - 1) / 199 - .5)))
        for i in range(201, 501):
            self.assertEqual(extension.omission_probability(heads, i), extension.omission_probability(heads, 200))

    def test_rt_availability_does_not_change_choices_or_learning(self):
        root = study.ROOT / 'reports/mab-500-extension/20261204'
        people = study.read(root / 'inputs/private.json')
        spec = copy.deepcopy(next(iter(people.values()))['MAB'])
        actors = []
        for mask in (False, True):
            s = copy.deepcopy(spec)
            s['rt_mask'] = [mask] * 200
            actor = extension.Participant(s, 'engineering-rt-mask', 'engineering')
            while not actor.env.done:
                actor.step()
            self.assertEqual(len(actor.history), 500)
            actors.append(actor)
        for a, b in zip(*(p.history for p in actors)):
            for key in ('choice', 'outcome', 'timed_out', 'score_after'):
                self.assertEqual(a[key], b[key])
        np.testing.assert_array_equal(actors[0].state.q, actors[1].state.q)

    def test_late_interval_is_paired_before_bootstrap(self):
        # A person's early gain predicts their late loss: endpoint uncertainty
        # cannot be subtracted as if the two intervals were independent.
        early = np.array([10., 20., 30., 40.])
        final = np.array([50., 50., 50., 50.])
        w = summarize.weights(4, 17, 1000)
        late = summarize.stats(final - early, w)
        self.assertEqual(late['mean'], 25.)
        self.assertGreater(late['ci95'][1], late['ci95'][0])
        zero = summarize.band(np.zeros((4, 3)), w)
        self.assertEqual(zero['mean'], [0., 0., 0.])


if __name__ == '__main__':
    unittest.main()
