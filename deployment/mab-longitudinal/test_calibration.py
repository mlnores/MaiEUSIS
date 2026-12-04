"""Information boundaries, chronology, fitting gradient and frozen sessions."""
import copy
import unittest

import numpy as np
from scipy.special import softmax
import calibration as m


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.p = np.ones(6) / 6
        self.x = m.features(self.p, q=np.zeros(6), counts=np.zeros(6), previous=None, previous_reward=0.)

    def test_exact_identity_and_centred_public_features(self):
        c = m.Calibration(); c.begin(0)
        p = softmax(np.arange(6) / 3.)
        np.testing.assert_array_equal(c.predict(p, self.x), p)
        x = m.features(p, q=np.arange(6) / 3., counts=np.arange(6), previous=2, previous_reward=-2.)
        np.testing.assert_allclose(x.sum(axis=0), 0., atol=1e-14)
        with self.assertRaises(TypeError):
            m.features(p, q=np.zeros(6), counts=np.zeros(6), previous=None, previous_reward=0., score_anchor=2)

    def test_chronology_and_completed_session_boundary(self):
        c = m.Calibration()
        with self.assertRaises(ValueError): c.begin(1)
        c.begin(0)
        with self.assertRaises(ValueError): c.begin(0)
        with self.assertRaises(ValueError): c.end()
        row = {'index': 2, 'choice': 'blue3', 'timed_out': False}
        with self.assertRaises(ValueError): c.observe(row, self.p, self.x, False)

    def test_training_is_deferred_and_chains_are_independent(self):
        c, other = m.Calibration(), m.Calibration()
        snapshot = c.begin(0)
        expected = 0
        for i in range(1, 501):
            miss, prompt = i % 3 == 0, i % 5 == 0
            row = {'index': i, 'choice': 'NO_RESPONSE' if miss else 'blue3', 'timed_out': miss}
            c.observe(row, self.p, self.x, prompt)
            expected += not miss and not prompt
            np.testing.assert_array_equal(c.theta, np.zeros(11))
        record = c.end()
        self.assertEqual(record['added_responses'], expected)
        self.assertEqual(c.snapshot()['training_responses'], expected)
        self.assertEqual(snapshot['coefficients'], [0.] * 11)
        self.assertEqual(other.snapshot()['coefficients'], [0.] * 11)
        before = copy.deepcopy(record)
        next_start = c.begin(1)
        self.assertEqual(next_start['completed_sessions'], 1)
        self.assertGreater(c.predict(self.p, self.x)[2], self.p[2])
        self.assertEqual(record, before)

    def test_objective_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, .3, (13, 6, 11)); x -= x.mean(axis=1, keepdims=True)
        offsets = np.log(softmax(rng.normal(size=(13, 6)), axis=1))
        targets = rng.integers(0, 6, 13)
        theta = rng.normal(0, .1, 11)
        _, analytic = m.objective(theta, x, offsets, targets)
        numerical = []
        for j in range(11):
            shift = np.eye(11)[j] * 1e-6
            numerical.append((m.objective(theta + shift, x, offsets, targets)[0] - m.objective(theta - shift, x, offsets, targets)[0]) / 2e-6)
        np.testing.assert_allclose(analytic, numerical, atol=1e-8, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
