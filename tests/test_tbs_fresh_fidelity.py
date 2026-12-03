from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import tbs_feature_ablation as ab
import tbs_fresh_fidelity as fresh
from socratic_prototype.reconstruction import tbs_structure as model


class TBSFreshFidelityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = dict(intercept=0., coefficients=[0.] * 7, means=[0.] * 7, scales=[1.] * 7)
        cls.history, _ = model.simulate(p, 'legacy', 'fresh-fidelity-tests', .01)

    def candidate(self, previous=.4):
        names = ab.feature_names(model, fresh.CANDIDATE)
        return dict(features=names, intercept=.2, coefficients=[.1] * (len(names) - 1) + [previous],
                    means=[0.] * len(names), scales=[1.] * len(names))

    def test_sampler_embedding_matches_selected_policy(self):
        p = self.candidate()
        data = ab.matrix(model, self.history, fresh.CANDIDATE)
        embedded = fresh.embed_parameters(model, p)
        expected = ab.probabilities(data, p)
        actual = model.predictive(self.history, 'goal_history_pair', embedded, cutoff=0)
        np.testing.assert_allclose(expected, [r['risky_probability'] for r in actual], rtol=0, atol=1e-14)
        for name in ('lag2_risky', 'session_progress'):
            self.assertEqual(embedded['coefficients'][embedded['features'].index(name)], 0.)

    def test_zero_history_coefficient_nests_goal_pair_simulations_exactly(self):
        p = self.candidate(previous=0.)
        q = {key: p[key][:-1] for key in ('features', 'coefficients', 'means', 'scales')}
        q['intercept'] = p['intercept']
        embedded = fresh.embed_parameters(model, p)
        for seed in ('fresh-nesting-0', 'fresh-nesting-1'):
            a, native_a = model.simulate(q, 'goal_pair', seed, .03)
            b, native_b = model.simulate(embedded, 'goal_history_pair', seed, .03)
            self.assertEqual(a, b)
            self.assertEqual(native_a, native_b)

    def test_omissions_remain_matched_when_choice_policy_changes(self):
        p = self.candidate(previous=1.)
        q = self.candidate(previous=-1.)
        a, _ = model.simulate(fresh.embed_parameters(model, p), 'goal_history_pair', 'fresh-omissions', .15)
        b, _ = model.simulate(fresh.embed_parameters(model, q), 'goal_history_pair', 'fresh-omissions', .15)
        self.assertEqual([r['timed_out'] for r in a], [r['timed_out'] for r in b])

    def test_behaviour_metrics_exclude_block_boundaries_and_omissions(self):
        h = [dict(index=i, block=(i - 1) // 8 + 1, remaining=8 - (i - 1) % 8,
                  choice='risky' if i in (8, 9) else 'safe', timed_out=i == 11) for i in range(1, 193)]
        m = fresh.metrics(h, dict(score=100., targets_attained=12))
        self.assertAlmostEqual(m['choice_repeat_rate'], 164 / 166)
        self.assertAlmostEqual(m['risky_rate'], 2 / 191)
        self.assertAlmostEqual(m['final_risky_rate'], 1 / 24)
        self.assertAlmostEqual(m['omission_rate'], 1 / 192)
        self.assertEqual(m['score'], 100.)
        self.assertEqual(m['attainment'], .5)

    def test_replay_rejects_a_changed_score(self):
        a = {key: 0. for key in fresh.METRICS}
        fresh.close_metrics(a, a.copy())
        b = {**a, 'score': 1.}
        with self.assertRaisesRegex(ValueError, 'score'):
            fresh.close_metrics(a, b)

    def test_embedding_rejects_incomplete_parameters(self):
        p = self.candidate()
        p['coefficients'].pop()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            fresh.embed_parameters(model, p)


if __name__ == '__main__':
    unittest.main()
