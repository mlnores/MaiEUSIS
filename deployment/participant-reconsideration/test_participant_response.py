"""Own-state response, temporal, fairness and frozen-source checks."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reconsideration_study as study
import participant_response as response


class ResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path((study.ROOT / 'deployment/dual-participant-support/local-run.txt').read_text().strip())
        cls.data = study.old.inputs(cls.source)
        cls.who = cls.data['participants'][0]['id']
        cls.base = dict(zip(study.old.models.ARMS, [1 / 6] * 6))

    def cue(self, index=20, focus='evidence_review', task='MAB'):
        return {'index': index, 'task': task, 'focus': focus, 'untargeted_focus': response.FOCI[task][0],
                'pair': list(self.base) if task == 'MAB' else ['safe', 'risky']}

    def apply(self, processor, index=20, q=None, **extra):
        return processor.apply(index, self.base, q=[1., 0, 0, 0, 0, 0] if q is None else q,
                               counts=[4, 3, 2, 1, 0, 0], previous=0, **extra)

    def test_baseline_unchanged_without_question(self):
        for mode in response.MODES[1:]:
            p = response.Reconsideration(mode, 'MAB')
            actual, trace = self.apply(p)
            self.assertEqual(actual, self.base); self.assertIsNone(trace)

    def test_ignored_unchanged_all_modes(self):
        for mode in response.MODES:
            p = response.Reconsideration(mode, 'MAB'); d = self.cue()
            p.receive(20, d, 'targeted', 'ignored')
            kwargs = {'decision': d, 'arm': 'targeted', 'scenario': 'ignored'} if mode == 'legacy' else {}
            actual, _ = self.apply(p, **kwargs)
            self.assertEqual(actual, self.base)

    def test_zero_uptake_or_strength(self):
        for uptake, strength in ((0., .5), (.6, 0.)):
            for mode in response.MODES[1:]:
                p = response.Reconsideration(mode, 'MAB', uptake, strength)
                p.receive(20, self.cue(), 'targeted', 'review')
                self.assertEqual(self.apply(p)[0], self.base)

    def test_immediate_stops_after_choice(self):
        p = response.Reconsideration('own_immediate', 'MAB'); p.receive(20, self.cue(), 'targeted', 'review')
        self.assertNotEqual(self.apply(p)[0], self.base)
        self.assertEqual(self.apply(p, 21), (self.base, None))

    def test_exact_half_lives(self):
        for mode, half in (('own_half5', 5), ('own_half20', 20)):
            p = response.Reconsideration(mode, 'MAB'); p.receive(20, self.cue(), 'targeted', 'review')
            self.assertEqual(p.decay(20), 1.)
            self.assertEqual(p.decay(20 + half), .5)
            self.assertEqual(p.decay(20 + 2 * half), .25)
            with self.assertRaises(ValueError): p.decay(19)

    def test_evidence_recomputed_during_carryover(self):
        p = response.Reconsideration('own_half20', 'MAB'); p.receive(20, self.cue(), 'targeted', 'review')
        first, _ = self.apply(p)
        later, _ = self.apply(p, 21, [-1., 1., 0, 0, 0, 0])
        self.assertGreater(first['blue1'], first['blue2'])
        self.assertGreater(later['blue2'], later['blue1'])

    def test_new_question_replaces_focus_without_accumulating(self):
        p = response.Reconsideration('own_half20', 'MAB'); p.receive(20, self.cue(), 'targeted', 'review')
        p.receive(40, self.cue(40, 'sampling_review'), 'targeted', 'review')
        _, trace = self.apply(p, 40)
        self.assertEqual(trace['strength'], .5)
        self.assertEqual(trace['focus_weights'], {'sampling_review': 1.})

    def test_generic_focus_ignored_and_fallback_equal(self):
        for mode in response.MODES[1:]:
            for scenario in study.old.SCENARIOS:
                result = []
                for arm, focus in (('generic', 'evidence_review'), ('focus_ignored', 'sampling_review'), ('targeted', 'balanced_review')):
                    p = response.Reconsideration(mode, 'MAB'); p.receive(20, self.cue(focus=focus), arm, scenario)
                    result.append(self.apply(p)[0])
                self.assertEqual(result[0], result[1]); self.assertEqual(result[0], result[2])

    def test_no_targeted_uptake_or_processing_bonus(self):
        for arm in study.old.ARMS:
            p = response.Reconsideration('own_half5', 'MAB'); p.receive(20, self.cue(), arm, 'review')
            _, trace = self.apply(p)
            self.assertEqual(trace['uptake'], .6); self.assertEqual(trace['strength'], .5)
            self.assertAlmostEqual(sum(trace['focus_weights'].values()), 1.)

    def test_repetition_can_encourage_switching(self):
        low = response.mab_signals([-1, 1, 1, 1, 1, 1], [1] * 6, 0)['repetition_review']
        high = response.mab_signals([1, -1, -1, -1, -1, -1], [1] * 6, 0)['repetition_review']
        self.assertLess(low[0], low[1]); self.assertGreater(high[0], high[1])

    def test_sampling_balances_novelty_and_estimated_disadvantage(self):
        signals = response.mab_signals([0] * 6, [0, 30, 30, 30, 30, 30], None)
        self.assertGreater(signals['sampling_review'][0], signals['sampling_review'][1])
        worse = response.mab_signals([-2, 2, 2, 2, 2, 2], [0, 30, 30, 30, 30, 30], None)
        self.assertLess(worse['sampling_review'][0], signals['sampling_review'][0])

    def test_no_assistant_values_or_hidden_truth_are_used(self):
        d = self.cue(); poisoned = dict(d, signals={'evidence_review': [999] * 6},
                                      quality=[999] * 6, target_score=9999, hidden_rewards=[200] * 6)
        results = []
        for cue in (d, poisoned):
            p = response.Reconsideration('own_immediate', 'MAB'); p.receive(20, cue, 'targeted', 'review')
            results.append(self.apply(p))
        self.assertEqual(results[0], results[1])

    def test_fixed_scales_preserve_magnitude(self):
        a = response.mab_signals([.1, 0, 0, 0, 0, 0], [1] * 6, None)['evidence_review']
        b = response.mab_signals([1., 0, 0, 0, 0, 0], [1] * 6, None)['evidence_review']
        study.np.testing.assert_allclose(b, a * 10)

    def test_bounded_normalized_probabilities(self):
        for mode in response.MODES[1:]:
            p = response.Reconsideration(mode, 'MAB'); p.receive(20, self.cue(), 'targeted', 'review')
            values, trace = self.apply(p, q=[2., -2, -2, -2, -2, -2])
            self.assertAlmostEqual(sum(values.values()), 1.)
            self.assertTrue(all(v > 0 for v in values.values()))
            self.assertTrue(all(abs(v) <= 1 for v in trace['signal']))
        with self.assertRaises(ValueError): response.mab_signals([float('nan')] * 6, [1] * 6, None)

    def test_tbs_uses_displayed_gap_with_multiplier(self):
        event = {'points': 100, 'target': 200, 'multiplier': 2., 'remaining': 3,
                 'options': [{'id': 'safe', 'amount': 100, 'probability': .9}, {'id': 'risky', 'amount': 265, 'probability': .35}]}
        values = response.tbs_signals(event)
        study.np.testing.assert_array_equal(values['target_gap_review'], [0., 0.])
        p = response.Reconsideration('own_half5', 'TBS')
        p.receive(20, self.cue(task='TBS', focus='expected_gain_review'), 'targeted', 'review')
        actual, _ = p.apply(20, {'safe': .5, 'risky': .5}, event=event)
        self.assertAlmostEqual(sum(actual.values()), 1.)

    def test_incremental_forecast_exactly_matches_original(self):
        history = self.data['public'][self.who]['TBS']
        forecast = response.ContextForecast(history)
        spec = self.data['private'][self.who]['TBS']
        actor = study.old.previous.TBSActor('state_ridge10', spec['parameters'], spec['omission'], 'context-equivalence', 'context')
        for _ in range(192):
            event = actor.evaluation()
            original = study.old.policy.observer.forecast('TBS', [history], actor.history, event)['probabilities']
            mass = original['safe'] + original['risky']; expected = {a: original[a] / mass for a in ('safe', 'risky')}
            self.assertEqual(forecast.predict(event), expected)
            actor.step(); forecast.observe(actor.history[-1])

    def test_invalid_mode_and_question_rejected(self):
        with self.assertRaises(ValueError): response.Reconsideration('unknown', 'MAB')
        p = response.Reconsideration('own_half5', 'MAB')
        with self.assertRaises(ValueError): p.receive(21, self.cue(), 'targeted', 'review')

    def test_freezing_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'run'; study.prepare(root, self.source, engineering=True)
            m = study.load(root)
            changed = copy.deepcopy(study.implementation()); changed['experiment']['participant_response.py'] = 'changed'
            with patch.object(study, 'implementation', return_value=changed):
                with self.assertRaises(ValueError): study.load(root)
            p = root / 'inputs/private.json'; data = study.read(p); data[self.who]['MAB']['score']['weight'] = .99; study.write(p, data)
            with self.assertRaises(ValueError): study.load(root)
            self.assertEqual(m['configuration']['generators'], ['score_moderate'])


if __name__ == '__main__':
    unittest.main()
