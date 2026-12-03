"""Boundary, original-sampler and recovery checks for the new study."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import dual_participant_support as study
import dual_participant_summary as summary


class DualParticipantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.input_dir = study.HERE / 'inputs'
        study.validate_inputs(cls.input_dir)
        cls.data = {name: study.read(cls.input_dir / (name + '.json'))
                    for name in ('participants', 'public', 'private', 'observers', 'validation')}
        cls.fixtures = [next(p['id'] for p in cls.data['participants'] if p['original_profile'] == group and p['provenance']['split'] == 'development')
                        for group in study.helper.PROFILES]
        cls.who = cls.fixtures[0]

    def test_retained_cohort_and_prefix_boundaries(self):
        self.assertEqual(len(self.data['participants']), 60)
        for person in self.data['participants']:
            who = person['id']
            self.assertNotIn(person['provenance']['source_id'], ('E002', 'E003'))
            self.assertEqual(len(self.data['public'][who]['MAB']), 150)
            self.assertEqual(len(self.data['public'][who]['TBS']), 128)
            self.assertLessEqual(self.data['private'][who]['MAB']['score']['weight'], .5)
            for spec in self.data['observers'][who].values():
                self.assertEqual(spec['fit_prefix'], 150)
                self.assertNotIn(who, spec['training_ids'])
                self.assertEqual(len(spec['training_ids']), 48)
                self.assertNotIn('score', spec)

    def test_original_human_forecasts_reproduced(self):
        for who in self.fixtures:
            records = study.human_predictions(self.data, who)
            for result in records.values():
                self.assertLess(result['maximum_probability_error_vs_archive'], 1e-11)
                self.assertGreater(result['n'], 0)

    def test_observer_rejects_participant_specification(self):
        with self.assertRaisesRegex(ValueError, 'prefix-150'):
            study.models.Predictor(self.data['private'][self.who]['MAB'], 'member')
        spec = copy.deepcopy(self.data['observers'][self.who]['member'])
        spec['target_score'] = 9999
        with self.assertRaisesRegex(ValueError, 'prefix-150'):
            study.models.Predictor(spec, 'member')

    def test_public_projection_discards_private_and_future_fields(self):
        row = dict(self.data['public'][self.who]['MAB'][0], target_score=9999,
                   anchor=4, hidden_probability=.99, future_outcome=200)
        self.assertFalse(set(row) & {'target_score', 'anchor', 'hidden_probability', 'future_outcome'}
                         & set(study.models.public_row(row)))

    def test_prediction_idempotent_and_copy_isolated(self):
        spec = copy.deepcopy(self.data['observers'][self.who]['combined_always'])
        predictor = study.models.Predictor(spec, 'combined_always')
        p = predictor.predict()
        spec['coefficients'][0] += 100
        self.assertTrue(study.np.array_equal(p, predictor.predict()))
        predictor.observe(self.data['public'][self.who]['MAB'][0])
        self.assertEqual(predictor.index, 1)
        self.assertNotEqual(predictor.spec['coefficients'][0], spec['coefficients'][0])
        with self.assertRaisesRegex(ValueError, 'Out-of-order'):
            predictor.observe(self.data['public'][self.who]['MAB'][0])

    def test_zero_weight_and_private_anchor(self):
        spec = copy.deepcopy(self.data['private'][self.who]['MAB'])
        spec['score']['weight'] = 0.
        a = study.models.Participant(spec, 'member', 'test-zero', 'test')
        b = study.models.Participant(spec, 'score_moderate', 'test-zero', 'test')
        for _ in range(30):
            self.assertEqual(a.baseline(), b.baseline())
            self.assertEqual(a.step(), b.step())
        spec['score']['weight'] = .5
        spec['score']['anchor'] = 5
        c = study.models.Participant(spec, 'score_moderate', 'test-anchor', 'test')
        self.assertAlmostEqual(c.baseline()['red3'], .5 + .5 / 6)

    def test_original_unassisted_mab_samplers(self):
        cfg = {'seed': 'dual-unit', 'donors': {}, 'slots': {'MAB': list(study.policy.slots(200))}}
        for generator in study.models.GENERATORS:
            session = study.run_session(self.data, cfg, self.who, 0, 'MAB', generator, 'combined_always', 'A', 'unassisted')
            study.check_reference(self.data, cfg, self.who, 0, 'MAB', generator, session)
            self.assertEqual(len(session['trials']), 200)
            self.assertEqual(session['cues'], [])
            self.assertEqual(len(session['shadow_events']), 10)

    def test_original_unassisted_tbs_sampler(self):
        cfg = {'seed': 'dual-unit', 'donors': {}, 'slots': {'TBS': list(study.policy.slots(192))}}
        session = study.run_session(self.data, cfg, self.who, 0, 'TBS', 'state_ridge10', 'contextual', 'A', 'unassisted')
        study.check_reference(self.data, cfg, self.who, 0, 'TBS', 'state_ridge10', session)
        self.assertEqual(len(session['trials']), 192)

    def test_public_decision_and_response_controls(self):
        actor = study.models.Participant(self.data['private'][self.who]['MAB'], 'member', 'public-test', 'test')
        for _ in range(19):
            actor.step()
        p = dict(zip(study.models.ARMS, [1 / 6] * 6))
        d = study.models.decision('MAB', self.data['public'][self.who]['MAB'], actor.history, actor.evaluation(), 'test', p)
        self.assertFalse(d['evidence']['gate_changes_delivery'])
        self.assertFalse(d['evidence']['shadow_intervene'])
        base = actor.baseline()
        for arm in study.ARMS:
            self.assertEqual(study.policy.response(base, d, arm, 'ignored'), base)
        for scenario in study.SCENARIOS:
            self.assertEqual(study.policy.response(base, d, 'focus_ignored', scenario),
                             study.policy.response(base, d, 'generic', scenario))
        poisoned = [dict(r, private_q=[999] * 6, future=999) for r in actor.history]
        d2 = study.models.decision('MAB', self.data['public'][self.who]['MAB'], poisoned, actor.evaluation(), 'test', p)
        self.assertEqual(d, d2)

    def test_common_slots_and_design_size(self):
        self.assertEqual(list(study.policy.slots(200)), list(range(20, 201, 20)))
        self.assertEqual(len(study.policy.slots(192)), 10)
        self.assertEqual((2 * 2 + 1) * (1 + len(study.ARMS) * len(study.SCENARIOS)), 80)
        self.assertEqual((64 * 200 + 16 * 192) * 60 * 6, 5713920)

    def test_score_prediction_excludes_omission(self):
        p = {'safe': .75, 'risky': .25}
        self.assertIsNone(study.models.score_prediction(p, {'timed_out': True}, tuple(p)))
        r = study.models.score_prediction(p, {'timed_out': False, 'choice': 'safe'}, tuple(p))
        self.assertAlmostEqual(r['brier'], .125)
        self.assertEqual(r['correct'], 1)

    def test_person_bootstrap_is_paired_and_deterministic(self):
        a = summary.effect([1., -1., 0.])
        self.assertEqual(a, summary.effect([1., -1., 0.]))
        self.assertEqual((a['better'], a['worse'], a['tied']), (1, 1, 1))

    def test_checkpoint_seal(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'job.json.gz'
            study.write_job(path, {'manifest_sha256': 'x', 'result': {'a': [1, 2]}})
            self.assertEqual(study.read_job(path)['result']['a'], [1, 2])
            changed = study.read_job(path)
            changed['result']['a'][0] = 9
            with self.assertRaisesRegex(ValueError, 'seal'):
                study.checked(changed)

    def test_changed_input_and_mode_reject_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'run'
            study.prepare(root, self.input_dir, engineering=True)
            study.load(root)
            command = [sys.executable, '-B', str(ROOT / 'scripts/dual_participant_support.py'), '--stage', 'summarize', '--output-dir', str(root)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('mode mismatch', result.stderr)
            data = study.read(root / 'inputs/public.json')
            data[self.who]['MAB'][0]['outcome'] += 100
            study.write(root / 'inputs/public.json', data)
            with self.assertRaisesRegex(ValueError, 'Changed packaged input'):
                study.load(root)


if __name__ == '__main__':
    unittest.main()
