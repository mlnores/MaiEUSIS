import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import repeated_socratic_pilot as study
from socratic_prototype import repeated_socratic as policy
from socratic_prototype.reconstruction import mab_dynamic, tbs_structure
from test_mab_dynamic import history as mab_history


def inputs():
    prior = mab_dynamic.default_prior([mab_history()])
    fits = {v: {'population': mab_dynamic.GLOBAL_DEFAULT, 'actors': {'person': {'parameters': {k: prior[k] for k in mab_dynamic.names(v)}}}} for v in ('H', 'OH')}
    legacy = dict(intercept=0., coefficients=[0.] * 7, means=[0.] * 7, scales=[1.] * 7)
    human, _ = tbs_structure.simulate(legacy, 'legacy', 'repeated-human', 0.)
    goal_names = list(tbs_structure.feature_names('goal_pair')) + ['previous_risky_x_gain']
    candidate = dict(features=goal_names, intercept=0., coefficients=[0.] * len(goal_names), means=[0.] * len(goal_names), scales=[1.] * len(goal_names))
    long = [dict(index=i, trial_id='observed_' + str(i), choice='blue1' if i % 2 else 'blue2', outcome=100., timed_out=False, response_ms=700.) for i in range(1, 201)]
    data = {'histories.json': {'MAB': {'person': long, 'other': long}, 'TBS': {'person': human, 'other': human}},
            'TBS-actors.json': {'person': {'legacy': legacy, 'state_ridge10': candidate, 'omission': .01}},
            **{f'MAB-{v}-full.json': f for v, f in fits.items()}}
    cfg = {'seed': 'repeated-tests', 'slots': {'MAB': list(policy.slots(200)), 'TBS': list(policy.slots(192))},
           'historical_cutoffs': {'MAB': 150, 'TBS': 128}, 'shuffled_history_donors': {'person': 'other'},
           'receptiveness': .6, 'processing_strength': .5}
    return data, cfg


class RepeatedSocraticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.cfg = inputs()

    def test_delivery_is_ten_fixed_slots_for_both_full_tasks(self):
        self.assertEqual(policy.slots(200), tuple(range(20, 201, 20)))
        self.assertEqual(policy.slots(192), (19, 38, 58, 77, 96, 115, 134, 154, 173, 192))
        with self.assertRaises(ValueError):
            policy.slots(24)

    def test_private_fields_and_profile_labels_do_not_enter_the_public_decision(self):
        actor = study.actor_for(self.data, 'person', 'TBS', 'state_ridge10', 'boundary', 'boundary')
        for _ in range(18):
            actor.step()
        event = actor.evaluation()
        historical = self.data['histories.json']['TBS']['person'][:128]
        current = actor.history
        poison = lambda rows: [{**r, 'profile': 'winner', 'actor_parameters': {'beta': 999}, 'latent_state': 1, 'future_outcome': 99999} for r in rows]
        changed_event = {**event, 'hidden_probabilities': [1., 0.], 'actor_parameters': {'beta': 999}, 'future_outcome': 99999,
                         'options': [{**o, 'private_value': 99999} for o in event['options']]}
        a = policy.decide('TBS', [historical], current, event, 'fixed')
        b = policy.decide('TBS', [poison(historical)], poison(current), changed_event, 'fixed')
        self.assertEqual(a, b)

    def test_current_or_future_response_is_rejected(self):
        actor = study.actor_for(self.data, 'person', 'TBS', 'legacy', 'future-boundary', 'boundary')
        event = actor.evaluation()
        with self.assertRaisesRegex(ValueError, 'Current/future'):
            policy.decide('TBS', [self.data['histories.json']['TBS']['person'][:128]],
                          [dict(index=event['index'], choice='safe', outcome=100, timed_out=False)], event, 'key')

    def test_response_controls_and_equal_budget_are_explicit(self):
        d = {'pair': ['safe', 'risky'], 'signals': {'one': {'safe': 1., 'risky': -1.},
             'two': {'safe': -1., 'risky': 1.}, 'three': {'safe': 0., 'risky': 0.}}, 'focus': 'one', 'untargeted_focus': 'two'}
        base = {'safe': .5, 'risky': .5}
        generic = policy.response(base, d, 'generic', 'review')
        target = policy.response(base, d, 'targeted', 'review')
        self.assertEqual(generic, policy.response(base, d, 'focus_ignored', 'review'))
        self.assertGreater(target['safe'], generic['safe'])
        self.assertLess(policy.response(base, d, 'targeted', 'misdirected')['safe'], generic['safe'])
        self.assertEqual(policy.response(base, d, 'targeted', 'ignored'), base)
        self.assertEqual(policy.response(base, d, 'targeted', 'review', strength=0.), base)
        self.assertAlmostEqual(sum(target.values()), 1.)
        self.assertEqual(set(target), set(base))

    def test_same_ordered_two_choice_criteria_keep_their_different_magnitudes(self):
        event = dict(points=400, target=700, remaining=3,
                     options=[dict(id='safe', amount=100, probability=.9), dict(id='risky', amount=200, probability=.35)])
        signals = policy.bounded_signals('TBS', [], event, dict(safe=.8, risky=.4))
        self.assertAlmostEqual(signals['target_gap_review']['safe'], .4)
        self.assertAlmostEqual(signals['expected_gain_review']['safe'], .1)
        d = dict(pair=['safe','risky'], signals=signals, focus='target_gap_review', untargeted_focus='pressure_review')
        base = dict(safe=.5, risky=.5)
        self.assertNotEqual(policy.response(base, d, 'generic', 'review'), policy.response(base, d, 'targeted', 'review'))
        self.assertTrue(all(-1 <= v <= 1 for component in signals.values() for v in component.values()))

    def test_later_cues_use_the_actual_sequential_assisted_prefix(self):
        result = study.run_session(self.data, self.cfg, 'person', 0, 'TBS', 'state_ridge10', 'targeted', 'review')
        self.assertEqual(len(result['trials']), 192)
        self.assertEqual(len(result['cues']), 10)
        for cue in result['cues']:
            observed = [r for r in result['trials'] if r['index'] < cue['index']]
            self.assertEqual(cue['decision']['current_digest'], policy.digest(observed))

    def test_complete_ignored_and_focus_ignored_controls_match(self):
        for task, variant in (('MAB', 'OH'), ('TBS', 'state_ridge10')):
            a = study.run_session(self.data, self.cfg, 'person', 0, task, variant, 'A', 'unassisted')
            ignored = study.run_session(self.data, self.cfg, 'person', 0, task, variant, 'targeted', 'ignored')
            generic = study.run_session(self.data, self.cfg, 'person', 0, task, variant, 'generic', 'review')
            focus_ignored = study.run_session(self.data, self.cfg, 'person', 0, task, variant, 'focus_ignored', 'review')
            self.assertEqual(a['trajectory_sha256'], ignored['trajectory_sha256'])
            self.assertEqual(generic['trajectory_sha256'], focus_ignored['trajectory_sha256'])
            self.assertEqual([c['index'] for c in generic['cues']], [c['index'] for c in focus_ignored['cues']])

    def test_zero_strength_repeated_reviews_replay_A(self):
        cfg = {**self.cfg, 'processing_strength': 0.}
        a = study.run_session(self.data, cfg, 'person', 1, 'MAB', 'H', 'A', 'unassisted')
        t = study.run_session(self.data, cfg, 'person', 1, 'MAB', 'H', 'targeted', 'review')
        self.assertEqual(a['trajectory_sha256'], t['trajectory_sha256'])

    def test_person_first_aggregation_uses_final_outcomes_not_slot_effect_sums(self):
        actors = [dict(id='one', original_profile=study.PROFILES[0]), dict(id='two', original_profile=study.PROFILES[1])]
        manifest = dict(sha256='scope', configuration=dict(repeats=2), limits=[])
        def job(path):
            who, repeat = path.name.split('-r')
            repeat = int(repeat.split('.')[0])
            effect = (1 + 2 * repeat) if who == 'one' else (-3 - 2 * repeat)
            sessions = []
            for task, variant in study.TASK_VARIANTS:
                sessions.append(dict(task=task, actor_variant=variant, arm='A', scenario='unassisted', metrics=dict(primary=0., score=0.)))
                for scenario in policy.SCENARIOS:
                    for arm in policy.ARMS:
                        value = effect if arm == 'targeted' else 0.
                        sessions.append(dict(task=task, actor_variant=variant, arm=arm, scenario=scenario, metrics=dict(primary=value, score=value)))
            return dict(manifest_sha256='scope', result=dict(sessions=sessions, coverage={}))
        with patch.object(study, 'load', return_value=(manifest, actors)), patch.object(study, 'read_job', side_effect=job):
            out = study.summarize(Path('unused'), False)
        g = next(g for g in out['groups'] if g['task']=='MAB' and g['actor_variant']=='H' and g['scenario']=='review' and g['contrast']=='targeted-generic' and g['profile']=='all')
        self.assertEqual(g['mean_effect'], -1.)
        self.assertEqual(g['actors'], 2)
        self.assertEqual((g['better'],g['worse']),(1,1))


if __name__ == '__main__':
    unittest.main()
