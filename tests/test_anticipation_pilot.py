import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import anticipation_pilot as p
from test_switching_pilot import inputs
from test_switching_support import actor


class AnticipationPilotTest(unittest.TestCase):
    def test_ignored_distribution_is_exact_private_baseline_not_rounded_mixture(self):
        a=actor('OH');a.step();original=a.state.predict(2)['choices']
        actual=p.probabilities(a,'MAB',{},'socratic_targeted','ignored')
        self.assertEqual(original.tolist(),actual.tolist())

    def test_yoked_dose_is_identical_and_independent_of_outcomes(self):
        rows=[dict(task='MAB',actor_variant='H',index=i,delivered=True,gates=dict(common=True,anticipation=i%3==0),effects=[dict(final_primary=i)]) for i in range(10)]
        other=copy.deepcopy(rows)
        for r in other:r['effects'][0]['final_primary']*= -10000
        p.apply_yoke(rows,'who',0);p.apply_yoke(other,'who',0)
        self.assertEqual([r['gates'] for r in rows],[r['gates'] for r in other])
        self.assertEqual(sum(r['gates']['anticipation'] for r in rows),sum(r['gates']['yoked_count'] for r in rows))

    def test_manifest_binds_new_runner_and_source_inputs(self):
        with tempfile.TemporaryDirectory() as td,patch.object(p,'implementation',return_value={'new-runner':'pinned'}),patch.object(p.base,'implementation',return_value={'base':'pinned'}):
            root=Path(td);inputs(root/'inputs');p.prepare(root/'out',root/'inputs',True)
            m,_=p.load(root/'out');self.assertEqual(m['version'],p.VERSION)
            with patch.object(p,'implementation',return_value={'new-runner':'changed'}):
                with self.assertRaisesRegex(ValueError,'Frozen code'):p.load(root/'out')
            path=root/'out/inputs/observations.json';path.write_text(path.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'Frozen input'):p.load(root/'out')

    def test_skipped_anchors_remain_in_scheduled_denominator(self):
        actors=[dict(id=x,original_profile=p.base.PROFILES[i]) for i,x in enumerate(('one','two'))]
        manifest=dict(sha256='fixed',engineering=True,configuration=dict(repeats=2))
        def read_job(path):
            who=path.name.split('-r')[0];anchors=[]
            for task,variant in (('MAB','H'),('MAB','OH'),('TBS','legacy')):
                for slot in range(2):
                    active=who=='two' or slot==0;delta=2 if who=='one' else -2
                    effects=[]
                    for arm in p.policy.ARMS:
                        for scenario in p.policy.SCENARIOS:
                            effects.append(dict(arm=arm,scenario=scenario,**{k+'_minus_A':delta if arm=='socratic_targeted' else 0 for k in ('expected_immediate_gain','immediate_gain','final_primary')}))
                    anchors.append(dict(task=task,actor_variant=variant,index=slot+1,forecast={},effects=effects,
                                        gates={g:active for g in p.GATES},observed_A_choice='safe'))
            return p.seal(dict(manifest_sha256='fixed',anchors=anchors))
        with patch.object(p,'load',return_value=(manifest,actors)),patch.object(p,'read_gz',side_effect=read_job):
            result=p.summarize(Path('unused'),False)
        select=lambda r:r['task']=='MAB' and r['actor_variant']=='H' and r['gate']=='common' and r['scenario']=='review' and r['arm']=='socratic_targeted' and r['metric']=='final_primary'
        rr=[r for r in result['individual'] if select(r)]
        self.assertEqual([r['mean_effect'] for r in rr],[1.,-2.])
        group=next(r for r in result['groups'] if select(r) and r['profile']=='all')
        self.assertEqual(group['mean_effect'],-.5)


if __name__=='__main__':unittest.main()
