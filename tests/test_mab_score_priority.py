from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_score_priority_models as policy
import mab_score_priority_simulation as sim
from socratic_prototype.reconstruction import mab_structure as actor


class ScorePriorityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior=actor.default_prior([[{'response_ms':700.,'timed_out':False}]]);cls.p={k:prior[k] for k in actor.names('H')};cls.p.update(rt_location=-.4,log_rt_scale=-1.,rt_conflict=.2);cls.theta=np.linspace(-.15,.2,36);cls.mask=[True]*200;cls.random=sim.streams(actor,'score-priority-unit',4);cls.heads=[-3.,-2.]

    def test_native_all_anchor_paths_match_vector_and_scalar(self):
        candidates=[(a,w) for a in range(6) for w in (0.,.25,.7,.99)];scores,choices=policy.scores(self.p,self.theta,self.random,policy.environment(self.random,*self.heads),candidates,True)
        for i,(a,w) in enumerate(candidates):
            arrays=sim.simulate(actor,self.p,*self.heads,self.theta,a,w,self.random,self.mask);np.testing.assert_array_equal(scores[i],arrays['outcomes'].sum(axis=1));np.testing.assert_array_equal(choices[i],arrays['choices'])
            if a in (0,5):sim.checks(actor,self.p,*self.heads,self.theta,a,w,self.random,self.mask,arrays)

    def test_zero_mixture_exactly_preserves_source_arrays(self):
        source=policy.original.simulate(actor,self.p,*self.heads,'duration_member',self.theta,self.random,self.mask)
        for anchor in range(6):
            arrays=sim.simulate(actor,self.p,*self.heads,self.theta,anchor,0.,self.random,self.mask)
            for k in source:np.testing.assert_array_equal(source[k],arrays[k])

    def test_normalization_caps_and_finite_choice_loss(self):
        base=np.arange(1,7,dtype=float);base/=base.sum()
        for a in range(6):
            for w in (0.,.25,.5,.99):
                mixed=policy.mixture(base,a,w);self.assertAlmostEqual(mixed.sum(),1.);self.assertTrue(np.all(mixed>0));self.assertAlmostEqual(mixed[a],(1-w)*base[a]+w)

    def test_selection_objectives_and_ties(self):
        candidates=[(0,0.),(1,.25),(2,.5),(3,.99)];draws=np.array([[0,1000],[500,500],[490,510],[500,500]])
        self.assertEqual(policy.select(candidates,draws,500,'mild')[0],0)
        self.assertEqual(policy.select(candidates,draws,500,'score_run')[0],1)
        for v in policy.VARIANTS:
            index,_=policy.select(candidates,draws,500,v);self.assertLessEqual(candidates[index][1],policy.CAPS[v])

    def test_calibration_replays_and_target_changes_do_not_change_streams(self):
        first=policy.calibrate(self.p,self.theta,self.random,self.heads,8000);second=policy.calibrate(self.p,self.theta,self.random,self.heads,8000);self.assertEqual(first,second)
        for v,fit in first['fits'].items():self.assertLessEqual(fit['weight'],policy.CAPS[v]);self.assertEqual(first['candidates'][fit['candidate_index']],[fit['anchor'],fit['weight']])


if __name__=='__main__':unittest.main()
