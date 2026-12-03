import copy
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_window_observer as obs
import mab_window_simulation as sim
from socratic_prototype.reconstruction import mab_structure as model


class WindowObserverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior=model.default_prior([[{'response_ms':700.,'timed_out':False}]]);cls.p={k:prior[k] for k in model.names('H')};cls.p.update(rt_location=-.4,log_rt_scale=-1.,rt_conflict=.2)
        cls.random=sim.streams(model,'window-observer-unit',4);cls.mask=[True]*200
        cls.base=sim.original.simulate(model,cls.p,-4.,-2.,cls.random,cls.mask);cls.history=sim.original.history(model,cls.base,0)

    def test_calendar_boundaries_and_past_only_warmup(self):
        self.assertEqual([obs.period(t) for t in (25,26,100,101,150,151,175,176)],['outside','early','early','outside','outside','late','late','outside'])
        trace=obs.trace(model,self.history,self.p,[.3,.1],'window_correction')
        self.assertTrue(all(not r['flagged'] and not r['applied'] for r in trace[:8]))
        self.assertTrue(all(not r['applied'] for r in trace if r['period']=='outside'))

    def test_current_and_future_outcomes_cannot_enter_current_decision(self):
        original=obs.trace(model,self.history,self.p,[.3,.1],'window_correction');changed=copy.deepcopy(self.history)
        for row in changed[70:]:row.update(choice='red3',outcome=200,timed_out=False,choice_eligible=True,model_eligible=True)
        updated=obs.trace(model,changed,self.p,[.3,.1],'window_correction')
        for key in ('probabilities','features','flagged','applied'):self.assertEqual([r[key] for r in original[:71]],[r[key] for r in updated[:71]])

    def test_minimum_evidence_and_reward_alone_cannot_trigger(self):
        observer=obs.Observer();uniform=np.full(6,1/6)
        for i in range(1,7):observer.observe({'index':i,'choice':model.ARMS[i-1],'outcome':200,'timed_out':False,'choice_eligible':True,'model_eligible':True},model.ARMS,uniform,np.zeros(6))
        self.assertFalse(observer.predict(7)['flagged'])
        record={'flagged':False,'period':'early','features':np.full((6,2),100).tolist()}
        p,shift,applied=obs.correct(uniform,record,[2,2],'window_correction');np.testing.assert_array_equal(p,uniform);self.assertFalse(applied)

    def test_gain_gradient_and_signed_bounded_corrections(self):
        x,offset,y=obs.training(model,{'p':self.history},{'p':self.p},['p'],150);theta=np.array([.2,-.15])
        value,gradient=obs.objective(theta,x,offset,y);numeric=approx_derivative(lambda a:obs.objective(a,x,offset,y)[0],theta).ravel();np.testing.assert_allclose(gradient,numeric,atol=1e-6)
        record={'flagged':True,'period':'early','features':np.array([[10,-10],[-10,10],[3,-4],[4,-3],[2,-1],[-1,2]]).tolist()}
        p,shift,_=obs.correct(np.full(6,1/6),record,[2,-2],'window_correction');self.assertTrue(np.all(np.abs(shift)<=1));self.assertAlmostEqual(p.sum(),1.)

    def test_matched_gains_agree_in_windows_on_the_same_observed_history(self):
        base=obs.trace(model,self.history,self.p,[0,0],'observe_only');window=obs.apply_records(base,self.p,[.4,-.2],'window_correction');always=obs.apply_records(base,self.p,[.4,-.2],'always_correction')
        scalar=obs.trace(model,self.history,self.p,[.4,-.2],'window_correction')
        for w,a,s in zip(window,always,scalar):
            self.assertEqual(w['probabilities'],s['probabilities'])
            if w['period']!='outside':self.assertEqual(w['probabilities'],a['probabilities'])

    def test_scalar_batch_and_exact_observation_only_source_controls(self):
        arrays={}
        for variant in obs.VARIANTS:
            arrays[variant]=sim.simulate(model,self.p,-4.,-2.,[.4,-.2],variant,self.random,self.mask);sim.checks(model,self.p,-4.,-2.,[.4,-.2],variant,self.random,self.mask,arrays[variant])
        for k in self.base:np.testing.assert_array_equal(arrays['baseline'][k],self.base[k])
        for k in arrays['baseline']:np.testing.assert_array_equal(arrays['baseline'][k],arrays['observe_only'][k])
        for k in self.base:np.testing.assert_array_equal(arrays['window_correction'][k][:,:25],self.base[k][:,:25])
        zero=sim.simulate(model,self.p,-4.,-2.,[0.,0.],'always_correction',self.random,self.mask)
        for k in self.base:np.testing.assert_array_equal(zero[k],self.base[k])
        self.assertTrue(np.any(arrays['window_correction']['applied']))
        self.assertTrue(np.any(arrays['always_correction']['applied'][:,100:150]))
        for variant in obs.VARIANTS:np.testing.assert_array_equal(arrays[variant]['choices']<0,arrays['baseline']['choices']<0)


if __name__=='__main__':unittest.main()
