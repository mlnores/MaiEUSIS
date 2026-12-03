import copy
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_set_models as sets
import mab_set_simulation as sim
from socratic_prototype.reconstruction import mab_structure as model


def row(i,a,r):return {'index':i,'choice':a,'outcome':r,'timed_out':False,'choice_eligible':True,'model_eligible':True,'response_ms':700.}


class SetPersistenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior=model.default_prior([[{'response_ms':700.,'timed_out':False}]]);cls.p={k:prior[k] for k in model.names('H')};cls.p.update(rt_location=-.4,log_rt_scale=-1.,rt_conflict=.2)
        cls.random=sim.streams(model,'set-persistence-unit',4);cls.mask=[True]*200;cls.base=sim.original.simulate(model,cls.p,-4.,-2.,cls.random,cls.mask);cls.history=sim.original.history(model,cls.base,0)

    def test_set_is_frozen_before_next_choice_and_exit_is_not_relabelled(self):
        h=[row(1,'blue1',100),row(2,'blue2',100),row(3,'red1',200),row(4,'blue2',100)];states=sets.states(model,h)
        self.assertEqual(states[2]['masks'][1],3);self.assertFalse(states[2]['masks'][1]&(1<<3));self.assertEqual(states[3]['masks'][1],(1<<1)|(1<<3))

    def test_unordered_membership_preserves_runs_and_caps_at_three(self):
        s=sets.Sets()
        for i,a in enumerate(('blue1','blue2','blue1','blue2','blue1'),1):s.observe(row(i,a,100),model.ARMS)
        self.assertEqual(s.masks[1],3);self.assertEqual(s.runs[1],3);self.assertEqual(s.runs[0],1)
        s.observe(row(6,'blue2',0),model.ARMS);self.assertEqual(s.runs[1],0)
        for i,a in enumerate(('blue1','blue2','blue1'),7):s.observe(row(i,a,-100),model.ARMS)
        self.assertEqual(s.runs[1],-3)

    def test_timeouts_invalid_choices_and_twenty_trial_expiry(self):
        s=sets.Sets();s.observe(row(1,'blue2',100),model.ARMS)
        for i in range(2,21):s.observe(row(i,'blue1',100),model.ARMS)
        self.assertEqual(s.masks[1],3);s.observe(row(21,'blue1',100),model.ARMS);self.assertEqual(s.masks[1],0)
        s.observe({**row(22,'NO_RESPONSE',-200),'timed_out':True,'choice_eligible':False,'model_eligible':False},model.ARMS);self.assertEqual(s.masks,[0]*3)
        s.observe(row(23,'blue1',100),model.ARMS);s.observe({**row(24,'blue2',100),'model_eligible':False},model.ARMS);self.assertEqual(s.runs,[0]*3)

    def test_current_and_future_feedback_cannot_enter_current_features(self):
        a=sets.states(model,self.history);changed=copy.deepcopy(self.history)
        for r in changed[70:]:r.update(choice='red3',outcome=200,timed_out=False,choice_eligible=True,model_eligible=True)
        b=sets.states(model,changed);self.assertEqual(a[:71],b[:71])
        later=copy.deepcopy(self.history)
        for r in later[100:]:r.update(choice='red3',outcome=200,timed_out=False,choice_eligible=True,model_eligible=True)
        data=sets.design(model,self.history,100,self.p,'streak');c=sets.design(model,later,100,self.p,'streak');np.testing.assert_array_equal(data['x'],c['x']);np.testing.assert_array_equal(data['base'],c['base'])

    def test_convex_objective_gradient_and_inactive_columns_shrink_to_prior(self):
        for variant in sets.VARIANTS[1:]:
            d=sets.design(model,self.history,150,self.p,variant);n=len(sets.names(variant));theta=np.linspace(-.15,.2,n);prior=np.full(n,.02);x=d['x'][d['eligible']];off=np.log(d['base'][d['eligible']]);y=d['actions'][d['eligible']]
            value,g=sets.objective(theta,x,off,y,prior,.25);numeric=approx_derivative(lambda z:sets.objective(z,x,off,y,prior,.25)[0],theta).ravel();np.testing.assert_allclose(g,numeric,atol=2e-6)
            H=sets.hessian(theta,x,off,.25);numeric_H=approx_derivative(lambda z:sets.objective(z,x,off,y,prior,.25)[1],theta);np.testing.assert_allclose(H,numeric_H,atol=2e-6);self.assertGreater(np.linalg.eigvalsh(H).min(),0)
            xzero=d['x'].copy();xzero[:,:,-1]=0;f=sets.fit(xzero,d['base'],d['actions'],d['eligible'],prior,.25);self.assertAlmostEqual(f['coefficients'][-1],prior[-1],delta=1e-10)

    def test_zero_effect_and_last_outcome_nest_inside_streak(self):
        d=sets.design(model,self.history,200,self.p,'streak');np.testing.assert_array_equal(sets.probabilities(d,np.zeros(21)),d['base'])
        theta=np.linspace(-.2,.3,9);full=np.zeros(21);full[:3]=theta[:3]
        for k in range(3):full[3+6*k:3+6*k+3]=theta[3+2*k];full[3+6*k+3:3+6*k+6]=theta[4+2*k]
        short=sets.design(model,self.history,200,self.p,'last_outcome');np.testing.assert_allclose(sets.probabilities(d,full),sets.probabilities(short,theta),atol=1e-14)

    def test_nested_set_masses_are_coherent(self):
        d=sets.design(model,self.history,200,self.p,'streak');p=sets.probabilities(d,np.linspace(-.5,.5,21))
        for probs,s in zip(p,d['states']):
            masses=[sum(probs[a] for a in range(6) if mask&(1<<a)) for mask in s['masks'] if mask]
            self.assertTrue(all(a<=b+1e-14 for a,b in zip(masses,masses[1:])))

    def test_full_scalar_vector_source_and_timeout_controls(self):
        for variant in sets.VARIANTS:
            theta=np.linspace(-.2,.2,len(sets.names(variant)));arrays=sim.simulate(model,self.p,-4.,-2.,variant,theta,self.random,self.mask);sim.checks(model,self.p,-4.,-2.,variant,theta,self.random,self.mask,arrays)
            np.testing.assert_array_equal(arrays['choices']<0,self.base['choices']<0)
            zero=sim.simulate(model,self.p,-4.,-2.,variant,np.zeros(len(theta)),self.random,self.mask)
            for key in self.base:np.testing.assert_array_equal(zero[key],self.base[key])


if __name__=='__main__':unittest.main()
