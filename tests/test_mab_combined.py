import copy
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_combined_models as policy
import mab_combined_simulation as sim
from socratic_prototype.reconstruction import mab_structure as model


class CombinedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior=model.default_prior([[{'response_ms':700.,'timed_out':False}]]);cls.p={k:prior[k] for k in model.names('H')};cls.p.update(rt_location=-.4,log_rt_scale=-1.,rt_conflict=.2)
        cls.random=sim.streams(model,'combined-unit',4);cls.mask=[True]*200
        cls.old=sim.original.simulate(model,cls.p,-4.,-2.,'H',[],cls.random,cls.mask)
        cls.history=sim.original.original.original.history(model,cls.old,0)

    def test_scaled_belief_objective_gradient_and_fit(self):
        d=policy.design(model,self.history,150,self.p,'demo_belief');theta=np.linspace(-.1,.1,37);prior=np.zeros(37);sd=policy.widths('demo_belief');eligible=d['eligible'];x=d['x'][eligible];off=np.log(d['base'][eligible]);y=d['actions'][eligible]
        f=policy.member.original.objective;_,g=f(theta,x,off,y,prior,sd);numeric=approx_derivative(lambda z:f(z,x,off,y,prior,sd)[0],theta).ravel();np.testing.assert_allclose(g,numeric,atol=2e-6)
        self.assertAlmostEqual(sd[-1]*4/3,1.);r=policy.fit(d,prior,'demo_belief');self.assertLessEqual(r['projected_gradient_max'],1e-5)

    def test_belief_zero_nests_member_and_future_is_excluded(self):
        old=np.linspace(-.2,.2,36);d=policy.design(model,self.history,150,self.p,'belief');m={**d,'x':d['x'][:,:,:36]}
        np.testing.assert_allclose(policy.probabilities(d,np.r_[old,0.]),policy.probabilities(m,old),atol=1e-14)
        changed=copy.deepcopy(self.history)
        for r in changed[150:]:r.update(choice='red3',outcome=200,timed_out=False,choice_eligible=True,model_eligible=True)
        other=policy.design(model,changed,150,self.p,'belief')
        for key in ('x','base','actions','eligible'):np.testing.assert_array_equal(d[key],other[key])

    def test_observer_residual_uses_composite_not_H(self):
        theta=np.linspace(-.5,.5,37);records=policy.trace(model,self.history[:80],self.p,'belief',theta);i=25
        total=np.zeros(6);n=0
        for row,r in zip(self.history[i-20:i],records[i-20:i]):
            if row['timed_out'] or not row['choice_eligible']:continue
            total-=r['baseline_probabilities'];total[model.ARMS.index(row['choice'])]+=1;n+=1
        np.testing.assert_allclose(np.array(records[i]['features'])[:,0],total/np.sqrt(n),atol=1e-14)

    def test_independent_composition_and_observer_arithmetic(self):
        import mab_combined_audit as audit
        states=audit.episodes.independent_states(model,self.history);values,_=audit.beliefs.evidence(self.history,'colour_belief',model.ARMS)
        for variant in ('H','member','belief','combined','combined_always'):
            theta=np.linspace(-.2,.2,len(policy.names(variant)));records=policy.trace(model,self.history,self.p,variant,theta,[.2,-.15]);independent,_=audit.independent(model,self.history,self.p,states,values,variant,theta,[.2,-.15])
            np.testing.assert_allclose([r['probabilities'] for r in records],[r['probabilities'] for r in independent],atol=1e-12)
            self.assertEqual([r['flagged'] for r in records],[r['flagged'] for r in independent])
            changed=copy.deepcopy(self.history)
            for r in changed[150:]:r.update(choice='red3',outcome=200,timed_out=False,choice_eligible=True,model_eligible=True)
            other=policy.trace(model,changed,self.p,variant,theta,[.2,-.15]);self.assertEqual(records[:151],other[:151])

    def test_all_scalar_vector_full_paths(self):
        for variant in policy.VARIANTS:
            theta=np.linspace(-.2,.2,len(policy.names(variant)));arrays=sim.simulate(model,self.p,-4.,-2.,variant,theta,[.2,-.15],self.random,self.mask)
            sim.checks(model,self.p,-4.,-2.,variant,theta,[.2,-.15],self.random,self.mask,arrays)
            np.testing.assert_array_equal(arrays['choices']<0,self.old['choices']<0)
            self.assertLessEqual(arrays['maximum_shift'].max(),1.)
            if policy.CONFIG[variant][2]=='window_correction':self.assertFalse(np.any(arrays['applied'][:,np.r_[0:25,100:150,175:200]]))

    def test_archive_preservation_and_zero_correction(self):
        theta=np.linspace(-.2,.2,36)
        for variant in ('H','member'):
            t=[] if variant=='H' else theta;old=sim.original.simulate(model,self.p,-4.,-2.,'H' if variant=='H' else 'duration_member',t,self.random,self.mask)
            new=sim.simulate(model,self.p,-4.,-2.,variant,t,[.2,-.1],self.random,self.mask)
            for k in old:np.testing.assert_array_equal(old[k],new[k])
        zero=sim.simulate(model,self.p,-4.,-2.,'window',theta,[0.,0.],self.random,self.mask)
        base=sim.simulate(model,self.p,-4.,-2.,'member',theta,[0.,0.],self.random,self.mask)
        for k in ('choices','outcomes','rt_available'):np.testing.assert_array_equal(base[k],zero[k])
        np.testing.assert_allclose(base['response_ms'],zero['response_ms'],rtol=1e-13,atol=1e-10)


if __name__=='__main__':unittest.main()
