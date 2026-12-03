import copy
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_engagement_models as model
import mab_engagement_reference as reference
import mab_duration_simulation as sim
from socratic_prototype.reconstruction import mab_structure as actor


class EngagementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior=actor.default_prior([[{'response_ms':700.,'timed_out':False}]]);cls.p={k:prior[k] for k in actor.names('H')};cls.p.update(rt_location=-.4,log_rt_scale=-1.,rt_conflict=.2);cls.theta=np.linspace(-.15,.2,36)
        cls.random=sim.streams(actor,'engagement-unit',4);cls.mask=[True]*200;cls.arrays=sim.simulate(actor,cls.p,-3.,-2.,'duration_member',cls.theta,cls.random,cls.mask);cls.history=sim.original.original.history(actor,cls.arrays,0)
        cls.data=np.stack([model.design(actor,sim.original.original.history(actor,cls.arrays,j),200,cls.p,cls.theta,[-3.,-2.]) for j in range(4)])
        cls.g=model.GMEAN.copy();cls.g[2:]=[.3,.7,.15,.8];cls.eta=np.array([[.2,-.15,-.1],[-.2,.1,.2],[0.,0.,0.],[.3,.2,-.1]])

    def test_native_matches_independent_probability_filter(self):
        for variant in model.NEW_VARIANTS:
            g=self.g.copy()
            if not variant.endswith('_time'):g[5]=0.
            _,_,out=model.evaluate(self.data,g,self.eta,variant,True)
            for i in range(4):np.testing.assert_allclose(out[i],reference.trace(self.data[i],g,self.eta[i],model.kind(variant)),atol=2e-12,rtol=1e-12)
            np.testing.assert_allclose(out[:,:,3:9].sum(axis=2),1.,atol=1e-14)

    def test_all_population_and_target_gradients(self):
        data=self.data[:2,:50].copy();eta=self.eta[:2];theta=np.r_[self.g,eta.ravel()]
        for variant in model.NEW_VARIANTS:
            value,g=model.objective(theta,data,variant,True);numeric=approx_derivative(lambda z:model.objective(z,data,variant,True)[0],theta).ravel();np.testing.assert_allclose(g,numeric,atol=5e-6,rtol=2e-5)
            value,g=model.objective(eta[:1].ravel(),data[:1],variant,False,self.g);numeric=approx_derivative(lambda z:model.objective(z,data[:1],variant,False,self.g)[0],eta[:1].ravel()).ravel();np.testing.assert_allclose(g,numeric,atol=5e-6,rtol=2e-5)

    def test_zero_emissions_nest_member_and_components_add(self):
        g=model.GMEAN.copy();_,_,out=model.evaluate(self.data,g,np.zeros((4,3)),'random_time',True)
        np.testing.assert_allclose(out[:,:,3:9],self.data[:,:,:6],atol=1e-14)
        expected=1/(1+np.exp(-self.data[:,:,12]));np.testing.assert_allclose(out[:,:,2],expected,atol=1e-14)
        likelihood,_,_=model.evaluate(self.data,g,np.zeros((4,3)),'random_time');self.assertAlmostEqual(likelihood,out[:,:,9:12].sum(),places=9)

    def test_current_rt_only_updates_next_prediction(self):
        data=self.data[:1].copy();changed=data.copy();changed[0,50,18]=1;changed[0,50,19]=data[0,50,13]+3.
        _,_,a=model.evaluate(data,self.g,self.eta[:1],'random_time',True);_,_,b=model.evaluate(changed,self.g,self.eta[:1],'random_time',True)
        np.testing.assert_array_equal(a[:,:51,3:9],b[:,:51,3:9]);self.assertGreater(np.max(np.abs(a[:,51,3:9]-b[:,51,3:9])),1e-10)
        _,_,prefix=model.evaluate(data[:,:100],self.g,self.eta[:1],'random_time',True);np.testing.assert_array_equal(a[:,:100],prefix)

    def test_canonical_projection_and_prefix_inputs(self):
        changed=copy.deepcopy(self.history)
        for j,r in enumerate(changed):
            r['true_attention_state']=j%2
            if j>=100:r.update(choice='red3',outcome=200,timed_out=False,choice_eligible=True,model_eligible=True,response_ms=900.)
        a=model.design(actor,self.history,100,self.p,self.theta,[-3.,-2.]);b=model.design(actor,changed,100,self.p,self.theta,[-3.,-2.]);np.testing.assert_array_equal(a,b)

    def test_joint_optimizer_and_fixed_time_control(self):
        data=self.data[:2,:75];fit=model.fit(data,'random_constant',True);self.assertEqual(fit['global'][5],0.);self.assertLessEqual(fit['projected_gradient_max'],1e-4)
        target=model.fit(data[:1],'random_constant',g=fit['global']);self.assertLessEqual(target['projected_gradient_max'],1e-4)

    def test_full_scalar_vector_joint_sampler(self):
        import mab_engagement_simulation as generated
        random=generated.streams(actor,'engagement-unit-full',4)
        for variant in model.VARIANTS:
            g=self.g.copy();eta=self.eta[0].copy()
            if variant in ('H','member'):g=model.GMEAN.copy();eta[:]=0.
            if variant=='status_timing':g=model.GMEAN.copy();g[4]=.1;eta[:2]=0.
            if not variant.endswith('_time'):g[5]=0.
            theta=[] if variant=='H' else self.theta
            arrays=generated.simulate(actor,self.p,-3.,-2.,variant,theta,g,eta,random,self.mask)
            generated.checks(actor,self.p,-3.,-2.,variant,theta,g,eta,random,self.mask,arrays)
            if variant in ('H','member'):
                original=sim.simulate(actor,self.p,-3.,-2.,'H' if variant=='H' else 'duration_member',theta,random,self.mask)
                for key in original:np.testing.assert_array_equal(original[key],arrays[key])

    def test_filter_state_couples_choice_omissions_and_timing(self):
        g=self.g.copy();eta=self.eta[:1];data=self.data[:1].copy();_,_,a=model.evaluate(data,g,eta,'random_time',True)
        data[0,35,17]=1;data[0,35,16]=data[0,35,18]=0;_,_,b=model.evaluate(data,g,eta,'random_time',True)
        self.assertGreater(abs(a[0,35,1]-b[0,35,1]),1e-8)
        self.assertGreater(np.max(np.abs(a[0,36,3:9]-b[0,36,3:9])),1e-8)


if __name__=='__main__':unittest.main()
