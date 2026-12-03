import copy
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_duration_models as policy
import mab_duration_simulation as sim
from socratic_prototype.reconstruction import mab_structure as model


def row(i,a,r):return {'index':i,'choice':a,'outcome':r,'timed_out':False,'choice_eligible':True,'model_eligible':True,'response_ms':700.}


class DurationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior=model.default_prior([[{'response_ms':700.,'timed_out':False}]]);cls.p={k:prior[k] for k in model.names('H')};cls.p.update(rt_location=-.4,log_rt_scale=-1.,rt_conflict=.2)
        cls.random=sim.streams(model,'set-duration-unit',4);cls.mask=[True]*200;cls.base=sim.original.original.simulate(model,cls.p,-4.,-2.,cls.random,cls.mask);cls.history=sim.original.original.history(model,cls.base,0)

    def test_age_continues_through_neutral_and_failure_until_set_changes(self):
        state=policy.Episodes()
        for i,r in enumerate((100,0,-100,100),1):state.observe(row(i,'blue1',r),model.ARMS)
        self.assertEqual(state.ages[0],4);self.assertEqual(state.base.runs[0],1)
        state.observe(row(5,'blue2',100),model.ARMS);self.assertEqual(state.ages[:2],[1,1])
        state.observe(row(6,'blue1',0),model.ARMS);self.assertEqual(state.ages[:2],[1,2]);self.assertEqual(state.base.runs[1],0)

    def test_member_failure_does_not_erase_other_members_success(self):
        state=policy.Episodes()
        for i,(a,r) in enumerate((('blue1',100),('blue2',100),('blue1',100),('blue2',-100),('blue1',100)),1):state.observe(row(i,a,r),model.ARMS)
        self.assertEqual(state.ages[1],4);self.assertEqual(state.members[1,:2].tolist(),[2,-1]);self.assertEqual(state.base.runs[1],1)
        state.observe(row(6,'red1',200),model.ARMS);self.assertEqual(state.ages[1],1);self.assertEqual(int(np.count_nonzero(state.members[1])),1)

    def test_age_bins_long_episodes_and_timeout_reset(self):
        self.assertEqual([policy.age_code(a) for a in (1,2,3,4,7,8,15,16,50)],[0,1,2,3,3,4,4,5,5])
        state=policy.Episodes()
        for i in range(1,31):state.observe(row(i,'blue1',100),model.ARMS)
        self.assertEqual(state.ages[0],30);self.assertEqual(state.members[0,0],3)
        state.observe({**row(31,'NO_RESPONSE',-200),'timed_out':True,'choice_eligible':False,'model_eligible':False},model.ARMS);self.assertEqual(state.ages,[0]*3);self.assertFalse(np.any(state.members))

    def test_duration_features_ignore_reward_and_future_inputs(self):
        h=[row(i+1,'blue1' if i%2==0 else 'blue2',100) for i in range(30)];changed=[{**r,'outcome':0 if i%2 else -100} for i,r in enumerate(h)]
        np.testing.assert_array_equal(policy.features(policy.states(model,h),'duration'),policy.features(policy.states(model,changed),'duration'))
        a=policy.states(model,self.history);changed=copy.deepcopy(self.history)
        for r in changed[70:]:r.update(choice='red3',outcome=200,timed_out=False,choice_eligible=True,model_eligible=True)
        b=policy.states(model,changed);self.assertEqual(a[:71],b[:71])

    def test_singleton_member_and_set_reward_features_coincide(self):
        states=policy.states(model,self.history)
        for s in states:
            if s['masks'][0]:self.assertEqual(s['runs'][0],s['member_runs'][0][int(np.log2(s['masks'][0]))])

    def test_backward_episode_audit_matches_feedback_state(self):
        from mab_duration_audit import independent_states
        for repeat in range(4):
            history=sim.original.original.history(model,self.base,repeat)
            forward=policy.states(model,history);backward=independent_states(model,history)
            for a,b in zip(forward,backward):
                for key in ('masks','runs','ages','member_runs'):self.assertEqual(a[key],b[key])

    def test_nesting_old_streak_and_duration_controls(self):
        states=policy.states(model,self.history);old=np.linspace(-.2,.3,21);new=np.zeros(36);new[:3]=old[:3];new[18:]=old[3:]
        np.testing.assert_allclose(policy.features(states,'current_streak')@old,policy.features(states,'duration_streak')@new,atol=1e-14)
        age=np.linspace(-.3,.3,18)
        for variant in ('duration_streak','duration_member'):np.testing.assert_allclose(policy.features(states,'duration')@age,policy.features(states,variant)@np.r_[age,np.zeros(18)],atol=1e-14)

    def test_gradients_and_positive_hessians(self):
        for variant in policy.NEW_VARIANTS:
            d=policy.design(model,self.history,150,self.p,variant);x=d['x'][d['eligible']];off=np.log(d['base'][d['eligible']]);y=d['actions'][d['eligible']];theta=np.linspace(-.1,.1,len(policy.names(variant)));prior=np.zeros(len(theta))
            value,g=policy.original.objective(theta,x,off,y,prior,.25);numeric=approx_derivative(lambda z:policy.original.objective(z,x,off,y,prior,.25)[0],theta).ravel();np.testing.assert_allclose(g,numeric,atol=2e-6)
            H=policy.original.hessian(theta,x,off,.25);self.assertGreater(np.linalg.eigvalsh(H).min(),0)

    def test_archived_and_scalar_batch_full_paths(self):
        old=np.linspace(-.1,.1,21)
        for variant in policy.VARIANTS:
            theta=old if variant=='current_streak' else np.linspace(-.1,.1,len(policy.names(variant)));arrays=sim.simulate(model,self.p,-4.,-2.,variant,theta,self.random,self.mask);sim.checks(model,self.p,-4.,-2.,variant,theta,self.random,self.mask,arrays)
            np.testing.assert_array_equal(arrays['choices']<0,self.base['choices']<0)
            if variant in ('H','current_streak'):
                original=sim.original.simulate(model,self.p,-4.,-2.,'H' if variant=='H' else 'streak',theta,self.random,self.mask)
                for key in original:np.testing.assert_array_equal(arrays[key],original[key])
            else:
                zero=sim.simulate(model,self.p,-4.,-2.,variant,np.zeros(len(theta)),self.random,self.mask)
                for key in self.base:np.testing.assert_array_equal(zero[key],self.base[key])


if __name__=='__main__':unittest.main()
