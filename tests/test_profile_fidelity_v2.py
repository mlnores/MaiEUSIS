import copy
import math
import unittest
import numpy as np
from socratic_prototype.reconstruction import mab_dynamic as old,mab_structure as m,tbs_structure as t
from test_mab_dynamic import history


def parameters(v):
    prior=m.default_prior([history()]);p={k:prior[k] for k in m.names(v)}
    if 'H' in m.mechanisms(v):p.update(repetition=.4,reward_repetition=-.2,exploration=.3)
    if m.extra_names(v):p.update(same_colour=.3,lag2_return=-.4)
    if v.endswith('B'):p['bias_red1']=.2
    return p


class FidelityV2Test(unittest.TestCase):
    def test_new_joint_gradients_include_timing_and_latent_state(self):
        for v in ('HC','HCB','OHC','OHCB'):
            p=parameters(v);pop={**m.GLOBAL_DEFAULT,'rt_shift':-.2,'onset_time_slope':.4}
            r=m.likelihood(history(),v,p,pop,True)
            for j,key in enumerate((*m.names(v),*m.GLOBAL_NAMES)):
                a=p.copy();b=p.copy();ga=pop.copy();gb=pop.copy()
                (a if key in p else ga)[key]+=1e-5;(b if key in p else gb)[key]-=1e-5
                finite=(m.likelihood(history(),v,a,ga)['joint_nll']-m.likelihood(history(),v,b,gb)['joint_nll'])/2e-5
                self.assertAlmostEqual(finite,r['gradient'][j],delta=1e-5,msg=v+':'+key)

    def test_zero_extensions_nest_original_predictions(self):
        for v in ('HC','HCB','OHC','OHCB'):
            p=parameters(v)
            for k in m.extra_names(v):p[k]=0.
            base=m.base_variant(v);q={k:p[k] for k in old.names(base)}
            a=m.likelihood(history(),v,p,trace=True);b=old.likelihood(history(),base,q,trace=True)
            self.assertEqual(a['predictions'],b['predictions']);self.assertEqual(a['joint_nll'],b['joint_nll'])

    def test_current_and_future_feedback_are_not_predictors(self):
        h=history();changed=copy.deepcopy(h);changed[2]['response_ms']=4000;changed[5]['outcome']=100
        a=m.likelihood(h,'OHCB',parameters('OHCB'),trace=True)['predictions']
        b=m.likelihood(changed,'OHCB',parameters('OHCB'),trace=True)['predictions']
        self.assertEqual(a[:3],b[:3])
        poisoned=[dict(r,profile='winner',score_after=1e9,actual_reversal=True) for r in h]
        self.assertEqual(a,m.likelihood(poisoned,'OHCB',parameters('OHCB'),trace=True)['predictions'])

    def test_two_step_memory_resets_at_omissions(self):
        state=m.Filter('HC',parameters('HC'))
        for row in m.canonical(history()[:3]):state.observe(row)
        self.assertIsNotNone(state.lag2)
        state.observe(m.canonical(history())[3]);self.assertIsNone(state.lag2)
        state.observe(m.canonical(history())[4]);self.assertIsNone(state.lag2)

    def test_colour_and_lag2_are_separate_features(self):
        p=parameters('HC');p.update(same_colour=2.,lag2_return=0.,repetition=0.,reward_repetition=0.,exploration=0.)
        state=m.Filter('HC',p);state.observe(m.canonical(history())[0]);state.q[:]=0
        pred=state.predict(2)['conditional_choices'];self.assertGreater(pred[1],pred[3])
        self.assertEqual(pred[0],pred[1])

    def test_new_sampler_is_reproducible(self):
        p=parameters('OHCB');a,z=m.simulate('OHCB',p,m.GLOBAL_DEFAULT,'context-test');b,_=m.simulate('OHCB',p,m.GLOBAL_DEFAULT,'context-test')
        self.assertEqual(a,b);self.assertEqual(len(a),200)
        r=m.likelihood(a,'OHCB',p);self.assertAlmostEqual(sum(r['components'].values()),r['joint_nll'],places=9)

    def test_tbs_goal_values_obey_final_multiplier_rule(self):
        self.assertAlmostEqual(t.action_value(500,1000,2,1,100,.7),.7)
        self.assertEqual(t.action_value(500,1000,2,1,0,0),0.)
        self.assertTrue(0<=t.future(0,930,2.3,3)<=1)

    def test_tbs_choice_forecast_never_conditions_on_current_gain(self):
        p=dict(intercept=0.,coefficients=[0.]*7,means=[0.]*7,scales=[1.]*7)
        h,_=t.simulate(p,'legacy','tbs-fidelity-test',.01)
        q=dict(intercept=.1,coefficients=[.1]*len(t.feature_names('goal_pair')),means=[0.]*len(t.feature_names('goal_pair')),scales=[1.]*len(t.feature_names('goal_pair')))
        changed=copy.deepcopy(h);changed[128]['outcome']=99999
        a=t.predictive(h,'goal_pair',q);b=t.predictive(changed,'goal_pair',q)
        self.assertEqual(a[0],b[0])

    def test_tbs_joint_gradient_with_goal_and_history_features(self):
        p=dict(intercept=0.,coefficients=[0.]*7,means=[0.]*7,scales=[1.]*7)
        h,_=t.simulate(p,'legacy','tbs-gradient',0.)
        x,y,g=t.design(h[:24],'goal_history_pair');means=x.mean(axis=(0,1));scales=x.reshape(-1,x.shape[-1]).std(axis=0);scales[scales<1e-12]=1
        z=np.concatenate([np.ones((*x.shape[:2],1)),(x-means)/scales],axis=2);beta=np.linspace(-.2,.2,z.shape[-1]);penalty=np.ones(len(beta))
        value,grad=t.latent.objective(beta,z,y,g,penalty)
        for j in range(len(beta)):
            a=beta.copy();b=beta.copy();a[j]+=1e-5;b[j]-=1e-5
            finite=(t.latent.objective(a,z,y,g,penalty)[0]-t.latent.objective(b,z,y,g,penalty)[0])/2e-5
            self.assertAlmostEqual(finite,grad[j],delta=1e-5)

    def test_generated_records_support_the_legacy_recovery_fit(self):
        p=dict(intercept=0.,coefficients=[0.]*7,means=[0.]*7,scales=[1.]*7)
        h,_=t.simulate(p,'legacy','tbs-recovery-contract',.01)
        fitted,diagnostic=t.fit(h[:32],'legacy')
        self.assertTrue(diagnostic['converged']);self.assertEqual(len(fitted['coefficients']),7)


if __name__=='__main__':unittest.main()
