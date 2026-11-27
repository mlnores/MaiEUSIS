"""Mechanism, likelihood, information-boundary and generative consistency tests."""
import copy
import itertools
import json
import math
import unittest

import numpy as np
from scipy.special import logsumexp

from socratic_prototype.reconstruction import mab_dynamic as m
from socratic_prototype.tasks import mab_empirical as old


def history():
    raw=[('blue1',100,900),('red1',-200,500),('blue1',0,None),('NO_RESPONSE',-200,None),
         ('red2',200,1500),('red2',0,1800),('blue3',-100,750)]
    return [{'index':i,'choice':a,'timed_out':a=='NO_RESPONSE','outcome':r,'response_ms':rt,
             'choice_eligible':a!='NO_RESPONSE','model_eligible':a!='NO_RESPONSE'} for i,(a,r,rt) in enumerate(raw,1)]


def parameters(variant):
    prior=m.default_prior([history()]);p={k:prior[k] for k in m.names(variant)}
    if 'S' in m.mechanisms(variant):p['adaptation_gain']=.8
    if 'H' in m.mechanisms(variant):p.update(repetition=.4,reward_repetition=-.2,exploration=.3)
    return p


class DynamicMABTest(unittest.TestCase):
    def test_joint_gradient_matches_independent_finite_differences(self):
        for variant in m.VARIANTS:
            p=parameters(variant);pop={**m.GLOBAL_DEFAULT,'rt_shift':-.2,'onset_time_slope':.4}
            r=m.likelihood(history(),variant,p,pop,True)
            self.assertAlmostEqual(r['joint_nll'],sum(r['components'].values()),places=11)
            for j,key in enumerate((*m.names(variant),*m.GLOBAL_NAMES)):
                plus=p.copy();minus=p.copy();gp=pop.copy();gm=pop.copy()
                if key in p:plus[key]+=1e-5;minus[key]-=1e-5
                else:gp[key]+=1e-5;gm[key]-=1e-5
                fd=(m.likelihood(history(),variant,plus,gp)['joint_nll']-m.likelihood(history(),variant,minus,gm)['joint_nll'])/2e-5
                self.assertAlmostEqual(r['gradient'][j],fd,places=6,msg=variant+' '+key)

    def test_disabled_extensions_reproduce_original_rw_choices_and_learning(self):
        p=parameters('M0');pars={'alpha_plus':float(m.expit(p['alpha_plus_logit'])),
                               'alpha_minus':float(m.expit(p['alpha_minus_logit'])),'beta':math.exp(p['log_beta'])}
        state=m.Filter('M0',p);past=[]
        for row in history():
            pred=state.predict(row['index']);expected=old.probabilities(old.values(past,pars),pars['beta'])
            np.testing.assert_allclose(pred['conditional_choices'],[expected[a] for a in old.ARMS],atol=1e-14)
            state.observe(row);past.append(row)
            np.testing.assert_allclose(state.q,[old.values(past,pars)[a] for a in old.ARMS],atol=1e-14)

    def test_forward_filter_matches_explicit_enumeration_of_latent_sequences(self):
        rows=history()[:3];variant='SOH';p=parameters(variant);pop=m.GLOBAL_DEFAULT
        state=m.Filter(variant,p,pop);preds=[]
        for row in rows:
            preds.append(copy.deepcopy(state.predict(row['index'])));state.observe(row)
        masses=[]
        for sequence in itertools.product((0,1),repeat=len(rows)):
            value=math.log(preds[0]['prior'][sequence[0]])
            for i,(row,z,pred) in enumerate(zip(rows,sequence,preds)):
                if i:
                    on,rec,_,_=state.transition(i+1)
                    value+=math.log(on if sequence[i-1]==0 and z==1 else 1-on if sequence[i-1]==0 else rec if z==0 else 1-rec)
                value+=math.log(1-pred['omissions'][z])+math.log(pred['choices'][z,old.ARMS.index(row['choice'])])
                if row['response_ms'] is not None:
                    x=math.log(row['response_ms']/1000);mu=pred['rt_locations'][z];sd=pred['rt_scale']
                    value+=-x-math.log(sd)-.5*math.log(2*math.pi)-.5*((x-mu)/sd)**2
            masses.append(value)
        actual=m.likelihood(rows,variant,p,pop)['joint_nll']
        self.assertAlmostEqual(actual,-float(logsumexp(masses)),places=11)

    def test_current_rt_and_future_outcomes_do_not_enter_prechoice_prediction(self):
        rows=history();changed=copy.deepcopy(rows)
        changed[5]['outcome']=100;changed[2]['response_ms']=4000
        original=m.likelihood(rows,'SOH',parameters('SOH'),trace=True)['predictions']
        altered=m.likelihood(changed,'SOH',parameters('SOH'),trace=True)['predictions']
        self.assertEqual(original[:3],altered[:3])
        poisoned=[{**r,'actual_reversal':True,'original_profile':'forced winner','future_reward':1e9,'phase':'volatile'} for r in rows]
        self.assertEqual(original,m.likelihood(poisoned,'SOH',parameters('SOH'),trace=True)['predictions'])

    def test_missing_rt_is_marginalized_and_timeout_is_not_a_timing_tail(self):
        rows=history();none=[{**r,'response_ms':None} for r in rows]
        score=m.likelihood(none,'O',parameters('O'))
        self.assertEqual(score['components']['rt_nll'],0)
        self.assertEqual(score['counts']['response_times'],0)
        long=[{**rows[0],'response_ms':5017.578125}]
        scored=m.likelihood(long,'O',parameters('O'))
        self.assertEqual(scored['counts']['omissions'],0)
        self.assertEqual(scored['counts']['response_times'],1)
        self.assertTrue(math.isfinite(scored['joint_nll']))

    def test_repetition_and_information_seeking_are_distinct_from_value(self):
        p=parameters('H');p.update(repetition=2,reward_repetition=0,exploration=0)
        state=m.Filter('H',p);state.observe(m.canonical(history()[:1])[0]);state.q[:]=0
        self.assertGreater(state.predict(2)['conditional_choices'][0],state.predict(2)['conditional_choices'][1])
        p.update(repetition=0,exploration=2);other=m.Filter('H',p);other.observe(m.canonical(history()[:1])[0]);other.q[:]=0
        self.assertLess(other.predict(2)['conditional_choices'][0],other.predict(2)['conditional_choices'][1])

    def test_strategy_gain_zero_is_nested_and_adaptation_uses_recorded_surprises(self):
        p=parameters('S');p['adaptation_gain']=0
        plain={k:v for k,v in p.items() if k in m.names('M0')}
        a=m.likelihood(history(),'S',p,trace=True);b=m.likelihood(history(),'M0',plain,trace=True)
        self.assertEqual(a['predictions'],b['predictions'])
        h=[{**history()[0],'index':i,'outcome':100} for i in range(1,9)]
        p['adaptation_gain']=3
        fast=m.Filter('S',p);slow=m.Filter('M0',plain)
        for row in h:fast.observe(row);slow.observe(row)
        self.assertGreater(fast.q[0],slow.q[0])

    def test_joint_generation_is_reproducible_and_observation_mask_is_respected(self):
        p=parameters('SOH');mask=[i%3!=0 for i in range(200)]
        a,latent=m.simulate('SOH',p,m.GLOBAL_DEFAULT,'dynamic-fixture',mask)
        b,_=m.simulate('SOH',p,m.GLOBAL_DEFAULT,'dynamic-fixture',mask)
        self.assertEqual(a,b);self.assertEqual(len(latent['attention_states']),200)
        json.dumps({'history':a,'latent':latent},allow_nan=False)
        self.assertTrue(all(r['response_ms'] is None for i,r in enumerate(a) if not mask[i]))
        self.assertTrue(all('attention_states' not in r for r in a))
        score=m.likelihood(a,'SOH',p,m.GLOBAL_DEFAULT)
        self.assertAlmostEqual(score['joint_nll'],sum(score['components'].values()),places=9)

    def test_prior_ignores_profiles_scores_and_unobserved_columns(self):
        h=history();poison=[{**r,'original_profile':'winner','score_after':1e9,'latent_state':1} for r in h]
        self.assertEqual(m.default_prior([h]),m.default_prior([poison]))
        p=parameters('M0')
        with self.assertRaisesRegex(ValueError,'schema'):m.Filter('M0',{**p,'original_profile':'winner'})
        with self.assertRaisesRegex(ValueError,'consecutive'):m.likelihood(h[1:],'M0',p)

    def test_fit_improves_penalized_likelihood_on_synthetic_observations(self):
        prior=m.default_prior([history()]);p=parameters('M0')
        h,_=m.simulate('M0',p,m.GLOBAL_DEFAULT,'fit-fixture')
        start={k:prior[k] for k in m.names('M0')};before=m.likelihood(h[:100],'M0',start)['joint_nll']
        result=m.fit(h[:100],'M0',prior,starts=1,maxiter=100)
        self.assertTrue(result['converged']);self.assertLessEqual(result['objective'],before+1e-8)


if __name__=='__main__':unittest.main()
