import copy
import math
import unittest

import numpy as np

from socratic_prototype.reconstruction import mab_dynamic as d
from socratic_prototype.reconstruction import switching_support as s


def parameters(v):
    h=[dict(index=1,choice='blue1',timed_out=False,response_ms=800,outcome=100)]
    prior=d.default_prior([h]);p={k:prior[k] for k in d.names(v)}
    p.update(repetition=-2.,reward_repetition=.5,exploration=.7)
    if v=='OH':p.update(onset_logit=-1.,recovery_logit=-1.)
    return p


def actor(v='H'):
    return s.MABActor(v,parameters(v),{**d.GLOBAL_DEFAULT,'rt_shift':.5},'switch-test',[True]*200,'test_actor')


def intervention(style='socratic'):
    return {'style':style,'recommendation':{'option_id':'blue2'},
            'comparisons':[{'option_id':'blue1'},{'option_id':'blue2'}]}


class SwitchingSupportTest(unittest.TestCase):
    def test_repeated_public_evaluation_and_scoring_never_reapply_a_shift(self):
        a=actor();b=actor()
        while not a.env.done:
            ev=a.evaluation();private=copy.deepcopy(a.env.evaluator_state())
            for _ in range(3):
                self.assertEqual(ev,a.evaluation())
                a.expected_gain(a.state.predict(a.state.index+1)['choices'])
            self.assertEqual(private,a.env.evaluator_state())
            a.step();b.step()
        self.assertEqual(a.history,b.history)

    def test_unaided_joint_sampler_exactly_replays_frozen_dynamic_sampler(self):
        for v in ('H','OH'):
            a=actor(v);expected,latent=d.simulate(v,parameters(v),{**d.GLOBAL_DEFAULT,'rt_shift':.5},'switch-test',[True]*200)
            while not a.env.done:a.step()
            self.assertEqual([(x['choice'],x['outcome'],x['response_ms']) for x in a.history],
                             [(x['choice'],x['outcome'],x['response_ms']) for x in expected])
            self.assertEqual(a.z,latent['attention_states'][-1])

    def test_ignored_focus_and_direct_explanation_controls_are_exact(self):
        a=actor('OH');a.step()
        baseline=[s.response_states(a,intervention(),f,0)[0] for f in s.FOCI]
        for p in baseline[1:]:np.testing.assert_array_equal(p,baseline[0])
        direct=[s.response_states(a,intervention('direct'),f,g)[0] for f in s.FOCI for g in (0,.5,1)]
        for p in direct[1:]:np.testing.assert_array_equal(p,direct[0])

    def test_same_total_processing_budget_and_no_mutation(self):
        a=actor();a.step();before=copy.deepcopy(a.state.__dict__)
        for focus in s.FOCI:
            self.assertAlmostEqual(s.allocation(focus).sum(),1)
            p,q=s.response_states(a,intervention(),focus,.5)
            np.testing.assert_allclose(p.sum(axis=1),1);np.testing.assert_allclose(q.sum(axis=1),1)
        np.testing.assert_array_equal(before['q'],a.state.q)
        self.assertEqual(before['p'],a.state.p)

    def test_reducing_a_history_effect_can_harm_rather_than_guarantee_gain(self):
        a=actor();a.step();a.state.q[:]=0;a.state.q[0]=-1;a.state.q[1]=1
        a.state.previous=0;a.state.previous_reward=0
        a.state.p.update(repetition=-3,reward_repetition=0,exploration=0);a.state.cache=None
        generic=s.response_states(a,intervention(),'balanced_review',1)[0][0]
        targeted=s.response_states(a,intervention(),'repetition_review',1)[0][0]
        values=np.array([-100,100,0,0,0,0])
        self.assertLess(targeted@values,generic@values)

    def test_guided_choice_filters_latent_state_under_actual_emission(self):
        a=actor('OH');a.step();pred=copy.deepcopy(a.state.predict(2))
        p,q=s.response_states(a,intervention('direct'),'balanced_review',1)
        prior=pred['prior'];fb=a.step(p);chosen=s.ARMS.index(fb['choice'])
        if fb['timed_out']:
            weight=prior*pred['omissions']
        else:
            x=math.log(fb['response_ms']/1000);mu=pred['rt_locations'];sd=pred['rt_scale']
            weight=prior*(1-pred['omissions'])*p[:,chosen]*np.exp(-.5*((x-mu)/sd)**2)/sd
        np.testing.assert_allclose(a.state.posterior,weight/weight.sum(),atol=1e-13)
        self.assertEqual(a.state.index,2)

    def test_selection_uses_both_baseline_and_current_observations(self):
        history=[dict(index=i+1,choice=s.ARMS[i%2],outcome=100,timed_out=False,trial_id=f'public_{i+1}') for i in range(30)]
        baseline=s.summary(history)
        f,e=s.focus_set('MAB',baseline,history,'test',31)
        self.assertTrue(e['applicable']);self.assertEqual(f['individual_targeted'],'repetition_review')
        quiet=[dict(r,choice='blue1') for r in history]
        self.assertEqual(s.focus_set('MAB',baseline,quiet,'test',31)[0]['individual_targeted'],'balanced_review')
        poisoned=[dict(r,profile='magic',future_reward=1e9,actor_parameters={'repetition':100}) for r in history]
        self.assertEqual(s.focus_set('MAB',baseline,history,'test',31),s.focus_set('MAB',baseline,poisoned,'test',31))

    def test_missing_responses_are_not_bridged_as_switches(self):
        h=[dict(index=1,choice='blue1',outcome=100,timed_out=False),
           dict(index=2,choice='NO_RESPONSE',outcome=-200,timed_out=True),
           dict(index=3,choice='blue2',outcome=100,timed_out=False)]
        self.assertEqual(s.summary(h)['adjacent_pairs'],0)

    def test_mab_tendency_never_assigns_tbs_targeted_content(self):
        high={'adjacent_pairs':100,'positive_pairs':50,'switch_rate':1.,'switch_after_gain_rate':1.}
        f,e=s.focus_set('TBS',high,[],'test',30)
        self.assertFalse(e['applicable']);self.assertEqual(f['task_aware'],f['individual_targeted'])

    def test_tbs_counterfactual_copies_state_without_copying_imported_modules(self):
        spec={'id':'fixture','source':'unit fixture','task_models':{'TBS':{'intercept':-.5,'slope':1.}}}
        a=s.TBSActor(spec,'tbs-test','tbs_fixture')
        for _ in range(30):a.step()
        ev=a.evaluation();b=copy.deepcopy(a);c=copy.deepcopy(a)
        while not b.env.done:b.step()
        while not c.env.done:c.step()
        self.assertEqual(b.history,c.history)
        self.assertEqual(a.evaluation(),ev)
        self.assertEqual(len(a.history),30)


if __name__=='__main__':unittest.main()
