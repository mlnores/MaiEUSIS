"""Gate, timing, style, privacy, carryover and recovery contracts."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tbs_style_study as study
import tbs_policy as policy


class ProactiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study.validate_inputs(study.HERE/'inputs')
        cls.data=study.old.inputs(study.HERE)
        cls.who=cls.data['participants'][0]['id']
        cls.cfg={'seed':'proactive-style-20261203-v1','slots':{'MAB':list(study.old.policy.slots(200)),'TBS':list(study.old.policy.slots(192))},
                 'donors':{p['id']:cls.data['participants'][(i+17)%60]['id'] for i,p in enumerate(cls.data['participants'])}}

    def estimate(self):
        return {'means':[100.,5.,5.,5.,5.,5.],'variances':[1.]*6,'effective_counts':[10.]*6,'responses':30,'method':'fixture'}

    def event(self,index=50):
        return {'index':index,'trial_id':'fixture'+str(index),'score':0,'options':[{'id':a,'outcomes':[100,0,-100] if i<3 else [200,0,-200]} for i,a in enumerate(policy.ARMS)]}

    def frame(self):
        return {'historical_count':150,'historical_digest':'h','count':49,'last':{'index':49,'choice':'blue2','timed_out':False},'current_digest':'c'}

    def bad_forecast(self):return dict(zip(policy.ARMS,[.02,.9,.02,.02,.02,.02]))

    def candidate(self):
        return policy.decide('MAB',50,self.frame(),self.event(),self.bad_forecast(),self.estimate(),None,0)

    def test_poor_positive_expected_option_can_trigger(self):
        r=policy.risk(self.bad_forecast(),self.estimate())
        self.assertTrue(all(v>0 for v in self.estimate()['means']))
        self.assertTrue(r['wants_intervention']);self.assertGreater(r['expected_regret'],40)

    def test_predicted_good_option_suppresses(self):
        p=dict(zip(policy.ARMS,[.99,.002,.002,.002,.002,.002]))
        self.assertFalse(policy.risk(p,self.estimate())['wants_intervention'])

    def test_uncertainty_and_history_can_withhold(self):
        for field,value in (('responses',0),('effective_counts',[0.]*6),('variances',[100000.]*6)):
            estimate=self.estimate();estimate[field]=value
            self.assertFalse(policy.risk(self.bad_forecast(),estimate)['wants_intervention'])

    def test_cooldown_and_budget_withholding(self):
        self.assertTrue(self.candidate()['gate']['deliver'])
        a=policy.decide('MAB',50,self.frame(),self.event(),self.bad_forecast(),self.estimate(),45,0)
        b=policy.decide('MAB',50,self.frame(),self.event(),self.bad_forecast(),self.estimate(),None,10)
        self.assertFalse(a['gate']['deliver']);self.assertFalse(b['gate']['deliver'])
        self.assertTrue(a['risk']['wants_intervention']);self.assertTrue(b['risk']['wants_intervention'])

    def test_public_projection_and_poisoning(self):
        a=policy.PublicContext([{'index':1,'choice':'blue1','outcome':100,'timed_out':False}])
        b=policy.PublicContext([{'index':1,'choice':'blue1','outcome':100,'timed_out':False,'target_score':9999}])
        self.assertEqual(a.view(),b.view())
        row={'index':1,'choice':'blue2','outcome':-100,'timed_out':False}
        a.observe(row);b.observe(dict(row,true_probabilities=[1]*6,private_q=[999]*6))
        self.assertEqual(a.view(),b.view())
        frame=self.frame();frame['private_actor_parameters']={'x':999}
        event=self.event();event['hidden_probabilities']=[999]*6
        self.assertEqual(self.candidate(),policy.decide('MAB',50,frame,event,self.bad_forecast(),self.estimate(),None,0))

    def test_temporal_contracts(self):
        with self.assertRaises(ValueError):policy.decide('MAB',51,self.frame(),self.event(),self.bad_forecast(),self.estimate(),None,0)
        c=policy.PublicContext([])
        with self.assertRaises(ValueError):c.observe({'index':2,'choice':'blue1','outcome':0,'timed_out':False})

    def test_public_values_discount_and_respond(self):
        model=policy.RewardEstimate()
        for i in range(1,21):model.observe({'index':i,'choice':'blue1','outcome':100,'timed_out':False})
        first=model.predict();self.assertGreater(first['means'][0],0)
        before=float(model.counts.sum())
        model.observe({'index':21,'choice':'NO_RESPONSE','outcome':-200,'timed_out':True})
        self.assertAlmostEqual(float(model.counts.sum()),before*2**(-1/20))
        for i in range(22,42):model.observe({'index':i,'choice':'blue1','outcome':-100,'timed_out':False})
        self.assertLess(model.predict()['means'][0],first['means'][0])

    def test_silent_processing_identity(self):
        p=policy.Processing('MAB');base=dict(zip(policy.ARMS,[1/6]*6))
        self.assertEqual(p.apply(1,base),(base,None))

    def test_half_life_and_skip_do_not_reset(self):
        p=policy.Processing('MAB');d=self.candidate();p.receive(d,'F')
        base=dict(zip(policy.ARMS,[1/6]*6));state={'q':[1,0,0,0,0,0],'counts':[1]*6,'previous':0}
        _,a=p.apply(50,base,**state);_,b=p.apply(70,base,**state)
        self.assertEqual(a['strength'],.5);self.assertEqual(b['strength'],.25);self.assertEqual(b['last_prompt'],50)

    def test_zero_share_style_equality(self):
        base=dict(zip(policy.ARMS,[1/6]*6));d=self.candidate()
        for a,b in (('C','D'),('E','F')):
            x,y=policy.Processing('MAB',0.),policy.Processing('MAB',.5)
            x.receive(d,a);y.receive(d,b)
            args={'q':[1,0,0,0,0,0],'counts':[1]*6,'previous':0}
            self.assertEqual(x.apply(50,base,**args)[0],y.apply(50,base,**args)[0])

    def test_full_instruction_share_ignores_rationale(self):
        base=dict(zip(policy.ARMS,[1/6]*6));d=self.candidate()
        a,b=policy.Processing('MAB',1.),policy.Processing('MAB',1.)
        a.receive(d,'C');b.receive(d,'E')
        args={'q':[1,0,0,0,0,0],'counts':[1]*6,'previous':0}
        self.assertEqual(a.apply(50,base,**args)[0],b.apply(50,base,**args)[0])

    def test_direct_and_socratic_same_uptake_strength(self):
        d=self.candidate();base=dict(zip(policy.ARMS,[1/6]*6))
        for condition in ('C','D','E','F'):
            p=policy.Processing('MAB');p.receive(d,condition)
            probabilities,trace=p.apply(50,base,q=[1,0,0,0,0,0],counts=[1]*6,previous=0)
            self.assertEqual(trace['uptake'],.6);self.assertEqual(trace['strength'],.5)
            self.assertAlmostEqual(sum(probabilities.values()),1)
            self.assertTrue(all(abs(v)<=1 for v in trace['signal']))

    def test_tbs_old_point_instruction_does_not_transfer_to_new_offer(self):
        event={'index':50,'points':0,'target':595,'multiplier':1.1,'remaining':3,
               'options':[{'id':'safe','amount':100,'probability':.9},{'id':'risky','amount':265,'probability':.35}]}
        d={'task':'TBS','index':50,'focus':'target_gap_review','recommendation':'safe'}
        p=policy.Processing('TBS',1.);p.receive(d,'E')
        _,a=p.apply(50,{'safe':.5,'risky':.5},event=event)
        changed={**event,'index':51,'options':[{'id':'safe','amount':180,'probability':.6},{'id':'risky','amount':260,'probability':.35}]}
        _,b=p.apply(51,{'safe':.5,'risky':.5},event=changed)
        self.assertTrue(a['instruction_applicable']);self.assertEqual(a['direct_share'],1.)
        self.assertFalse(b['instruction_applicable']);self.assertEqual(b['direct_share'],0.)
        self.assertEqual(b['last_prompt'],50);self.assertLess(b['strength'],.5)

    def test_public_advice_changes_no_true_simulator_access(self):
        from socratic_prototype.tasks import mab_execution
        case=study.describe_case('forcedE','E',schedule=self.cfg['slots']['MAB'])
        a=study.run_session(self.data,self.cfg,self.who,0,'MAB','score_moderate','combined_always',case)
        with patch.object(mab_execution.Environment,'evaluator_state',return_value={'probabilities':[[.1,.1,.8]]*6}):
            b=study.run_session(self.data,self.cfg,self.who,0,'MAB','score_moderate','combined_always',case)
        self.assertEqual(a['signature'],b['signature']);self.assertEqual(a['cues'],b['cues'])
        self.assertNotEqual(a['evaluator_only_gate_audit'][0]['true_values'],b['evaluator_only_gate_audit'][0]['true_values'])
        eligible=sum(not r['new_prompt'] and not r['timed_out'] for r in a['trials'])
        self.assertEqual(a['silent_prediction']['n'],eligible)
        self.assertTrue(any(not r['new_prompt'] and r['silent_forecast']!=r['raw_forecast'] for r in a['trials']))

    def test_frozen_inputs_and_mode(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'run';m=study.prepare(root,study.HERE/'inputs',engineering=True);study.load(root)
            self.assertEqual(m['configuration']['settings']['half_life'],20)
            altered=copy.deepcopy(study.implementation());altered['pilot']['tbs_policy.py']='different'
            with patch.object(study,'implementation',return_value=altered):
                with self.assertRaises(ValueError):study.load(root)
            data=study.read(root/'inputs/private.json');data[self.who]['MAB']['score']['weight']=.99;study.write(root/'inputs/private.json',data)
            with self.assertRaises(ValueError):study.load(root)

    def tbs_event(self):
        return {'index':16, 'trial_id':'tbs_fixture', 'block':2, 'remaining':1,
                'points':100, 'target':200, 'multiplier':2.,
                'options':[{'id':'safe','amount':10,'probability':.9},
                           {'id':'risky','amount':100,'probability':.3}]}

    def tbs_frame(self):
        return {'historical_count':128,'historical_digest':'h','count':15,
                'last':{'index':15,'choice':'risky','timed_out':False},'current_digest':'c'}

    def tbs_candidate(self, event=None, forecast=None, frame=None, last=None, count=0):
        event=event or self.tbs_event()
        return policy.decide('TBS',event['index'],frame or self.tbs_frame(),event,
                             forecast or {'safe':.1,'risky':.9},None,last,count)

    def test_tbs_final_multiplier_is_success_conditional(self):
        d=self.tbs_candidate()
        self.assertAlmostEqual(d['quality']['safe'],.9)
        self.assertAlmostEqual(d['quality']['risky'],.3)
        self.assertEqual(d['recommendation'],'safe')
        self.assertTrue(d['gate']['deliver'])
        self.assertEqual(d['focus'],'target_gap_review')

    def test_tbs_predicted_good_choices_and_equivalent_actions_withhold(self):
        self.assertFalse(self.tbs_candidate(forecast={'safe':.99,'risky':.01})['gate']['deliver'])
        for points,target in ((250,200),(0,10000)):
            d=self.tbs_candidate(event=dict(self.tbs_event(),points=points,target=target))
            self.assertAlmostEqual(d['risk']['expected_regret'],0.)
            self.assertFalse(d['gate']['deliver'])

    def test_tbs_warmup_cooldown_and_budget_withhold(self):
        d=self.tbs_candidate(last=10);self.assertFalse(d['gate']['deliver']);self.assertTrue(d['risk']['wants_intervention'])
        self.assertFalse(self.tbs_candidate(count=10)['gate']['deliver'])
        self.assertTrue(self.tbs_candidate(last=6)['gate']['deliver'])
        for field,value in (('historical_count',19),('count',7)):
            frame=dict(self.tbs_frame(),**{field:value})
            if field=='count':
                # The public temporal contract is checked separately.
                frame['last']={'index':7};event=dict(self.tbs_event(),index=8)
            else:event=self.tbs_event()
            self.assertFalse(self.tbs_candidate(event=event,frame=frame)['gate']['deliver'])

    def test_tbs_normalisation_and_public_projection(self):
        for forecast in ({'safe':.1,'risky':.1},{'safe':float('nan'),'risky':.9}):
            with self.assertRaises(ValueError):self.tbs_candidate(forecast=forecast)
        event=dict(self.tbs_event(),future_offers='poison',private_actor='poison',actual_outcomes='poison')
        self.assertEqual(self.tbs_candidate(),self.tbs_candidate(event=event))
        with self.assertRaises(ValueError):self.tbs_candidate(frame=dict(self.tbs_frame(),count=16))

    def test_tbs_two_step_values_integrate_public_offers(self):
        from socratic_prototype.tasks.tbs import RULES
        ev=dict(self.tbs_event(),remaining=2)
        q,_=policy.review.observer.quality('TBS',[],ev)
        def final(points,amount,p):
            return p*float((points+amount)*ev['multiplier']>=ev['target'])+(1-p)*float(points>=ev['target'])
        def continuation(points):
            return sum(max(final(points,amount,p) for amount,p in pair) for pair in RULES['options'])/len(RULES['options'])
        for o in ev['options']:
            expected=o['probability']*continuation(ev['points']+o['amount'])+(1-o['probability'])*continuation(ev['points'])
            self.assertAlmostEqual(q[o['id']],expected)

    def test_tbs_scheduled_control_and_proactive_audit(self):
        scheduled=study.run_session(self.data,self.cfg,self.who,0,'TBS','state_ridge10','contextual',
                    study.describe_case('E_scheduled','E',schedule=self.cfg['slots']['TBS']))
        ref=study.checked(study.read(study.HERE/'inputs/REFERENCES.json'))['jobs'][self.who+'-r0']['TBS']['E']
        self.assertEqual(scheduled['signature'],ref['signature'])
        self.assertEqual(scheduled['metrics'],ref['metrics'])
        for condition in ('E','F'):
            s=study.run_session(self.data,self.cfg,self.who,0,'TBS','state_ridge10','contextual',study.describe_case(condition,condition))
            indices=[c['index'] for c in s['cues']]
            self.assertLessEqual(len(indices),10)
            self.assertTrue(all(b-a>=10 for a,b in zip(indices,indices[1:])))
            self.assertTrue(all(c['decision']['gate']['deliver'] for c in s['cues']))
            self.assertTrue(all(c['decision']['delivery_basis']=='proactive_TBS_risk_gate' for c in s['cues']))
            self.assertEqual(len(s['evaluator_only_gate_audit']),192)
            for row in s['evaluator_only_gate_audit']:
                if not row['delivered']:
                    self.assertEqual(row['choice_tv_from_new_prompt'],0.)
                    self.assertEqual(row['current_choice_benchmark_change'],0.)


if __name__=='__main__':unittest.main()
