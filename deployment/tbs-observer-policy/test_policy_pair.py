from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import policy_study as study
import paired_sessions as sessions


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=study.parent.old.inputs(study.ROOT/'deployment/proactive-tbs-style')
        cls.data['assistant']=study.checked(study.read(study.ROOT/'reports/tbs-observer-streak/run-20261204-v2/assistant-observers.json'))
        cls.data['references']=study.checked(study.read(study.ROOT/'deployment/proactive-tbs-style/inputs/REFERENCES.json'))
        cls.who=cls.data['participants'][0]['id']
        cls.cfg={'seed':'proactive-style-20261203-v1','slots':{'TBS':list(study.parent.old.policy.slots(192))}}

    def test_full_controls_parent_equivalence_and_private_inputs_untouched(self):
        before=study.digest(self.data['private'])
        result=sessions.run_case(self.data,self.cfg,self.who,0,check_parent=True)
        self.assertEqual(len(result['sessions']),30);self.assertTrue(all(result['checks'].values()))
        self.assertEqual(study.digest(self.data['private']),before)
        lookup={(r['observer'],r['case']['id']):r for r in result['sessions']}
        a,b=(lookup[selection,'A'] for selection in sessions.OBSERVERS)
        self.assertTrue(any(x['raw_forecast']!=y['raw_forecast'] for x,y in zip(a['trials'],b['trials'])))
        for selection in sessions.OBSERVERS:
            for condition in ('E','F'):
                session=lookup[selection,condition]
                times=[c['index'] for c in session['cues']]
                self.assertLessEqual(len(times),10);self.assertTrue(all(b-a>=10 for a,b in zip(times,times[1:])))
                self.assertTrue(all(c['decision']['gate']['deliver'] for c in session['cues']))
                for r in session['evaluator_only_gate_audit']:
                    if not r['delivered']:self.assertEqual(r['current_choice_benchmark_change'],0.)

    def test_zero_instruction_share_direct_socratic_identity_with_adaptive_timing(self):
        for selection in sessions.OBSERVERS:
            direct=sessions.run(self.data,self.cfg,self.who,0,selection,sessions.case('E0','E',share=0.))
            socratic=sessions.run(self.data,self.cfg,self.who,0,selection,sessions.case('F','F'))
            self.assertEqual(direct['signature'],socratic['signature'])
            self.assertEqual([c['index'] for c in direct['cues']],[c['index'] for c in socratic['cues']])

    def test_factory_rejects_unfrozen_feature_set(self):
        fit={'features':['private_actor'],'coefficients':[99]}
        with self.assertRaises(ValueError):sessions.observer(self.data['public'][self.who]['TBS'],'challenger',fit)

    def test_future_and_private_metadata_cannot_change_raw_forecast(self):
        historical=self.data['public'][self.who]['TBS'];fit=self.data['assistant']['people'][self.who]['last_outcome']
        a=sessions.observer(historical,'challenger',fit);b=sessions.observer(historical,'challenger',fit)
        for index in (1,2):
            event={'index':index,'block':1,'remaining':9-index,'points':0,'target':595,'multiplier':1.1,
                   'options':[{'id':'safe','amount':100,'probability':.9},{'id':'risky','amount':265,'probability':.35}]}
            polluted=dict(event,choice='risky',outcome=9999,private_actor_q=[9999],future_draw=1.)
            self.assertEqual(a.predict(event),b.predict(polluted))
            feedback={'index':index,'block':1,'remaining':9-index,'points_before':0,'target':595,'multiplier':1.1,
                      'choice':'safe','outcome':100,'timed_out':False}
            a.observe(feedback);b.observe(feedback)

    def test_code_and_assistant_input_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'engineering'
            study.prepare(root,study.ROOT/'reports/tbs-observer-streak/run-20261204-v2',True)
            original=study.load(root)
            self.assertEqual(original['configuration']['sessions_per_job'],30)
            with patch.object(study,'implementation',return_value={}):
                with self.assertRaises(ValueError):study.load(root)
            assistant=study.read(root/'inputs/assistant-observers.json')
            assistant['people'][self.who]['last_outcome']['coefficients'][0]+=1
            study.write(root/'inputs/assistant-observers.json',assistant)
            with self.assertRaises(ValueError):study.load(root)


if __name__=='__main__':unittest.main()
