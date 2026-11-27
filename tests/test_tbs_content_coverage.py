"""Coverage, controls and outcome boundaries for the isolated TBS follow-up."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import tbs_content_coverage_pilot as pilot
pilot.runtime(ROOT/'frozen_runtime' if (ROOT/'frozen_runtime').exists() else ROOT/'deployment/tbs-content-coverage/frozen_runtime')
from socratic_prototype import adaptive_support as support


def intervention(style,focus):
    return {'task':'TBS','style':style,'issue':'expected_value_limit','needs_support':{'focus':focus,'processing':'content'},
            'recommendation':{'option_id':'safe'} if style=='direct' else None,'comparisons':[{},{}]}


class CoverageTest(unittest.TestCase):
    def test_schedule_reaches_both_late_positions_in_every_block(self):
        indices=[i for i in range(1,193) if (8-(i-1)%8) in pilot.REMAINING]
        self.assertEqual(indices[:4],[4,6,7,8]);self.assertEqual(indices[-4:],[188,190,191,192])
        self.assertEqual(len(indices),96)
        self.assertEqual(pilot.probe(None,{'remaining':4},None,None,None,None,None,None,None,None),[])

    def test_old_schedule_cannot_pass_the_readiness_gate(self):
        c={f'delivered|{s}|needs_focused|{f}|remaining_{n}':10 for s in pilot.STYLES for f,n in [('expected_gain',5),('final_multiplier',1)]}
        with self.assertRaisesRegex(ValueError,'remaining=3'):pilot.ready({'counts':c,'processing_differences':{}})

    def test_names_alone_are_not_sufficient_for_readiness(self):
        c={f'delivered|{s}|needs_focused|{f}|remaining_{n}':1 for s in pilot.STYLES for f,n in [('expected_gain',5),('target_gap',3),('target_gap',2),('final_multiplier',1)]}
        with self.assertRaisesRegex(ValueError,'distributions'):pilot.ready({'counts':c,'processing_differences':{}})
        self.assertTrue(pilot.ready({'counts':c,'processing_differences':{'socratic|distinct_choice_distribution':1}}))

    def test_periodic_override_is_common_and_does_not_mutate_live_snapshot(self):
        original={'delivery_context':{'fixed_interval':4,'since_delivery':None,'delivered_count':0},'graph_argumentation':{'proof':'unchanged'}}
        changed=pilot.common_snapshot(original)
        self.assertEqual(original['delivery_context']['fixed_interval'],4)
        self.assertEqual(changed['delivery_context']['fixed_interval'],1)
        self.assertEqual(changed['graph_argumentation'],original['graph_argumentation'])
        original['delivery_context']['delivered_count']=1
        with self.assertRaisesRegex(ValueError,'unassisted'):pilot.common_snapshot(original)

    def test_real_needs_selector_uses_target_gap_at_two_and_three_remaining(self):
        prior={'profile':'Dual-regime','scores':{'MAB':.5,'TBS':.5},'source':'test baseline','status':'supplied-baseline'}
        history=[{'trial_id':'t'+str(i),'index':i,'choice':'safe','outcome':0,'timed_out':False} for i in range(1,6)]
        session={'support_configuration':{'version':support.VERSION,'mode':'needs','prior':prior,'processing':'content'},
                 'condition':'F','phase':'assisted','task':'TBS','calibration_profile':{'samples':192}}
        ctx={'participant':{'support_context':support.context(session,history),'online_task':{'choice_updates':5,'prediction':{'safe':{'mean':.8},'risky':{'mean':.2}}}}}
        ev={'points':100,'target':595,'multiplier':1.1,'options':[{'id':'safe','amount':100,'probability':.9},{'id':'risky','amount':265,'probability':.35}]}
        for n,focus in [(5,'expected_gain'),(3,'target_gap'),(2,'target_gap'),(1,'final_multiplier')]:
            self.assertEqual(support.select('TBS',{**ev,'remaining':n},ctx)['focus'],focus)

    def test_scientific_execution_is_blocked_without_a_passed_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m={'sha256':'manifest'}
            pilot.write(root/'preflight/coverage.json',pilot.seal({'manifest_sha256':'manifest','ready':False}))
            with patch.object(pilot,'load',return_value=(m,[])):
                with self.assertRaisesRegex(ValueError,'preflight'):pilot.execute(root,1)

    def test_manifest_tampering_is_detected(self):
        record=pilot.seal({'schedule':list(pilot.REMAINING)})
        record['schedule']=[5,1]
        with self.assertRaisesRegex(ValueError,'seal'):pilot.verify_seal(record)


class ResponseTest(unittest.TestCase):
    def setUp(self):
        self.actor=json.loads((ROOT/'deployment/tbs-content-coverage/test_actor.json').read_text())
        self.base={'safe':.7,'risky':.3}
        self.ev={'remaining':3,'points':100,'target':595,'multiplier':1.1,
                 'options':[{'id':'safe','amount':145,'probability':.75},{'id':'risky','amount':245,'probability':.35}]}

    def test_gap_focus_changes_shared_socratic_processing_but_not_reference(self):
        a=intervention('socratic','expected_gain');b=intervention('socratic','target_gap')
        self.assertNotEqual(pilot.CP.response_target(self.ev,self.base,a),pilot.CP.response_target(self.ev,self.base,b))
        self.assertEqual(pilot.CP.response_target(self.ev,self.base,a,'reference'),pilot.CP.response_target(self.ev,self.base,b,'reference'))
        self.assertEqual(pilot.CP.response_target(self.ev,self.base,intervention('direct','expected_gain')),
                         pilot.CP.response_target(self.ev,self.base,intervention('direct','target_gap')))

    def test_block_rollouts_and_zero_controls_do_not_change_the_anchor(self):
        env=pilot.R.Environment('TBS','full','followup-unit');env.index=5;env.points=100
        ev=env.evaluation('unit',6);before=copy.deepcopy(vars(env));history=[]
        contents={k:{'intervention':intervention('socratic',f)} for k,f in zip(pilot.VARIANTS,('expected_gain','target_gap','expected_gain'))}
        result=pilot.evaluate(ev,self.base,.03,env,contents,env.seed,'socratic',self.actor,history)
        self.assertEqual(vars(env),before);self.assertEqual(history,[])
        for value in result['shared_content'].values():
            self.assertIsNone(value['final_target_probability'])
            self.assertIn(value['block_attained_after_single_prompt'],(0.,1.))
        self.assertEqual(result['reference']['needs_focused'],result['reference']['task_aware'])

    def test_final_timeout_does_not_multiply_the_accumulated_score(self):
        env=pilot.R.Environment('TBS','full','final-timeout');env.index=7;env.points=1200
        ev=env.evaluation('unit',8)
        result=pilot.block_completion(ev,env,self.actor,[],'NO_RESPONSE',env.seed,'direct')
        self.assertEqual(result['block_score_after_single_prompt'],1200)
        self.assertEqual(result['block_attained_after_single_prompt'],1)
        self.assertEqual(env.index,7);self.assertEqual(env.points,1200)

    def test_original_probe_implementation_remains_frozen(self):
        binding=pilot.read(ROOT/'deployment/tbs-content-coverage/runtime_binding.json')
        runtime=ROOT/'frozen_runtime' if (ROOT/'frozen_runtime').exists() else ROOT/'deployment/tbs-content-coverage/frozen_runtime'
        for name,expected in binding['runtime_files'].items():
            self.assertEqual(pilot.sha(runtime/'socratic_prototype'/name),expected)
        self.assertEqual(pilot.CP.VERSION,'matched-state-content-0.1')


if __name__=='__main__':unittest.main()
