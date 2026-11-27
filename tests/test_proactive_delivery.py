"""Bounded upward delivery, public evidence, actual-delivery caps and dose_matched controls."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from socratic_prototype import proactive
from socratic_prototype.engine import POLICY
from socratic_prototype.personalisation import assess,forecast_source
from socratic_prototype.records import ValidationError
import test_observed_personalisation as observed
import tbs_proactive_pilot as runner


class ProactiveTest(unittest.TestCase):
    def fixture(self):
        helper=observed.DeliveryTest();_,snap,c=helper.fixture('TBS',{'safe':.9,'risky':.1},informative=16)
        ev={'kind':'evaluation','index':8,'block':1,'remaining':1,'points':400,'target':595,'multiplier':1.1,
            'options':[{'id':'safe','key':'1','amount':115,'probability':.9},
                       {'id':'risky','key':'9','amount':240,'probability':.45}]}
        c['recommendation']={'option_id':'risky'}
        for style in ('direct','socratic'):snap['participant']['interaction'][style].update(mean=.8,interval=[.6,.95])
        session={'task':'TBS','preference':'standard','policy':copy.deepcopy(POLICY),'events':[]}
        snap['delivery_context']=proactive.context(session,ev);helper.seal(snap)
        return session,ev,snap,c

    def test_supported_need_and_uptake_qualify_both_styles(self):
        _,ev,snap,c=self.fixture()
        for condition in ('E','F'):
            a=assess('TBS',condition,ev,snap,c)
            self.assertTrue(a['proactive']['available'])
            self.assertEqual(a['proactive']['priority_bonus'],.08)
            self.assertAlmostEqual(a['proactive']['need']['regret']['interval'][0],.405)
            self.assertEqual(a['proactive']['need']['criterion'],'final_target_attainment')
        for condition in ('C','D','A'):
            self.assertFalse(assess('TBS',condition,ev,snap,c)['proactive']['available'])

    def test_high_uptake_alone_and_unhelpful_processing_never_qualify(self):
        _,ev,snap,c=self.fixture()
        ev['points']=10000  # both options already attain the target: zero need
        self.assertFalse(assess('TBS','E',ev,snap,c)['proactive']['qualified'])
        _,ev,snap,c=self.fixture();c['recommendation']={'option_id':'safe'}
        self.assertFalse(assess('TBS','E',ev,snap,c)['proactive']['qualified'])

    def test_reference_fewer_uncertainty_and_missing_proof_block_increase(self):
        for kind in ('reference','infrequent','fewer','insufficient','uncertain','no-proof'):
            with self.subTest(kind=kind):
                _,ev,snap,c=self.fixture()
                if kind=='reference':snap['delivery_context']['assignment']={'mode':'reference'}
                if kind=='infrequent':snap['delivery_context']['preference']='infrequent'
                if kind=='fewer':snap['participant']['interaction']['reported_burden']={'requests_for_fewer':1}
                if kind=='insufficient':snap['participant']['interaction']['direct']['informative']=5
                if kind=='uncertain':snap['participant']['interaction']['direct']['interval']=[0,.95]
                if kind=='no-proof':snap['graph_argumentation']['arguments'][0]['label']='rejected'
                observed.DeliveryTest().seal(snap)
                self.assertFalse(assess('TBS','E',ev,snap,c)['proactive']['available'])

    def test_cap_counts_only_actual_extra_deliveries_and_resets_each_block(self):
        s,ev,snap,c=self.fixture()
        def prior(index,delivered,extra):
            return [{'input':{'kind':'evaluation'},'snapshot':{'decision':{'id':'d'+str(index),'proactive_extra':extra}}},
                    {'input':{'kind':'delivery','index':index,'decision_id':'d'+str(index),'delivered':delivered}}]
        s['events']=prior(4,False,True)
        snap['delivery_context']=proactive.context(s,ev)
        self.assertTrue(assess('TBS','E',ev,snap,c)['proactive']['available'])
        s['events']=prior(4,True,True);snap['delivery_context']=proactive.context(s,ev)
        self.assertFalse(assess('TBS','E',ev,snap,c)['proactive']['available'])
        ev['index']=9;snap['delivery_context']=proactive.context(s,ev)
        self.assertTrue(assess('TBS','E',ev,snap,c)['proactive']['available'])
        s['events']=prior(1,True,False)+prior(4,True,False)+prior(7,True,False)
        ev['index']=8;snap['delivery_context']=proactive.context(s,ev)
        self.assertFalse(assess('TBS','E',ev,snap,c)['proactive']['available'])

    def test_periodic_override_and_three_trial_spacing_and_score_bonus(self):
        _,ev,snap,c=self.fixture();ev['index']=7
        a=assess('TBS','E',ev,snap,c)
        candidate={'schedule':'periodic','personalisation':a,'effective_usefulness':.45,'interruption_cost':.12,'score':.41}
        ctx=snap['delivery_context'];ctx['since_delivery']=3
        timing=proactive.candidate_timing(candidate,ev,ctx)
        self.assertEqual(timing,{'reference_eligible':False,'eligible':True,'cooldown':3,'extra':True})
        ctx['since_delivery']=2
        self.assertFalse(proactive.candidate_timing(candidate,ev,ctx)['eligible'])
        ctx['since_delivery']=4;ev['index']=8
        candidate['effective_usefulness']=.60;candidate['score']=.56
        self.assertTrue(proactive.candidate_timing(candidate,ev,ctx)['reference_eligible'])
        self.assertFalse(proactive.candidate_timing(candidate,ev,ctx)['extra'])

    def test_dose_matched_assignment_defers_missing_slots_and_does_not_force_low_scores(self):
        for value in ({'mode':'anything'},{'mode':'dose_matched','indices':[4,6],'source_sha256':'a'*64},
                      {'mode':'dose_matched','indices':[4,4],'source_sha256':'a'*64}, {'mode':'reference','indices':[]}):
            with self.assertRaises(ValidationError):proactive.experiment(value)
        _,ev,snap,c=self.fixture();ctx=snap['delivery_context'];ctx['assignment']=proactive.experiment({'mode':'dose_matched','indices':[8],'source_sha256':'a'*64})
        a=assess('TBS','C',ev,snap,c)
        candidate={'schedule':'periodic','personalisation':a,'effective_usefulness':.6,'interruption_cost':.12,'score':.48}
        self.assertTrue(proactive.candidate_timing(candidate,ev,ctx)['eligible'])
        ev['index']=9;self.assertTrue(proactive.candidate_timing(candidate,ev,ctx)['eligible'])
        ctx['delivered_count']=1;self.assertFalse(proactive.candidate_timing(candidate,ev,ctx)['eligible'])
        ctx['delivered_count']=0
        ev['index']=8;candidate['effective_usefulness']=.4
        self.assertFalse(proactive.candidate_timing(candidate,ev,ctx)['eligible'])


class RunnerTest(unittest.TestCase):
    def fixture(self):
        import test_tbs_receptiveness_sweep as old
        m,a,actors,levels=old.TBSSweepTest().fixture()
        for level,entry in levels.items():
            for result in entry['results']:
                arms={}
                for arm in runner.ARMS:
                    v={k:copy.deepcopy(result[k]) for k in ('rows','calibration','numerical_replay')}
                    v.update(arm=arm,schedules={c:[] for c in runner.CONDITIONS},assignments=runner.assignments('reference' if arm=='reference' else 'bounded'))
                    v['result_sha256']=runner.pilot.fingerprint(v);arms[arm]=v
                arms['dose_matched']['assignments']=runner.assignments('dose_matched',arms['bounded'])
                arms['dose_matched'].pop('result_sha256');arms['dose_matched']['result_sha256']=runner.pilot.fingerprint(arms['dose_matched'])
                result['arms']=arms;result['rows']=[r for v in arms.values() for r in v['rows']]
                result['controls']=runner.compare_arms(arms);result.pop('result_sha256');result['result_sha256']=runner.pilot.fingerprint(result)
        return m,a,actors,levels

    def test_analysis_uses_integer_ties_and_within_actor_repetitions(self):
        with tempfile.TemporaryDirectory() as directory:
            result=runner.analyse(Path(directory),*self.fixture())
        self.assertTrue(result['complete']);self.assertEqual(result['baseline_checks_passed'],54)
        contrasts=[c for c in result['contrasts'] if c['contrast']=='bounded_vs_reference_E' and c['profile']=='all']
        self.assertEqual(len(contrasts),3)
        self.assertTrue(all(c['same']==2 and c['mean_delta_pp']==0 for c in contrasts))

    def test_dose_matching_mismatch_is_visible_and_excluded_from_matched_contrasts(self):
        fixture=self.fixture();result=fixture[3]['0.75']['results'][0]
        arms=result['arms'];arms['bounded']['schedules']['E']=[4]
        arms['bounded'].pop('result_sha256');arms['bounded']['result_sha256']=runner.pilot.fingerprint(arms['bounded'])
        arms['dose_matched']['assignments']=runner.assignments('dose_matched',arms['bounded'])
        arms['dose_matched'].pop('result_sha256');arms['dose_matched']['result_sha256']=runner.pilot.fingerprint(arms['dose_matched'])
        result['controls']=runner.compare_arms(arms);result.pop('result_sha256');result['result_sha256']=runner.pilot.fingerprint(result)
        with tempfile.TemporaryDirectory() as directory:report=runner.analyse(Path(directory),*fixture)
        row=next(c for c in report['contrasts'] if c['contrast']=='personalised_vs_dose_matched_direct' and c['profile']=='all' and c['receptiveness']==.75)
        self.assertEqual((row['participants'],row['unmatched_excluded']),(1,1))

    def test_regular_control_schedule_depends_on_count_and_keeps_spacing(self):
        for count in range(65):
            schedule=proactive.paced_indices(count)
            self.assertEqual(len(schedule),count)
            self.assertTrue(all(1<=i<=192 for i in schedule))
            self.assertTrue(all(b-a>=3 for a,b in zip(schedule,schedule[1:])))
        bounded={'schedules':{'E':[4,8,12],'F':[7,11]},'result_sha256':'a'*64}
        assignment=runner.assignments('dose_matched',bounded)
        self.assertEqual(assignment['C']['indices'],[33,97,161])
        self.assertEqual(assignment['D']['indices'],[49,145])

    def test_common_control_drift_is_rejected(self):
        arms=self.fixture()[3]['0.25']['results'][0]['arms']
        arms['bounded']['rows'][1]['trajectory_sha256']='changed'
        with self.assertRaisesRegex(ValidationError,'common control changed'):runner.compare_arms(arms)


class GraphIntegrationTest(unittest.TestCase):
    def test_real_proofs_spacing_cap_delivery_boundary_and_replay(self):
        from socratic_prototype.store import Store
        from socratic_prototype.demo import run_scripted
        from socratic_prototype.participant_model import estimate as original_estimate
        from socratic_prototype.intervention_policy import validate_decision
        from socratic_prototype.validation import shacl_report
        def forecast_fixture(session,history):
            p=original_estimate(session,history)
            if session['condition']!='E':return p
            ev=next(e['input'] for e in reversed(session['events']) if e['input']['kind']=='evaluation')
            probabilities={'safe':.1,'risky':.9}
            p['online_task']['prediction']={a:{'mean':v,'interval':[v,v]} for a,v in probabilities.items()}
            p['online_task']['choice_hypotheses']=[{'probabilities':probabilities,'weight':1.}]
            p['interaction']['direct'].update(informative=16 if ev['index']>4 else 0,mean=.8,interval=[.6,.95])
            return p
        study={'id':'test-bounded','tasks':{'TBS':{'protocol':'short','calibration_tasks':['TBS']}},'conditions':['A','E']}
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ',{'SOCRATIC_LLM':'offline','SOCRATIC_LANGUAGE_MODE':'bounded'}):
            store=Store(Path(directory)/'sessions.sqlite3')
            with patch('socratic_prototype.engine.shacl_report',return_value={'conforms':True,'engine':'fixture','report':'Full check below'}):
                calibration=run_scripted(store,'TBS')
                s=store.create({'participant_id':'synthetic_demo','task':'TBS','condition':'E','phase':'assisted',
                                'protocol':'short','preference':'standard','calibration_ids':{'TBS':calibration}},study=study,delivery_experiment={'mode':'bounded'})
                with patch('socratic_prototype.participant_model.estimate',side_effect=forecast_fixture):
                    for index in range(1,9):
                        ev={'kind':'evaluation','trial_id':s['id']+'_trial_'+str(index),'index':index,'points':0,
                            'target':595,'multiplier':1.1,'remaining':8-(index-1)%8,'block':1,
                            'options':[{'id':'safe','key':'1','amount':145,'probability':.55},
                                       {'id':'risky','key':'9','amount':350,'probability':.2}]}
                        record=store.event(s['id'],ev);d=record['snapshot']['decision'];active=d['action']!='silence'
                        store.event(s['id'],{'kind':'delivery','decision_id':d['id'],'index':index,'delivered':active,
                                             'reading_exposure_ms':7000 if active else 0,'generation_latency_ms':0,'early_attempts':0})
                        store.event(s['id'],{'kind':'feedback','trial_id':ev['trial_id'],'index':index,'choice':'safe',
                                             'outcome':0,'points_after':0,'timed_out':False,'response_ms':700})
                    self.assertTrue(store.replay(s['id'])['matches'])
            body=store.get(s['id']);decisions=[e['snapshot']['decision'] for e in body['events'] if e['input']['kind']=='evaluation']
            delivered=[i+1 for i,d in enumerate(decisions) if d['action']!='silence']
            self.assertEqual(delivered,[4,7])
            self.assertTrue(decisions[6]['proactive_extra'])
            self.assertEqual(sum(d['proactive_extra'] for d in decisions),1)
            self.assertTrue(shacl_report(body)['conforms'])
            snap=copy.deepcopy(next(e['snapshot'] for e in body['events'] if e['input']['kind']=='evaluation' and e['input']['index']==7))
            self.assertTrue(snap['decision']['personalisation']['argument_ids'])
            selected=next(c for c in snap['decision']['candidates'] if c['id']==snap['decision']['selected_candidate'])
            selected['timing']['cooldown']=2
            with self.assertRaisesRegex(ValidationError,'timing differs'):validate_decision(snap)


if __name__=='__main__':unittest.main()

