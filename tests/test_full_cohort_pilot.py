"""Fixed-rho full-cohort boundaries, paired units, checkpoints and held-out scopes."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import full_cohort_pilot as runner
from socratic_prototype import pilot
from socratic_prototype.records import ValidationError
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'docs/simulation/full-cohort-mab-tbs.json'


class PlanTest(unittest.TestCase):
    def inputs(self):
        c,_=pilot.validate_config(pilot.read(CONFIG));a=pilot.select_actors(c,pilot.read(ROOT/'socratic_prototype/data/empirical_20261105_v2/participants.all.json'));return c,a

    def test_full_matrix_and_held_out_registry_are_exact(self):
        c,a=self.inputs();runner.validate_plan(c,a)
        self.assertEqual(len(list(pilot.jobs({'configuration':c},a))),186)
        self.assertEqual(sum(x['provenance']['split']=='evaluation' for x in a),46)
        self.assertEqual(c['response_parameters']['responsiveness'],.6)
        self.assertEqual(sum(runner.get_task(t).PROTOCOLS['full'] for t in runner.TASKS)*5*186,364560)

    def test_wrong_rho_partial_cohort_training_fits_and_caps_are_rejected(self):
        c,a=self.inputs()
        for mode in ('rho','partial','training','cap','protocol','conditions'):
            cc=copy.deepcopy(c);aa=copy.deepcopy(a)
            if mode=='rho':cc['response_parameters']['responsiveness']=.5
            if mode=='partial':aa.pop()
            if mode=='training':aa[0]['provenance']['parameter_role']='training_only_validation'
            if mode=='cap':cc['max_trials']=8
            if mode=='protocol':cc['study']['tasks']['MAB']['protocol']='short'
            if mode=='conditions':cc['study']['conditions'].remove('F')
            with self.subTest(mode=mode),self.assertRaises(ValidationError):runner.validate_plan(cc,aa)

    def test_common_streams_exclude_condition_and_calibration_is_separate(self):
        c,a=self.inputs();actor=a[0]
        for t in runner.TASKS:
            self.assertNotEqual(runner.stream(c,actor,0,t),runner.stream(c,actor,0,t,True))
            self.assertNotEqual(runner.stream(c,actor,0,t),runner.stream(c,actor,1,t))
            for cal in (True,False):self.assertEqual(runner.baseline_rollout(actor,c,0,t,cal),runner.baseline_rollout(actor,c,0,t,cal))

    def test_gzip_commit_is_sealed_and_does_not_accept_changed_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'state.json.gz';v=runner.sealed({'task':'TBS','total':4});runner.write_gzip(p,v)
            self.assertEqual(runner.verify_seal(runner.read_gzip(p)),v)
            bad=runner.read_gzip(p);bad['total']=5
            with self.assertRaisesRegex(ValidationError,'changed'):runner.verify_seal(bad)
            self.assertFalse(list(Path(tmp).glob('*.tmp')))

    def test_resume_rejects_actor_and_runtime_drift(self):
        # Audit generation is separately tested with real trajectories above.
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'audit_baselines',return_value=[]):
            root=Path(tmp)/'run';m,actors,_=runner.prepare(root,CONFIG)
            self.assertEqual(m['planned_jobs'],186)
            self.assertEqual(runner.prepare(root)[0]['sha256'],m['sha256'])
            cached=pilot.read(root/'participants.json');cached[0]['task_models']['MAB']['beta']+=.01;pilot.write(root/'participants.json',cached)
            with self.assertRaisesRegex(ValidationError,'Frozen actors'):runner.prepare(root)
            pilot.write(root/'participants.json',actors)
            with patch.object(runner.pilot,'implementation',return_value={'changed':True}):
                with self.assertRaisesRegex(ValidationError,'Runtime/dependencies'):runner.prepare(root)

    def test_explicit_changed_config_cannot_silently_resume(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'audit_baselines',return_value=[]):
            root=Path(tmp)/'run';runner.prepare(root,CONFIG)
            changed=pilot.read(CONFIG);changed['seed']='a-different-stream'
            changed['participants_file']=str(ROOT/'socratic_prototype/data/empirical_20261105_v2/participants.all.json')
            path=Path(tmp)/'changed.json';pilot.write(path,changed)
            with self.assertRaisesRegex(ValidationError,'Supplied configuration'):runner.prepare(root,path)

    def test_resigned_calibration_posterior_or_feedback_tampering_is_rejected(self):
        c,actors=self.inputs();actor=runner.actor_spec(actors[0]);c=copy.deepcopy(c)
        for task in runner.TASKS:c['study']['tasks'][task]['protocol']='short'
        m={'sha256':'engineering-fixture','configuration':c};case={'participant':actor['id'],'repeat':0,'mechanism':'current'}
        seed=runner.stream(c,actor,0,'MAB',True);env=runner.Environment('MAB','short',seed);model=runner.Participant(actor,'MAB','null')
        trials=[];inputs=[];history=[]
        for i in range(1,env.total+1):
            ev=env.evaluation('calibration_fixture',i);base,p,effect=model.distribution(ev,None)
            choice=runner.select(p,runner.uniform(seed,'choice',i))
            if runner.uniform(seed,'omission',i)<effect['omission_probability']:choice='NO_RESPONSE'
            fb=env.outcome(ev,choice);model.observe(ev,fb)
            trials.append({'index':i,'baseline_probabilities':base,'assisted_probabilities':p,'effect':effect,'intervention':None,
                           'choice':choice,'outcome':fb['outcome'],'evaluator_state':env.evaluator_state()})
            ne={**ev,'trial_id':i};nf={**fb,'trial_id':i};inputs.extend([ne,nf]);history.append({**nf,**runner.get_task('MAB').history_context(ne)})
        profile=runner.get_task('MAB').calibrate(history)
        value={'kind':'calibration','manifest_sha256':m['sha256'],'case':case,
               'run':{'task':'MAB','condition':'A','completed':True,'session_id':'calibration_fixture','environment_seed':seed,'trials':trials,'metrics':env.metrics()},
               'public':{'profile':profile,'inputs':inputs,'profile_sha256':pilot.fingerprint(profile),'inputs_sha256':pilot.fingerprint(inputs)}}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'checkpoint.json.gz';runner.write_gzip(path,runner.sealed(value));runner.check_record(path,m,case,actor)
            for mode in ('profile','feedback','probability'):
                bad=copy.deepcopy(value)
                if mode=='profile':bad['public']['profile']['samples']+=1
                if mode=='feedback':bad['public']['inputs'][1]['outcome']+=100
                if mode=='probability':bad['run']['trials'][0]['assisted_probabilities']['blue1']+=.01
                bad['public']['profile_sha256']=pilot.fingerprint(bad['public']['profile']);bad['public']['inputs_sha256']=pilot.fingerprint(bad['public']['inputs'])
                runner.write_gzip(path,runner.sealed(bad))
                with self.subTest(mode=mode),self.assertRaises(ValidationError):runner.check_record(path,m,case,actor)


class AnalysisTest(unittest.TestCase):
    def fixture(self):
        actors=[];results=[]
        # Unequal groups distinguish actor weighting from equal-profile means.
        for p,(profile,split,gain) in enumerate([('MAB-specialised','evaluation',3),('MAB-specialised','evaluation',0),
                ('TBS-specialised','evaluation',-3),('Dual-regime','evaluation',0),('Low-expression','evaluation',0),
                ('Low-expression','development',6)]):
            actor={'id':'actor'+str(p),'original_profile':profile,'provenance':{'split':split}};actors.append(actor)
            for r in range(3):
                rows=[]
                for t in runner.TASKS:
                    for c in runner.CONDITIONS:
                        base=100 if t=='MAB' else 12
                        change=0 if c=='A' else gain if c=='E' else 0
                        # Exact integer reversal across repetitions must classify as same.
                        if p==1 and c=='E':change=(-1,0,1)[r]
                        rows.append({'participant':actor['id'],'profile':profile,'split':split,'repeat':r,'task':t,'condition':c,
                                     'primary_total':base+change,'score':1000+change*100,'interventions':int(c!='A')})
                results.append({'rows':rows})
        m={'sha256':'fixture','engineering':False,'planned_jobs':18,'configuration':{'repeats':3,'study':{'tasks':{t:{'protocol':'full'} for t in runner.TASKS}}}}
        return m,actors,results

    def test_primary_evaluation_is_separate_and_units_do_not_mix(self):
        with tempfile.TemporaryDirectory() as tmp:report=runner.analyse(Path(tmp),*self.fixture())
        self.assertTrue(report['complete']);self.assertEqual(report['primary_scope'],'evaluation')
        selected=[r for r in report['groups'] if r['profile']=='all' and r['contrast']=='E-A']
        e=next(r for r in selected if r['scope']=='evaluation' and r['task']=='MAB')
        d=next(r for r in selected if r['scope']=='development' and r['task']=='MAB')
        self.assertEqual((e['participants'],e['mean_effect']),(5,0))
        self.assertEqual((d['participants'],d['mean_effect']),(1,6))
        self.assertEqual(e['unit'],'reward-points')
        t=next(r for r in selected if r['scope']=='development' and r['task']=='TBS')
        self.assertAlmostEqual(t['mean_effect'],25)
        self.assertEqual(t['unit'],'target-attainment-percentage-points')
        person=next(r for r in report['individual_results'] if r['participant']=='actor1' and r['task']=='TBS' and r['contrast']=='E-A')
        self.assertEqual(person['net_primary_total'],0);self.assertEqual(person['mean_effect'],0)
        macro=next(r for r in report['profile_macro_averages'] if r['scope']=='evaluation' and r['task']=='MAB' and r['contrast']=='E-A')
        self.assertEqual(macro['profiles'],4);self.assertNotEqual(macro['mean_effect'],e['mean_effect'])

    def test_partial_actor_does_not_enter_matched_aggregate(self):
        m,a,r=self.fixture();r.pop()
        with tempfile.TemporaryDirectory() as tmp:v=runner.analyse(Path(tmp),m,a,r)
        self.assertFalse(v['complete']);self.assertNotIn('actor5',v['complete_participants'])

    def test_engineering_completion_cannot_be_scientific_completion(self):
        m,a,r=self.fixture();m['engineering']=True
        with tempfile.TemporaryDirectory() as tmp:v=runner.analyse(Path(tmp),m,a,r)
        self.assertTrue(v['execution_complete']);self.assertFalse(v['complete'])


if __name__=='__main__':unittest.main()
