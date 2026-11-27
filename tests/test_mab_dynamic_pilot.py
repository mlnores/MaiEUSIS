"""Frozen inputs, chronological fitting and resumption guards."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_dynamic_pilot as pilot
from socratic_prototype.reconstruction import mab_dynamic as model
from test_mab_dynamic import history,parameters


class DynamicPilotTest(unittest.TestCase):
    def test_only_one_coordinator_can_own_a_run(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'.runner.lock'
            with pilot.lease(path):
                with self.assertRaisesRegex(ValueError,'Another coordinator'):
                    with pilot.lease(path):pass

    def test_fresh_run_statistics_are_portable_json(self):
        p=parameters('M0');rows,_=model.simulate('M0',p,model.GLOBAL_DEFAULT,'serialized-statistics')
        actor={'id':'fixture','original_profile':'MAB-specialised','provenance':{'split':'development'},
               'task_models':{'MAB':{'alpha_plus':.4,'alpha_minus':.3,'beta':2.}}}
        fitted={'population':model.GLOBAL_DEFAULT,'actors':{'fixture':{'parameters':p}}}
        r=pilot.simulation_worker((actor,rows,'M0',fitted,{'seed':'serialization-test','simulation_repeats':1}))
        json.dumps(r,allow_nan=False)
        self.assertEqual(len(r['draws']),1)

    def test_training_fit_ignores_later_feedback_and_later_rt(self):
        prior=model.default_prior([history()]);p=parameters('M0')
        rows,_=model.simulate('M0',p,model.GLOBAL_DEFAULT,'chronological-fit-test')
        changed=copy.deepcopy(rows)
        for row in changed[150:]:row['outcome']=-row['outcome'];row['response_ms']=3500 if not row['timed_out'] else None
        cfg={'training_cutoff':150,'starts':1,'maxiter':150}
        a=pilot.fit_worker(('same',rows,'M0',prior,model.GLOBAL_DEFAULT,cfg,'train',None))
        b=pilot.fit_worker(('same',changed,'M0',prior,model.GLOBAL_DEFAULT,cfg,'train',None))
        self.assertEqual(a['parameters'],b['parameters']);self.assertEqual(a['counts']['trials'],150)
        self.assertEqual(a['prediction']['counts']['trials'],50)
        self.assertNotEqual(a['prediction']['joint_nll'],b['prediction']['joint_nll'])

    def test_checkpoint_tampering_and_missing_preflight_are_rejected(self):
        v=pilot.seal({'manifest':'test','value':2});pilot.checked(v)
        with self.assertRaisesRegex(ValueError,'seal'):pilot.checked({**v,'value':3})
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);pilot.write(root/'preflight.json',pilot.seal({'ready':False,'manifest_sha256':'test'}))
            with self.assertRaisesRegex(ValueError,'preflight'):pilot.gate(root,{'sha256':'test'})

    def test_population_location_update_matches_penalty_minimum(self):
        base=model.default_prior([history()]);params=[{k:base[k]+d for k in model.names('SOH')} for d in (-.2,.7)]
        pooled=model.pooled_prior(params,base,'SOH')
        for k in model.names('SOH'):
            gradient=(pooled[k]-base[k])+sum(pooled[k]-p[k] for p in params)
            self.assertAlmostEqual(gradient,0.,places=12)

    def test_joint_model_cannot_silently_enter_legacy_assistance_interface(self):
        from socratic_prototype.agents import validate_participant
        from socratic_prototype.records import ValidationError
        with self.assertRaises(ValidationError):
            validate_participant({'id':'new_actor','source':'test','task_models':{'MAB':{
                'model':model.VERSION,'parameters':parameters('SOH'),'population':model.GLOBAL_DEFAULT}}})


if __name__=='__main__':unittest.main()
