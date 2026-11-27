"""Public information boundaries, contradictory evidence, response assumptions and latent likelihood."""
import copy
import math
import tempfile
import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from socratic_prototype import adaptive_support as support
from socratic_prototype.tasks import tbs_latent as latent
from socratic_prototype.tasks.tbs import RULES
from socratic_prototype.records import ValidationError
import needs_cohort_pilot as runner

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'docs/simulation/needs-cohort.json'


def assignment(profile='MAB-specialised',mode='needs'):
    return {'version':support.VERSION,'mode':mode,'prior':{'profile':profile,'scores':{'MAB':1.,'TBS':-1.},'source':'explicit baseline assessment','status':'supplied-baseline'}}


class SupportTest(unittest.TestCase):
    def snapshot(self,choices=('blue1','red1')*4,calibration=0):
        h=[dict(trial_id='t'+str(i),index=i,choice=a,outcome=100,timed_out=False) for i,a in enumerate(choices,1)]
        ctx=support.context({'support_configuration':assignment(),'condition':'F','phase':'assisted','task':'MAB','calibration_profile':{'samples':calibration}},h)
        return {'participant':{'support_context':ctx,'online_task':{'choice_updates':len(h)}},
            'environment':{'arms':[{'arm':'blue1','samples':8,'change':{'posterior':.2}}]}}

    def test_explicit_allowlist_rejects_actor_parameters(self):
        a=assignment();a['prior']['parameters']={'beta':20}
        with self.assertRaises(ValidationError):support.configuration(a)
        with self.assertRaises(ValidationError):support.context({'support_configuration':assignment(),'condition':'C','phase':'assisted'},[])

    def test_observations_can_override_a_strong_profile_and_prior_decays(self):
        s=self.snapshot();r=support.select('MAB',{},s)
        self.assertEqual(r['focus'],'sampling_balance')
        self.assertGreater(r['delivery_adjustment'],0)  # Despite a strong MAB prior.
        older=self.snapshot(calibration=200);r2=support.select('MAB',{},older)
        self.assertLess(r2['prior_weight'],r['prior_weight'])
        s['participant']['online_task']['choice_updates']=1000
        self.assertLess(support.select('MAB',{},s)['prior_weight'],.01)

    def test_prior_only_does_not_change_content(self):
        c={'messages':['Original accepted wording.'],'argument_evaluation':'accepted'}
        s=self.snapshot();s['participant']['support_context']['mode']='prior'
        support.decorate(c,support.select('MAB',{},s),'MAB','socratic')
        self.assertEqual(c['messages'],['Original accepted wording.'])
        self.assertIsNone(c['needs_support']['focus'])

    def test_content_response_is_explicit_and_reference_processing_restores_baseline_rule(self):
        i={'style':'socratic','task':'MAB','needs_support':{'focus':'sampling_balance'},'comparisons':[
            {'option_id':'a','details':{'estimated_value':100}},{'option_id':'b','details':{'estimated_value':0}}]}
        p={'a':.1,'b':.9,'c':0};target=support.processing_target({},p,i)
        self.assertGreater(target['a'],target['b']);self.assertEqual(target['c'],0)
        i['needs_support']['processing']='reference';self.assertIsNone(support.processing_target({},p,i))
        i['style']='direct';self.assertIsNone(support.processing_target({},p,i))

    def test_cold_start_and_full_calibration_do_not_confuse_evidence_counts(self):
        c=assignment();c['withhold_calibration']=True
        support.configuration(c)
        a=self.snapshot(calibration=0);b=self.snapshot(calibration=200)
        self.assertGreater(support.select('MAB',{},a)['prior_weight'],support.select('MAB',{},b)['prior_weight'])


class LatentTest(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(7);z=rng.normal(size=(4,8,3));y=np.array([0,1,-1,1])
        gain=np.array([[[latent.gain_probability(k,side,g) for side in (0,1)] for k in RULES['options']] for g in [0,265,0,245]])
        return z,y,gain

    def test_joint_likelihood_matches_explicit_sum_and_gradient(self):
        z,y,g=self.fixture();beta=np.array([.3,-.2,.8]);penalty=np.array([.001,1.,1.])
        loss,grad=latent.objective(beta,z,y,g,penalty);expected=0
        for i in range(len(y)):
            total=0
            for k in range(8):
                p=1/(1+math.exp(-float(z[i,k]@beta)))
                for a in (0,1):
                    if y[i]>=0 and y[i]!=a:continue
                    total+=(p if a else 1-p)*g[i,k,a]/8
            expected-=math.log(total)
        expected+=.5*np.dot(penalty*beta,beta)
        self.assertAlmostEqual(loss,expected,places=11)
        eps=1e-6
        for j in range(3):
            d=np.zeros(3);d[j]=eps
            numeric=(latent.objective(beta+d,z,y,g,penalty)[0]-latent.objective(beta-d,z,y,g,penalty)[0])/(2*eps)
            self.assertAlmostEqual(grad[j],numeric,places=6)

    def test_zero_gain_keeps_failure_likelihood_and_unknown_action_is_not_imputed(self):
        for pair in RULES['options']:
            self.assertAlmostEqual(latent.gain_probability(pair,0,0),1-pair[0][1])
        self.assertEqual(latent.gain_probability(RULES['options'][0],0,9999),0)

    def test_prechoice_prediction_cannot_read_current_gain(self):
        p={'model':latent.MODEL,'features':list(latent.FEATURES),'intercept':.2,'coefficients':[.1]*10,'means':[0]*10,'scales':[1]*10}
        row={'index':129,'block':17,'remaining':8,'target':595,'multiplier':1.1,'points_before':0,'outcome':0,'choice':'safe','timed_out':False}
        a,_=latent.predictive([row],p);changed={**row,'outcome':250};b,_=latent.predictive([changed],p)
        self.assertEqual(a['mean_choice_log_loss'],b['mean_choice_log_loss'])
        self.assertNotEqual(a['mean_joint_log_loss'],b['mean_joint_log_loss'])


class PilotTest(unittest.TestCase):
    def test_full_grid_and_sanitized_priors(self):
        c,study,actors,_=runner.load_plan(CONFIG);runner.validate_plan(c,actors)
        self.assertEqual(len(actors)*c['repeats'],372)
        self.assertEqual(len(runner.CONDITIONS)*2*372,6696)
        self.assertEqual(set(runner.support_assignment(c,actors[0],'E_needs')['prior']),{'profile','scores','source','status'})
        self.assertIsNone(runner.support_assignment(c,actors[0],'A'))
        self.assertEqual(len(runner.checkpoint_paths(Path('/unused'))),20)

    def test_refined_arms_use_same_seed_and_no_actor_refit(self):
        c,_,actors,_=runner.load_plan(CONFIG);a=actors[0]
        first=runner.baseline_rollout(a,c,0,'MAB')
        for arm in runner.CONDITIONS:
            runner.support_assignment(c,a,arm)
        self.assertEqual(first,runner.baseline_rollout(a,c,0,'MAB'))



class FidelityMetricsTest(unittest.TestCase):
    def test_new_vector_scores_and_behaviour_match_serial_environment(self):
        import mab_fidelity_pilot as fidelity
        from socratic_prototype.tasks.mab_execution import Environment
        from socratic_prototype.tasks.mab import ARMS
        from socratic_prototype.tasks import mab_empirical as mab
        from socratic_prototype.empirical.evaluation import metrics
        actors=runner.pilot.read(ROOT/'socratic_prototype/data/empirical_20261105_v2/participants.all.json')
        a=actors[0];pars=a['task_models']['MAB'];repeats=3;seed=123;omission=.1
        expected=fidelity.simulate(a,pars,repeats,seed,omission)
        draws=np.random.default_rng(seed).random((200,repeats,5))
        for r in range(repeats):
            def uniform(seed,channel,index,*keys):
                slot=(0 if keys[0]=='blue' else 1) if channel=='jump' else 3
                return float(draws[index-1,r,slot])
            env=Environment('full','fixture',uniform);q=dict.fromkeys(ARMS,0.);h=[]
            for i in range(1,201):
                ev=env.evaluation('fixture',i);p=mab.probabilities(q,pars['beta']);u=draws[i-1,r,2];total=0;choice=ARMS[-1]
                for arm in ARMS:
                    total+=p[arm]
                    if u<total:choice=arm;break
                missed=draws[i-1,r,4]<omission;fb=env.outcome(ev,'NO_RESPONSE' if missed else choice)
                row={**fb,'choice_eligible':not missed,'model_eligible':not missed}
                mab.update(q,row,pars['alpha_plus'],pars['alpha_minus']);h.append(row)
            actual=metrics('MAB',h,pars)
            keys=['MAB_FinalAccumulatedPoints','MAB_SwitchRate_Overall','MAB_PostPositiveStayRate_Overall',
                'MAB_PostNonPositiveSwitchRate_Overall','MAB_ExplorationRate_Stable','MAB_ExplorationRate_Volatile']
            np.testing.assert_allclose(expected[r],[actual[k] for k in keys],atol=1e-12)

if __name__=='__main__':unittest.main()
