import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_omission_model as head
import mab_omission_simulation as simulation
import mab_omission_summary as summary
import mab_trend_models as old
import mab_trend_simulation as batch
import mab_refit_metrics as metrics
from socratic_prototype.reconstruction import mab_dynamic as model
from test_mab_dynamic import parameters


class OmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parameters=parameters('H');cls.history,_=model.simulate('H',cls.parameters,model.GLOBAL_DEFAULT,'omission-unit')

    def test_logistic_gradients_finite_differences(self):
        y=(np.random.default_rng(16).random((7,150))<.015).astype(float);prior=head.base_prior(y)
        for temporal in (False,True):
            theta=np.append(np.full(7,prior),-1.3) if temporal else np.full(7,prior)
            value,gradient=head.objective(theta,y,prior,temporal)
            for j in range(len(theta)):
                high,low=theta.copy(),theta.copy();high[j]+=1e-5;low[j]-=1e-5
                actual=(head.objective(high,y,prior,temporal)[0]-head.objective(low,y,prior,temporal)[0])/2e-5
                self.assertAlmostEqual(actual,gradient[j],delta=1e-7)

    def test_profile_solver_matches_independent_joint_optimizer(self):
        x=head.progress(np.arange(1,151));y=(np.random.default_rng(18).random((10,150))<expit(-5-3*x)).astype(float);prior=head.base_prior(y)
        for temporal in (False,True):
            fitted=head.fit(y,prior,temporal);theta=np.array(fitted['intercepts']+([fitted['slope']] if temporal else []))
            reference=minimize(head.objective,np.append(np.full(10,prior),0.) if temporal else np.full(10,prior),args=(y,prior,temporal),
                jac=True,method='L-BFGS-B',bounds=[head.INTERCEPT_BOUNDS]*10+([head.SLOPE_BOUNDS] if temporal else []),
                options={'ftol':1e-14,'gtol':1e-9,'maxiter':1000})
            self.assertTrue(reference.success);self.assertAlmostEqual(fitted['objective'],reference.fun,places=8)
            np.testing.assert_allclose(theta,reference.x,atol=2e-5,rtol=0)

    def test_no_events_and_all_events_are_finite_and_KKT_checked(self):
        for y in (np.zeros((4,150)),np.ones((4,150))):
            for temporal in (False,True):
                fitted=head.cohort(y,temporal)
                self.assertTrue(all(r['projected_gradient_max']<1e-7 for r in fitted['trace']))
                self.assertTrue(math.isfinite(fitted['trace'][-1]['objective']))

    def test_strong_decrease_handles_shared_slope_bound(self):
        y=np.tile(np.r_[np.ones(100),np.zeros(100)],(30,1))
        fitted=head.fit(y,head.base_prior(y),True)
        self.assertEqual(fitted['slope'],-8.);self.assertTrue(fitted['slope_at_bound'])

    def test_zero_shared_trend_exactly_nests_constant_emission(self):
        y=(np.random.default_rng(9).random((3,200))<.01).astype(float);a=np.array([-5.,-4.,-6.])
        self.assertEqual(head.objective(a,y,-4.,False)[0],head.objective(np.append(a,0.),y,-4.,True)[0])

    def test_prefix_priors_and_updates_never_read_future_rows(self):
        a={'one':self.history,'two':self.history};b=copy.deepcopy(a)
        for rows in b.values():rows[100:]=[{'future':'unreadable'}]*100
        for temporal in (False,True):self.assertEqual(head.from_histories(a,list(a),100,temporal),head.from_histories(b,list(b),100,temporal))
        prior=model.default_prior([self.history[:100],self.history[:100]])['omission_logit']
        self.assertEqual(prior,head.from_histories(a,list(a),100,False)['base_prior'])

    def test_same_conditional_choices_RT_and_responded_value_component(self):
        v=metrics.task_values(model,self.history);base=old.score(model,'H',self.history,self.parameters,v,150,200)
        om=self.parameters['omission_logit'];miss=np.array([r['timed_out'] for r in self.history[150:]],dtype=float)
        base['source_omission_nll']=float(np.sum(np.logaddexp(0,om)-miss*om))
        a=head.score(base,self.history,v,om,0.);b=head.score(base,self.history,v,om,-2.)
        for key in ('choice_loss','brier','rt_loss','probabilities','rt_locations','responded_choice_component'):self.assertEqual(a[key],b[key])
        self.assertAlmostEqual(a['value_bias'],base['value_bias'],places=9)
        self.assertAlmostEqual(a['joint_loss'],base['joint_loss'],places=12)
        self.assertNotEqual(a['omission_component'],b['omission_component'])

    def test_zero_trend_batch_arrays_are_bit_exact_archived_H(self):
        random=simulation.streams(model,'omission-zero-batch',8);mask=[i%9!=0 for i in range(200)]
        a=simulation.simulate(model,self.parameters,self.parameters['omission_logit'],0.,random,mask)
        b=batch.simulate(model,self.parameters,random,mask)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        simulation.checks(model,self.parameters,self.parameters['omission_logit'],0.,random,mask,a)

    def test_signed_nonzero_sampler_matches_independent_scalar(self):
        random=simulation.streams(model,'omission-signed-batch',8);mask=[i%7!=0 for i in range(200)]
        for slope in (-3.,2.):
            a=simulation.simulate(model,self.parameters,-4.,slope,random,mask)
            simulation.checks(model,self.parameters,-4.,slope,random,mask,a)

    def test_matched_signal_generation_preserves_expected_full_timeout_count(self):
        for slope in (-2.,2.):
            intercept=head.matched_intercept(.006,slope)
            self.assertAlmostEqual(float(np.mean(head.probabilities(intercept,slope,np.arange(1,201)))),.006,places=13)

    def test_recovery_reports_cohorts_and_handles_signed_numpy_comparisons(self):
        cases=[]
        for family,truth in zip(head.FAMILIES,(0.,-2.,2.,-1.)):
            for error in (-.1,.1):
                scores={v:{k:.1 for k in ('omission_loss','omission_brier','count_bias','omission_component','probability_RMSE')}
                    for v in ('constant','shared_time','known_process')}
                cases.append({'family':family,'true_slope':truth,'estimated_slope':truth+error,'individual':[{'scores':scores} for _ in range(3)]})
        result=summary.recovery_summary(cases)
        self.assertEqual(result['constant']['estimated_slope']['cohorts'],2)
        self.assertEqual(result['decrease']['slope_sign_accuracy'],1.)
        self.assertAlmostEqual(result['increase']['slope_RMSE'],.1)


if __name__=='__main__':unittest.main()
