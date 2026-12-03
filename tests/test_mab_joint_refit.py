import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_joint_refit as fitting
from socratic_prototype.reconstruction import mab_dynamic as model
from test_mab_dynamic import parameters


class FullHRefitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parameters=parameters('H')
        cls.parameters.update(rt_conflict=.6,rt_location=-.2)
        cls.history,_=model.simulate('H',cls.parameters,model.GLOBAL_DEFAULT,'full-H-refit-test')

    def test_all_ten_gradient_components_and_probabilities_match_frozen_actor(self):
        check=fitting.check_reference(model,self.history,self.parameters,model.GLOBAL_DEFAULT,150)
        self.assertLess(check['maximum_gradient_error'],1e-7)

    def test_full_joint_gradient_matches_independent_finite_differences(self):
        data=fitting.design(model,self.history,80)
        keys=model.names('H');theta=np.array([self.parameters[k] for k in keys])
        prior=model.default_prior([self.history[:80]])
        means=np.array([prior[k] for k in keys]);scales=np.array([model.PRIOR_SCALES[k] for k in keys])
        value,gradient=fitting.objective(theta,model,data,means,scales)
        for j in range(len(keys)):
            plus,minus=theta.copy(),theta.copy();plus[j]+=1e-5;minus[j]-=1e-5
            numeric=(fitting.objective(plus,model,data,means,scales)[0]-fitting.objective(minus,model,data,means,scales)[0])/2e-5
            self.assertAlmostEqual(gradient[j],numeric,delta=1e-5,msg=keys[j])

    def test_all_ten_parameters_are_fitted_with_reference_consistency(self):
        prior=model.default_prior([self.history[:100]])
        result=fitting.fit(model,self.history[:100],prior,model.GLOBAL_DEFAULT,seed=17)
        self.assertTrue(result['converged'])
        self.assertEqual(set(result['parameters']),set(model.names('H')))
        self.assertNotEqual(result['parameters']['rt_location'],self.parameters['rt_location'])
        self.assertNotEqual(result['parameters']['omission_logit'],self.parameters['omission_logit'])

    def test_population_initialization_and_all_rounds_ignore_the_suffix(self):
        original={'one':self.history,'two':self.history}
        altered=copy.deepcopy(original)
        for history in altered.values():history[80:]=[{'invalid_future':True}]*120
        for mode in ('pooled','fixed_base'):
            a=fitting.cohort_fit(model,original,['one','two'],mode,lambda who:17,cutoff=80)
            b=fitting.cohort_fit(model,altered,['one','two'],mode,lambda who:17,cutoff=80)
            self.assertEqual(a,b)

    def test_shared_first_round_reuse_does_not_change_fixed_base_results(self):
        histories={'one':self.history,'two':self.history}
        pooled=fitting.cohort_fit(model,histories,['one','two'],'pooled',lambda who:17,cutoff=80)
        original=fitting.cohort_fit(model,histories,['one','two'],'fixed_base',lambda who:17,cutoff=80)
        reused=fitting.cohort_fit(model,histories,['one','two'],'fixed_base',lambda who:17,cutoff=80,first_round=pooled['trace'][0]['fits'])
        self.assertEqual(original,reused)
        self.assertEqual(original['base_prior'],original['final_prior'])
        expected=model.pooled_prior([pooled['trace'][1]['fits'][who]['parameters'] for who in ['one','two']],pooled['base_prior'],'H')
        self.assertEqual(expected,pooled['final_prior'])

    def test_numerical_rescue_is_recorded_and_uses_same_initial_starts(self):
        original=fitting.minimize
        calls=[]
        def optimize(*args,**kwargs):
            result=original(*args,**kwargs)
            calls.append(kwargs['options'])
            if len(calls)<=3:result.success=False
            return result
        prior=model.default_prior([self.history[:80]])
        with patch.object(fitting,'minimize',side_effect=optimize):
            result=fitting.fit(model,self.history[:80],prior,model.GLOBAL_DEFAULT,17)
        self.assertTrue(result['numerical_rescue'])
        self.assertEqual(len(calls),6)
        self.assertEqual(calls[-1]['maxiter'],2000)


if __name__=='__main__':unittest.main()
