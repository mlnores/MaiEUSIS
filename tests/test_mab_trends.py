import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_trend_models as trend
import mab_trend_simulation as simulation
import mab_trend_summary as summary
import mab_refit_metrics as values
from socratic_prototype.reconstruction import mab_dynamic as model
from test_mab_dynamic import parameters


class TrendModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=parameters('H');cls.p.update(rt_conflict=.5,rt_location=-.1)
        cls.history,_=model.simulate('H',cls.p,model.GLOBAL_DEFAULT,'trend-tests')

    def params(self,variant):
        return {**self.p,**{k:(.6 if k==trend.CHOICE else -.4) for k in trend.extras(variant)}}

    def test_zero_trends_nest_archived_H_probabilities_and_likelihood(self):
        for variant in trend.VARIANTS:
            p={**self.p,**{k:0. for k in trend.extras(variant)}}
            check=trend.reference_check(model,variant,self.history,p)
            self.assertLess(check['maximum_probability_error'],1e-12)
            result=trend.evaluate(model,variant,np.array([p[k] for k in trend.names(model,variant)]),trend.design(model,self.history,200))
            old=model.likelihood(self.history,'H',self.p)
            self.assertAlmostEqual(result['joint_nll'],old['joint_nll'],places=9)

    def test_all_model_gradients_match_finite_differences(self):
        for variant in trend.VARIANTS:
            p=self.params(variant);keys=trend.names(model,variant);x=np.array([p[k] for k in keys])
            data=trend.design(model,self.history,100);prior=trend.defaults(model,[self.history[:100]])
            means=np.array([prior[k] for k in keys]);widths=trend.scales(model,variant)
            value,gradient=trend.objective(x,model,variant,data,means,widths)
            for j,key in enumerate(keys):
                high,low=x.copy(),x.copy();high[j]+=1e-5;low[j]-=1e-5
                numeric=(trend.objective(high,model,variant,data,means,widths)[0]-trend.objective(low,model,variant,data,means,widths)[0])/2e-5
                self.assertAlmostEqual(gradient[j],numeric,delta=2e-5,msg=variant+' '+key)

    def test_nonzero_trends_match_independent_scalar_predictions(self):
        for variant in ('choice_trend','rt_trend','both_trends'):
            trend.reference_check(model,variant,self.history,self.params(variant))

    def test_RT_trend_does_not_change_choices_given_a_fixed_policy(self):
        a=trend.scalar_trace(model,self.history,self.p)
        b=trend.scalar_trace(model,self.history,{**self.p,trend.TIMING:.75})
        np.testing.assert_array_equal([r['probabilities'] for r in a],[r['probabilities'] for r in b])
        self.assertNotEqual(a[-1]['rt_location'],b[-1]['rt_location'])

    def test_weaker_pooling_changes_only_six_policy_scales(self):
        a,b=trend.scales(model,'H'),trend.scales(model,'weak_H')
        for i,k in enumerate(model.names('H')):self.assertEqual(b[i],a[i]*(2 if k in trend.original.policy.KEYS else 1))
        self.assertEqual(trend.scales(model,'both_trends')[-2:].tolist(),[.5,.5])

    def test_fitting_and_shared_priors_ignore_actual_future_rows(self):
        original={'one':self.history};altered=copy.deepcopy(original);altered['one'][80:]=[{'future':'unreadable'}]*120
        for variant in ('H','weak_H','choice_trend','rt_trend','both_trends'):
            a=trend.cohort_fit(model,original,['one'],variant,lambda who,cut:17,80)
            b=trend.cohort_fit(model,altered,['one'],variant,lambda who,cut:17,80)
            self.assertEqual(a,b)

    def test_score_uses_same_past_only_value_statistic(self):
        task=values.task_values(model,self.history)
        a=trend.score(model,'H',self.history,self.p,task,150,200)
        b=values.evaluate(model,self.history,self.p,model.GLOBAL_DEFAULT,task)
        self.assertAlmostEqual(a['choice_loss'],b['choice_loss'],places=12)
        self.assertAlmostEqual(a['value_bias'],b['value_bias'],places=10)

    def test_batch_full_task_draws_match_scalar_reference_for_every_structure(self):
        streams=simulation.streams(model,'trend-batch-tests',8)
        mask=[i%9!=0 for i in range(200)]
        for variant in trend.STRUCTURES:
            p=self.params(variant);arrays=simulation.simulate(model,p,streams,mask)
            simulation.checks(model,p,streams,mask,arrays)
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'arrays.npz';simulation.save(path,arrays);simulation.verify(path,arrays)
            self.assertEqual(len(simulation.hashes(arrays)),8)
            self.assertEqual(len(simulation.draws(arrays)),8)

    def test_trend_scalar_sampler_zero_case_matches_original_sampler(self):
        a=trend.scalar_simulate(model,self.p,'trend-original-sampler',[True]*200)
        b,_=model.simulate('H',self.p,model.GLOBAL_DEFAULT,'trend-original-sampler')
        self.assertEqual(model.canonical(a),model.canonical(b))

    def test_recovery_averages_repeats_within_person_before_RMSE(self):
        rows=[{'participant':who,'true_choice_progress':truth,'estimated_choice_progress':estimate}
            for who,truth,estimate in (('a',1.,0.),('a',1.,2.),('b',-1.,-2.),('b',-1.,0.))]
        result=summary.parameter_recovery(rows,'choice_progress')
        self.assertEqual(result['participants'],2)
        self.assertEqual(result['RMSE'],0.)
        self.assertAlmostEqual(result['correlation'],1.)

    def test_paired_statistics_preserve_people_and_missing_RT_values(self):
        rows=[{'primary':{'H':{'rt_loss':a},'rt_trend':{'rt_loss':b}}}
            for a,b in ((1.,.5),(2.,1.5),(None,None))]
        result=summary.paired(rows,'primary','rt_trend','H','rt_loss')
        self.assertEqual(result,{'n':2,'mean':-.5,'ci95':[-.5,-.5]})


if __name__=='__main__':unittest.main()
