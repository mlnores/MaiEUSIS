import copy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import demographic_profile_models as demo
import demographic_tbs_simulation as batch
import mab_omission_model as head
import tbs_feature_ablation as ab
import tbs_final_state_refinement as ref
import demographic_profile_study as study
from socratic_prototype.reconstruction import tbs_structure as model


class DemographicProfilesTest(unittest.TestCase):
    def setUp(self):
        self.meta={str(i):{'age_years':20+i*5,'recorded_sex':'f' if i%2 else 'm'} for i in range(8)}
        self.ids=list(self.meta)

    def test_feature_centering_uses_only_training_people(self):
        a=demo.encoding(self.meta,self.ids[:6],'both');changed=copy.deepcopy(self.meta);changed['7']['age_years']=1000
        self.assertEqual(a,demo.encoding(changed,self.ids[:6],'both'))
        np.testing.assert_allclose(demo.covariates(self.meta,self.ids[:6],a).mean(axis=0),0,atol=1e-14)

    def test_prior_regression_excludes_target_labels(self):
        targets=np.arange(12).reshape(6,2)/5
        r=demo.prior_regression(self.meta,self.ids[:6],'both',targets,[0.,0.],[1.,1.])
        a=demo.prior_for(r,self.meta,'7');self.assertEqual(r['training_ids'],self.ids[:6]);self.assertEqual(a.shape,(2,))
        pooled=demo.prior_regression(self.meta,self.ids[:6],'pooled',targets,[.4,-.2],[1.,1.])
        np.testing.assert_array_equal(demo.prior_for(pooled,self.meta,'7'),[.4,-.2])

    def test_population_fold_assignment_excludes_complete_target_fold(self):
        actors=[{'participant_id':str(i),'recorded_sex':'f' if i<24 else 'm'} for i in range(60)]
        assigned=study.folds(actors,5)
        self.assertEqual([sum(v==f for v in assigned.values()) for f in range(5)],[12]*5)
        for who,fold in assigned.items():self.assertNotIn(who,[i for i,f in assigned.items() if f!=fold])

    def test_shared_omission_exactly_matches_frozen_solver(self):
        y=(np.random.default_rng(7).random((8,150))<.01).astype(float)
        a=demo.omission_cohort(y,self.meta,self.ids,'pooled');b=head.cohort(y,True)
        self.assertEqual(a['slope'],b['slope']);self.assertEqual(a['intercepts'],b['intercepts'])

    def test_demographic_omission_handles_absent_training_sex_category(self):
        metadata={i:{**v,'recorded_sex':'m'} for i,v in self.meta.items()};y=np.zeros((8,100));y[0,2]=1
        fitted=demo.omission_cohort(y,metadata,self.ids,'both')
        self.assertAlmostEqual(fitted['beta'][2],0.,delta=1e-6)
        self.assertTrue(all(t['projected_gradient_max']<2e-5 for t in fitted['trace']))

    def test_TBS_zero_prior_matches_original_penalized_fit_and_batch_sampler(self):
        names=list(model.feature_names('goal_history_pair'));p={'features':names,'intercept':-.2,'coefficients':[0.]*len(names),'means':[0.]*len(names),'scales':[1.]*len(names)}
        history,_=model.simulate(p,'goal_history_pair','demographic-unit-history',.01)
        data=ab.matrix(model,history,'goal_previous_gain')
        a,_=demo.fit_tbs(model,data,128,np.zeros(1+len(data['names'])));b,_=ref.fit(model,data,'state_ridge10',128)
        np.testing.assert_allclose(ab.probabilities(data,a),ab.probabilities(data,b),atol=1e-7,rtol=0)
        random=batch.streams(model,'demographic-batch-test',8);arrays=batch.simulate(model,a,random,.02)
        embedded=ref.sampler_parameters(model,a,'goal_previous_gain');batch.checks(model,embedded,random,.02,arrays)
        self.assertEqual(len(batch.draws(arrays)),8)

    def test_missing_final_step_choices_leave_other_forecasts_available(self):
        names=list(model.feature_names('goal_history_pair'));p={'features':names,'intercept':-.2,'coefficients':[0.]*len(names),'means':[0.]*len(names),'scales':[1.]*len(names)}
        history,_=model.simulate(p,'goal_history_pair','missing-final-step-unit',0.)
        for row in history:
            if 64<row['index']<=96 and row['index']%8==0:row.update(timed_out=True,choice='NO_RESPONSE')
        data=ab.matrix(model,history,'goal_previous_gain');candidate,_=ref.fit(model,data,'state_ridge10',64)
        prediction=study.tbs_score(model,history,candidate,64,96)
        self.assertIsNone(prediction['final_choice_loss'])
        self.assertTrue(np.isfinite(prediction['choice_loss']))
        self.assertEqual(len(prediction['prediction']),28)


if __name__=='__main__':unittest.main()
