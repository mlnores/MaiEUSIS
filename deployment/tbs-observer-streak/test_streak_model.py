import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import streak_model as model
import numpy as np


def row(index,choice='safe',outcome=100,timed_out=False):
    return {'index':index,'trial_id':'fixture'+str(index),'choice':choice,'outcome':outcome,
            'timed_out':timed_out,'block':(index-1)//8+1,'remaining':8-(index-1)%8,
            'target':595,'multiplier':1.1,'points_before':0,'points_after':outcome}


class StreakTests(unittest.TestCase):
    def test_choice_and_outcome_runs_are_separate(self):
        state=model.StreakState()
        for r in (row(1),row(2),row(3,outcome=0)):state.observe(r)
        view=state.view(model.public_event(row(4)))
        self.assertEqual(view,{'previous':'safe','length':3,'success':False,'outcome_length':1})
        state.observe(row(4,outcome=0))
        self.assertEqual(state.view(model.public_event(row(5)))['outcome_length'],2)
        state.observe(row(5,'risky',100))
        self.assertEqual(state.view(model.public_event(row(6)))['length'],1)

    def test_block_boundary_does_not_create_a_switch(self):
        state=model.StreakState()
        for i in range(1,9):state.observe(row(i))
        self.assertIsNone(state.view(model.public_event(row(9,'risky'))))
        state.observe(row(9,'risky'))
        self.assertEqual(state.view(model.public_event(row(10)))['length'],1)

    def test_omission_breaks_streak_without_becoming_failure(self):
        state=model.StreakState();state.observe(row(1))
        state.observe(row(2,'NO_RESPONSE',0,True))
        self.assertIsNone(state.view(model.public_event(row(3))))
        state.observe(row(3,'safe',0))
        view=state.view(model.public_event(row(4)))
        self.assertEqual(view['length'],1);self.assertEqual(view['outcome_length'],1);self.assertFalse(view['success'])

    def test_capped_bins_preserve_one_two_three_four_five_plus(self):
        state=model.StreakState()
        for i in range(1,8):
            state.observe(row(i,'risky',100))
            ev=model.public_event(row(i+1));view=state.view(ev)
            values=dict(zip(model.names('outcome_streak'),model.features('outcome_streak',ev,view)))
            for name,length in zip(model.DURATION,(2,3,4,5)):
                self.assertEqual(values[name],float(min(i,5)==length))
            self.assertEqual(values['success_run_4+'],float(i>=4))
            self.assertEqual(values['failure_run_4+'],0.)

    def test_prediction_projection_excludes_current_response_and_gain(self):
        a=row(3);b=dict(a,choice='risky',outcome=0,points_after=99999,historical_offer='poison',future='poison')
        self.assertEqual(model.public_event(a),model.public_event(b))
        self.assertEqual(model.public_event(a)['options'],[])

    def test_sequential_boundary(self):
        state=model.StreakState()
        with self.assertRaises(ValueError):state.observe(row(2))
        state.observe(row(1))
        with self.assertRaises(ValueError):state.view(model.public_event(row(1)))
        with self.assertRaises(ValueError):state.view(model.public_event(row(3)))

    def test_training_ignores_all_later_feedback(self):
        history=[row(i,'risky' if i%3==0 else 'safe',0 if i%4==0 else 100) for i in range(1,193)]
        other=copy.deepcopy(history)
        for r in other[128:]:r.update(choice='risky',outcome=9999)
        a,b=(model.training_design(h,128) for h in (history,other))
        for key in ('x','y','offset'):np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(a['indices'],b['indices'])
        self.assertTrue(all(32<i<=128 and (i-1)%8!=0 for i in a['indices']))

    def test_exact_contextual_reference_fresh_and_continued(self):
        historical=[row(i) for i in range(1,129)]
        for continued,start in ((False,1),(True,129)):
            new=model.Forecast(historical,'contextual',continuation=continued)
            original=model.ContextForecast(historical)
            for i in range(start,start+16):
                r=row(i,'risky' if i%3 else 'safe');ev=model.public_event(r)
                self.assertEqual(new.predict(ev),original.predict(ev))
                new.observe(r);original.observe(r)

    def test_success_coefficient_changes_switching_in_both_directions(self):
        variant='last_outcome';coefs=np.zeros(len(model.names(variant)))
        coefs[model.names(variant).index('success')]=2.
        for previous in ('safe','risky'):
            p=model.Forecast([],variant,coefs);base=model.Forecast([],'contextual')
            first=row(1,previous);p.observe(first);base.observe(first)
            ev=model.public_event(row(2));other='risky' if previous=='safe' else 'safe'
            self.assertGreater(p.predict(ev)[other],base.predict(ev)[other])
            self.assertAlmostEqual(sum(p.predict(ev).values()),1.)

    def test_analytic_gradient_and_empty_training_prior(self):
        x=np.array([[1.,0.],[1.,1.],[1.,-1.]])
        y=np.array([1.,0.,1.]);offset=np.array([.2,-.3,.1]);prior=np.array([.1,-.1]);beta=np.array([.2,.3])
        _,gradient=model.objective(beta,x,y,offset,prior,2.)
        for j in range(2):
            delta=np.eye(2)[j]*1e-5
            approx=(model.objective(beta+delta,x,y,offset,prior,2.)[0]-model.objective(beta-delta,x,y,offset,prior,2.)[0])/2e-5
            self.assertAlmostEqual(gradient[j],approx,places=7)
        result,details=model.fit(np.empty((0,2)),np.array([]),np.array([]),prior,10.)
        np.testing.assert_array_equal(result,prior);self.assertEqual(details['observations'],0)

    def test_external_actor_guard_uses_recorded_original_path(self):
        import observer_study as study
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'private.json';path.write_text('{"fixture":true}')
            receipt={'retained_actor_path':str(path.resolve()),'retained_actor_inputs_sha256':study.sha(path)}
            study.check_actor_source(receipt)
            path.write_text('{"fixture":false}')
            with self.assertRaises(ValueError):study.check_actor_source(receipt)


if __name__=='__main__':unittest.main()
