import copy
import math
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_belief_models as b
import mab_belief_simulation as sim
import mab_joint_refit as old
from socratic_prototype.reconstruction import mab_structure as model


class BeliefLearningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior=model.default_prior([[{'response_ms':700.,'timed_out':False}]])
        cls.p={k:prior[k] for k in model.names('H')};cls.p.update(rt_location=-.4,log_rt_scale=-1.,rt_conflict=.2)
        cls.random=sim.streams(model,'belief-unit-fixture',4);cls.mask=[True]*200
        arrays=sim.simulate(model,'H',cls.p,-4.,-2.,cls.random,cls.mask);cls.history=sim.original.history(model,arrays,0)

    def test_initial_payoffs_are_unknown_and_only_stable_evidence_learns_templates(self):
        state=b.Belief('colour_belief');np.testing.assert_array_equal(state.predict(1),np.zeros(6))
        for r in self.history[:50]:state.observe(r,model.ARMS)
        expected=np.ones((6,3))
        for r in self.history[:50]:
            if not r['timed_out']:expected[model.ARMS.index(r['choice']),0 if r['outcome']>0 else 1 if r['outcome']==0 else 2]+=1
        np.testing.assert_array_equal(state.counts,expected)
        for r in self.history[50:]:state.observe(r,model.ARMS)
        np.testing.assert_array_equal(state.counts,expected)

    def test_colour_feedback_transfers_only_within_colour(self):
        for variant in ('arm_belief','colour_belief'):
            state=b.Belief(variant);state.index=50;state.counts[:]=[8,2,1]
            other=copy.deepcopy(state)
            row={'index':51,'choice':'blue1','timed_out':False,'model_eligible':True,'outcome':100}
            state.observe(row,model.ARMS);other.observe({**row,'outcome':0},model.ARMS)
            a,c=state.predict(52),other.predict(52)
            self.assertNotEqual(a[0],c[0]);self.assertEqual(a[3],c[3])
            self.assertEqual(a[1]==c[1],variant=='arm_belief')

    def test_timeout_and_loss_cannot_reveal_parity(self):
        state=b.Belief('colour_belief');state.index=50;state.counts[:]=[8,2,1]
        for timeout in (True,False):
            a=copy.deepcopy(state);a.predict(51);prior=a.prior.copy();a.observe({'index':51,'choice':'NO_RESPONSE' if timeout else 'blue1','timed_out':timeout,'model_eligible':not timeout,'outcome':-200 if timeout else -100},model.ARMS)
            np.testing.assert_allclose(a.posterior,prior,atol=1e-16)

    def test_future_feedback_cannot_enter_earlier_predictions_or_templates(self):
        a=b.design(model,self.history,100,'colour_belief');changed=copy.deepcopy(self.history)
        for r in changed[100:]:r.update(choice='red3',outcome=200,timed_out=False)
        c=b.design(model,changed,100,'colour_belief')
        np.testing.assert_array_equal(a['belief_values'],c['belief_values']);self.assertEqual(a['learned_counts'],c['learned_counts'])

    def test_joint_gradient_matches_numerical_derivative_for_both_beliefs(self):
        for variant in b.VARIANTS:
            data=b.design(model,self.history,150,variant);p={**self.p,**({b.WEIGHT:.37} if variant!='H' else {})};x=np.array([p[k] for k in b.names(model,variant)])
            r=b.evaluate(model,variant,x,data);numerical=approx_derivative(lambda theta:b.evaluate(model,variant,theta,data)['joint_nll'],x,method='3-point').ravel()
            np.testing.assert_allclose(r['gradient'],numerical,atol=2e-6,rtol=2e-6)

    def test_zero_coefficient_nests_original_H_likelihood_and_policy(self):
        expected=old.evaluate(model,np.array([self.p[k] for k in model.names('H')]),old.design(model,self.history,200))
        for variant in b.VARIANTS:
            p={**self.p,**({b.WEIGHT:0.} if variant!='H' else {})};data=b.design(model,self.history,200,variant);r=b.evaluate(model,variant,np.array([p[k] for k in b.names(model,variant)]),data)
            self.assertAlmostEqual(r['joint_nll'],expected['joint_nll'],delta=1e-9);np.testing.assert_allclose(r['probabilities'],expected['probabilities'],atol=1e-14,rtol=0)
            b.projection(model,self.history,variant,p)

    def test_batch_fresh_learners_match_independent_scalar_full_paths(self):
        for variant in b.VARIANTS:
            for weight in ((-.4,.5) if variant!='H' else (0.,)):
                p={**self.p,**({b.WEIGHT:weight} if variant!='H' else {})};arrays=sim.simulate(model,variant,p,-4.,-2.,self.random,self.mask)
                sim.checks(model,variant,p,-4.,-2.,self.random,self.mask,arrays)
        zero=sim.simulate(model,'colour_belief',{**self.p,b.WEIGHT:0.},-4.,-2.,self.random,self.mask)
        base=sim.original.simulate(model,self.p,-4.,-2.,self.random,self.mask)
        for k in ('choices','outcomes','rt_available'):np.testing.assert_array_equal(zero[k],base[k])
        np.testing.assert_allclose(zero['response_ms'],base['response_ms'],atol=1e-10,rtol=1e-13)


if __name__=='__main__':unittest.main()
