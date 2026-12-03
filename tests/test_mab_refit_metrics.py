from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mab_refit_metrics as metrics
import mab_discrepancy_diagnostics as audit
import mab_refit_calibration as study
from socratic_prototype.reconstruction import mab_dynamic as model
from test_mab_dynamic import parameters


class RefitMetricsTest(unittest.TestCase):
    def test_matched_statistic_agrees_with_frozen_actor_and_previous_decomposition(self):
        p=parameters('H')
        history,_=model.simulate('H',p,model.GLOBAL_DEFAULT,'refit-metric-tests')
        values=metrics.task_values(model,history)
        current=metrics.evaluate(model,history,p,model.GLOBAL_DEFAULT,values)
        prior=audit.local_audit(model,history,'H',dict(actors=p,population=model.GLOBAL_DEFAULT),'train')
        heldout=[r for r in prior if r['index']>150]
        self.assertAlmostEqual(current['value_bias'],sum(r['choice_value_residual'] for r in heldout),places=10)
        np.testing.assert_allclose(current['heldout_probabilities'],[r['choice_probabilities'] for r in heldout],atol=1e-14)

    def test_refit_minus_oracle_cancels_realized_action_values(self):
        p=parameters('H');q={**p,'log_beta':p['log_beta']+.2}
        history,_=model.simulate('H',p,model.GLOBAL_DEFAULT,'estimation-decomposition')
        values=metrics.task_values(model,history)
        a=metrics.evaluate(model,history,p,model.GLOBAL_DEFAULT,values)
        b=metrics.evaluate(model,history,q,model.GLOBAL_DEFAULT,values)
        changed={**values,'chosen_expected_values':[x+17 for x in values['chosen_expected_values']]}
        c=metrics.evaluate(model,history,p,model.GLOBAL_DEFAULT,changed)
        d=metrics.evaluate(model,history,q,model.GLOBAL_DEFAULT,changed)
        self.assertAlmostEqual(a['value_bias']-b['value_bias'],c['value_bias']-d['value_bias'],places=10)

    def test_zero_tail_count_does_not_imply_zero_conditional_probability(self):
        result=study.calibration([0.,1.,2.,3.],10.)
        self.assertEqual(result['upper_tail_fraction'],0.)
        self.assertGreater(result['tail_fraction_monte_carlo_95'][1],0.)
        self.assertEqual(result['cohorts'],4)
        self.assertEqual(result['null_mean'],1.5)


if __name__=='__main__':unittest.main()
