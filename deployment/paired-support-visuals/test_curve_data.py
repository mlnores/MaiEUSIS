from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import curve_data as curves


class CurveTests(unittest.TestCase):
    def test_final_multiplier_requires_success(self):
        base={'points_after':550,'outcome':0,'multiplier':1.1,'target':595}
        self.assertEqual(curves.block_attained(base),(0,5500))
        self.assertEqual(curves.block_attained(dict(base,outcome=145)),(1,6050))

    def test_tied_rank_slots_are_fractional(self):
        all_tied=curves.rank_allocations([[7,7,7,7,7]])
        np.testing.assert_array_equal(all_tied,np.full((5,5),20.))
        first_tied=curves.rank_allocations([[10,10,7,5,1]])
        np.testing.assert_array_equal(first_tied[0],[50,50,0,0,0])
        np.testing.assert_array_equal(first_tied[1],[50,50,0,0,0])
        np.testing.assert_array_equal(first_tied.sum(axis=0),[100]*5)
        np.testing.assert_array_equal(first_tied.sum(axis=1),[100]*5)

    def test_attainment_progress_uses_completed_block_denominator(self):
        row=np.arange(25)
        result=curves.transform('TBS',row)
        self.assertEqual(len(result),24)
        np.testing.assert_array_equal(result,[100.]*24)
        self.assertEqual(curves.transform('MAB',[0,100,200]).tolist(),[0.,100.,200.])

    def test_weighted_bootstrap_matches_direct_paired_resampling(self):
        n=4;draws=500;seed=42
        x=np.array([[0,1,2],[0,2,5],[0,-1,-2],[0,7,9]],dtype=float)
        ix=np.random.default_rng(seed).integers(0,n,(draws,n))
        expected=x[ix].mean(axis=1)
        actual=curves.bootstrap_weights(n,seed,draws)@x
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-14)


if __name__=='__main__':unittest.main()
