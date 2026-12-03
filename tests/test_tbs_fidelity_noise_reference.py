from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from tbs_fidelity_noise_reference import reference


class TBSNoiseReferenceTest(unittest.TestCase):
    def test_reference_excludes_the_replica_from_its_center(self):
        value = reference([[0., 2.], [1., 3.]], [1., 2.])
        self.assertEqual(value['observed_mae'], 0.)
        self.assertEqual(value['model_expected_leave_one_out_mae'], 2.)
        self.assertEqual(value['replicate_cohort_mae_95_interval'], [2., 2.])
        self.assertFalse(value['observed_mae_inside_reference_interval'])

    def test_constant_replicas_have_zero_reference_error(self):
        value = reference([[5., 5., 5.]], [5.])
        self.assertEqual(value['model_expected_leave_one_out_mae'], 0.)
        self.assertTrue(value['observed_mae_inside_reference_interval'])

    def test_incompatible_cohort_shapes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            reference([[0., 2.], [1., 3.]], [1.])


if __name__ == '__main__':
    unittest.main()
