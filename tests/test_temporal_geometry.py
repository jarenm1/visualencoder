import unittest

import numpy as np

from visenc.city import Pose
from visenc.temporal_experiments import RANGE_SCALE_M
from visenc.temporal_geometry import GAPS, body_axes, metrics, relative_motion


def _pose(position, yaw):
    return Pose(np.asarray(position, dtype=np.float64), yaw, 0., 0., 1.)


class RelativeMotionTest(unittest.TestCase):
    def test_first_pose_is_the_reference_frame(self):
        rotation, displacement = relative_motion([_pose([3., 0., -7.], 0.4), _pose([3., 0., -7.], 0.4)])
        np.testing.assert_allclose(rotation[0], np.eye(2), atol=1e-12)
        np.testing.assert_allclose(displacement[0], [0., 0.], atol=1e-12)

    def test_forward_travel_is_expressed_in_the_body_frame(self):
        # Travelling 20 m along -Z at yaw 0 is one range unit straight ahead.
        rotation, displacement = relative_motion([_pose([0., 0., 0.], 0.), _pose([0., 0., -RANGE_SCALE_M], 0.)])
        np.testing.assert_allclose(rotation[1], np.eye(2), atol=1e-12)
        np.testing.assert_allclose(displacement[1], [1., 0.], atol=1e-12)

    def test_body_axes_are_orthonormal(self):
        axes = body_axes(np.linspace(-np.pi, np.pi, 7))
        np.testing.assert_allclose(axes @ np.swapaxes(axes, -1, -2), np.broadcast_to(np.eye(2), (7, 2, 2)),
                                   atol=1e-12)


class MetricsTest(unittest.TestCase):
    paths, gaps = 4, len(GAPS)

    def _records(self, present, absent):
        confidence = np.empty((self.paths, 3, self.gaps))
        confidence[:, :2] = present
        confidence[:, 2] = absent
        # Bearing and range error are zero for the two present paths, so they are plausible at every gap.
        zeros = np.zeros((self.paths, 2, self.gaps))
        return zeros, zeros, confidence

    def test_perfect_presence_is_recovered_at_every_gap(self):
        validation = self._records(present=0.9, absent=0.2)
        test = self._records(present=0.9, absent=0.1)
        rows = metrics(validation, test, seed=17)['gaps']
        for label, row in rows.items():
            with self.subTest(gap=label):
                self.assertEqual(row['recall'], 1.)
                self.assertEqual(row['false_memory_paths'], 0)
                self.assertEqual(row['presence_auroc'], 1.)

    def test_present_scores_below_threshold_are_missed_at_that_gap_only(self):
        validation = self._records(present=0.9, absent=0.2)
        test = self._records(present=0.9, absent=0.1)
        test[2][:, :2, 1] = 0.1  # below the validation threshold of 0.2 at the second gap
        rows = metrics(validation, test, seed=17)['gaps']
        self.assertEqual(rows['0s']['recall'], 1.)
        self.assertEqual(rows['1s']['recall'], 0.)


if __name__ == '__main__':
    unittest.main()
