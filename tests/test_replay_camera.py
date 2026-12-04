import math
import unittest

import numpy as np

from visenc.replay_camera import CAMERA_OFFSET, UPTILT, pose_at

FIELDS = ['world_x', 'world_y', 'world_z', 'quat_x', 'quat_y', 'quat_z', 'quat_w']


def _state(position, quaternion):
    return np.array([*position, *quaternion], dtype=np.float64)


class PoseAtTest(unittest.TestCase):
    def test_identity_orientation_looks_up_by_the_native_uptilt(self):
        pose = pose_at(_state([1., 2., 3.], [0., 0., 0., 1.]), FIELDS)
        self.assertAlmostEqual(pose.yaw, 0.)
        self.assertAlmostEqual(pose.pitch, UPTILT)
        self.assertAlmostEqual(pose.roll, 0.)
        np.testing.assert_allclose(pose.position, np.array([1., 2., 3.]) + CAMERA_OFFSET)

    def test_quarter_turn_about_up_axis_sets_yaw(self):
        half = math.pi / 4
        pose = pose_at(_state([0., 0., 0.], [0., math.sin(half), 0., math.cos(half)]), FIELDS)
        self.assertAlmostEqual(pose.yaw, math.pi / 2)
        self.assertAlmostEqual(pose.pitch, UPTILT)


if __name__ == '__main__':
    unittest.main()
