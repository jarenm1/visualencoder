import unittest

import numpy as np
import torch

from sim_rl.mine import ROUND_STEP_STRIDE
from sim_rl.refine import PATCHES_PER_FRAME, sample_patches, same_flight_partners


class SameFlightPartnersTest(unittest.TestCase):
    def test_partners_are_same_flight_frames_within_the_step_window(self):
        catalog = np.array([5, 5, 5, 7])
        step = np.array([0, 50, 150, 0])
        partners = [sorted(p.tolist()) for p in same_flight_partners(catalog, step)]
        self.assertEqual(partners, [[1], [0, 2], [1], []])

    def test_frames_of_different_rounds_never_partner(self):
        catalog = np.array([5, 5])
        step = np.array([0, ROUND_STEP_STRIDE])
        partners = [p.tolist() for p in same_flight_partners(catalog, step)]
        self.assertEqual(partners, [[], []])


class SamplePatchesTest(unittest.TestCase):
    def test_small_objects_are_kept_whole_and_frame_is_capped(self):
        labels = torch.full((1, 40), -1, dtype=torch.long)
        labels[0, :3] = 0
        labels[0, 3:33] = 1
        rows, cols, objects = sample_patches(labels, np.random.default_rng(0))
        self.assertEqual(len(rows), PATCHES_PER_FRAME)
        self.assertEqual(len(set(cols.tolist())), PATCHES_PER_FRAME)
        self.assertEqual(int((objects == 0).sum()), 3)
        self.assertEqual(int((objects == 1).sum()), PATCHES_PER_FRAME - 3)


if __name__ == "__main__":
    unittest.main()
