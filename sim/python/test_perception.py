"""Perception prior and metric aggregation on hand-computed tensors (CPU, no simulator)."""
import math
import unittest

import torch

from sim_rl.perception import CLASSES, GROUND_FAR, HEIGHT_SCALE, class_scores, depth_scores, ground_prior


def proprio(altitude_m):
    row = torch.zeros(1, 12)
    row[0, 2] = -1.0                       # gravity points along -z, so "up" is +z
    row[0, 9] = altitude_m / HEIGHT_SCALE  # altimeter, scaled as the native sensor reports it
    return row


class GroundPriorTest(unittest.TestCase):
    def test_downward_ray_reports_planar_ground_distance_and_elevation(self):
        rays = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])   # straight down, straight up
        prior = ground_prior(proprio(2.0), rays)[0]
        self.assertAlmostEqual(prior[0, 0].item(), math.log(2.0) / math.log(GROUND_FAR), places=6)
        self.assertAlmostEqual(prior[0, 1].item(), -1.0, places=6)
        self.assertEqual(prior[0, 2].item(), 1.0)

    def test_upward_ray_reports_far_plane(self):
        rays = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
        prior = ground_prior(proprio(2.0), rays)[0]
        self.assertAlmostEqual(prior[1, 0].item(), 1.0, places=6)
        self.assertAlmostEqual(prior[1, 1].item(), 1.0, places=6)
        self.assertEqual(prior[1, 2].item(), 0.0)


class DepthScoresTest(unittest.TestCase):
    def test_scores_only_patches_with_ground_truth_geometry_for_depth(self):
        predicted = torch.tensor([2.0, 3.0, 9.0, 5.0])
        truth = torch.tensor([2.0, 4.0, 0.0, 5.0])
        valid = truth > 0
        has_geometry = torch.tensor([True, False, True, True])
        scores = depth_scores(predicted, truth, has_geometry, valid)
        self.assertAlmostEqual(scores["depth_abs_rel"], (0.0 + 0.25 + 0.0) / 3, places=6)
        self.assertAlmostEqual(scores["depth_delta_1.25"], 2 / 3, places=6)
        self.assertAlmostEqual(scores["geometry_accuracy"], 0.5, places=6)


class ClassScoresTest(unittest.TestCase):
    def test_iou_mean_and_vehicle_precision_recall(self):
        building, vehicle = CLASSES.index("building"), CLASSES.index("vehicle")
        predicted = torch.tensor([0, building, vehicle, vehicle])   # one false-positive vehicle
        truth = torch.tensor([0, building, vehicle, 0])
        scores = class_scores(predicted, truth)
        self.assertAlmostEqual(scores["class_iou"]["none"], 0.5, places=6)
        self.assertAlmostEqual(scores["class_iou"]["building"], 1.0, places=6)
        self.assertAlmostEqual(scores["class_iou"]["vehicle"], 0.5, places=6)
        self.assertIsNone(scores["class_iou"]["vegetation"])
        self.assertIsNone(scores["class_iou"]["prop"])
        self.assertAlmostEqual(scores["class_miou"], 2 / 3, places=6)
        self.assertAlmostEqual(scores["vehicle_recall"], 1.0, places=6)
        self.assertAlmostEqual(scores["vehicle_precision"], 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
