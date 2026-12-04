"""Goal crop geometry, precision lookup, and the checkpoint preprocessing registry."""
import unittest

import torch

from sim_rl.features import PREPROCESSING, crop_goals, precision_of, square_goal_box


class PrecisionTest(unittest.TestCase):
    def test_each_precision_round_trips_through_its_checkpoint_string(self):
        for precision, preprocessing in PREPROCESSING.items():
            self.assertEqual(precision_of(preprocessing), precision)

    def test_unknown_preprocessing_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown encoder preprocessing"):
            precision_of("not-a-preprocessing-string")


class SquareGoalBoxTest(unittest.TestCase):
    def test_grows_by_margin_and_squares_inside_the_frame(self):
        boxes = torch.tensor([[0.4, 0.4, 0.5, 0.5]])       # side 0.1 -> 0.1 * 1.3 = 0.13
        torch.testing.assert_close(square_goal_box(boxes), torch.tensor([[0.385, 0.385, 0.515, 0.515]]))

    def test_box_at_the_right_edge_is_shifted_back_inside(self):
        boxes = torch.tensor([[0.95, 0.5, 1.0, 0.6]])      # side from the taller edge: 0.1 * 1.3
        torch.testing.assert_close(square_goal_box(boxes), torch.tensor([[0.87, 0.485, 1.0, 0.615]]))

    def test_degenerate_box_gets_the_minimum_crop_side(self):
        boxes = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        torch.testing.assert_close(square_goal_box(boxes), torch.tensor([[0.475, 0.475, 0.525, 0.525]]))


class CropGoalsTest(unittest.TestCase):
    def test_full_frame_crop_is_the_identity(self):
        torch.manual_seed(0)
        images = torch.rand(2, 3, 8, 8)
        full = torch.tensor([[0.0, 0.0, 1.0, 1.0]]).expand(2, 4)
        torch.testing.assert_close(crop_goals(images, full), images, rtol=0, atol=1e-5)

    def test_half_frame_crops_sample_only_their_half(self):
        ramp = torch.arange(8.0).expand(2, 3, 8, 8)          # value = column index
        left = torch.tensor([[0.0, 0.0, 0.5, 1.0]]).expand(2, 4)
        right = torch.tensor([[0.5, 0.0, 1.0, 1.0]]).expand(2, 4)
        self.assertLessEqual(float(crop_goals(ramp, left).max()), 3.5 + 1e-4)
        self.assertGreaterEqual(float(crop_goals(ramp, right).min()), 3.5 - 1e-4)


if __name__ == "__main__":
    unittest.main()
