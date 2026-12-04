"""Curriculum lane layout, EMA observation, promotion, and validation."""
import unittest

import torch

from sim_rl.curriculum import APPEARANCE_LANE, START_WEIGHTS, Curriculum, fixed_lanes
from sim_rl.native import CURRICULUM_WIDTH

CPU = torch.device("cpu")


class LaneLayoutTest(unittest.TestCase):
    def test_fixed_lanes_are_bucket_weights_then_no_gps_appearance_and_hint_mix(self):
        lanes = fixed_lanes(CPU, no_gps=0.2, appearance=0.5, coarse=0.3, wrong=0.1)
        self.assertEqual(tuple(lanes.shape), (CURRICULUM_WIDTH,))
        torch.testing.assert_close(lanes[3:], torch.tensor([0.2, 0.5, 0.3, 0.1]))
        self.assertAlmostEqual(float(lanes[APPEARANCE_LANE]), 0.5, places=6)

    def test_adaptive_curriculum_starts_from_start_weights(self):
        curriculum = Curriculum("adaptive", CPU, no_gps_fraction=0.0)
        torch.testing.assert_close(curriculum.lanes()[:3], torch.tensor(START_WEIGHTS))
        self.assertEqual(tuple(curriculum.lanes().shape), (CURRICULUM_WIDTH,))


class EmaTest(unittest.TestCase):
    def test_first_observation_sets_the_rate_then_blends_by_episode_count(self):
        curriculum = Curriculum("adaptive", CPU, no_gps_fraction=0.0)
        curriculum.observe(torch.tensor([10.0, 0.0, 4.0]), torch.tensor([5.0, 0.0, 4.0]))
        torch.testing.assert_close(curriculum.ema, torch.tensor([0.5, 0.0, 1.0]))
        curriculum.observe(torch.tensor([10.0, 0.0, 0.0]), torch.tensor([10.0, 0.0, 0.0]))
        blend = 1 - 0.95 ** 10                      # 1 - (1 - EMA_ALPHA) ** count
        self.assertAlmostEqual(float(curriculum.ema[0]), 0.5 + blend * (1.0 - 0.5), places=5)
        self.assertAlmostEqual(float(curriculum.ema[2]), 1.0, places=6)


class AdvanceTest(unittest.TestCase):
    def test_bucket_with_high_success_promotes_a_step_to_the_next(self):
        curriculum = Curriculum("adaptive", CPU, no_gps_fraction=0.0)
        curriculum.observe(torch.tensor([4.0, 4.0, 0.0]), torch.tensor([4.0, 2.0, 0.0]))
        curriculum.advance()
        torch.testing.assert_close(curriculum.weights, torch.tensor([0.75, 0.2, 0.05]))

    def test_uniform_curriculum_never_moves(self):
        curriculum = Curriculum("uniform", CPU, no_gps_fraction=0.0)
        curriculum.observe(torch.tensor([4.0, 4.0, 4.0]), torch.tensor([4.0, 4.0, 4.0]))
        curriculum.advance()
        torch.testing.assert_close(curriculum.weights, torch.full((3,), 1 / 3))


class ValidationTest(unittest.TestCase):
    def test_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "curriculum must be one of"):
            Curriculum("bogus", CPU, no_gps_fraction=0.0)

    def test_rejects_fraction_outside_unit_interval(self):
        with self.assertRaisesRegex(ValueError, "no_gps_fraction must be in"):
            Curriculum("adaptive", CPU, no_gps_fraction=1.5)

    def test_rejects_hint_mix_above_one(self):
        with self.assertRaisesRegex(ValueError, "must sum to at most 1"):
            Curriculum("adaptive", CPU, no_gps_fraction=0.0, coarse_hint_fraction=0.6, wrong_hint_fraction=0.5)


if __name__ == "__main__":
    unittest.main()
