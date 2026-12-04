"""Live pilot helpers that run without a simulator: goal distance, heading, saliency and the memory map."""
import io
import unittest

import numpy as np
from PIL import Image

from live_pilot import (EVIDENCE_COLOR, MEMORY_ALPHA_EVIDENCE, MEMORY_ALPHA_SEEN, UNEXPLORED_COLOR, drone_forward,
                        evidence_image, goal_distance, saliency_point)
from sim_rl.memory import GRID


class GoalDistanceTest(unittest.TestCase):
    def test_distance_to_the_box_surface_is_zero_inside_and_positive_outside(self):
        diagnostics = np.zeros(27)
        diagnostics[3:6] = (10.0, 0.0, 0.0)      # goal centre
        diagnostics[24:27] = (2.0, 1.0, 1.0)     # half-size
        self.assertAlmostEqual(goal_distance(diagnostics), 8.0)
        diagnostics[0:3] = (9.0, 0.5, 0.0)       # inside the box
        self.assertEqual(goal_distance(diagnostics), 0.0)


class DroneForwardTest(unittest.TestCase):
    def test_identity_faces_negative_z(self):
        np.testing.assert_allclose(drone_forward(np.array([0.0, 0.0, 0.0, 1.0])), (0.0, 0.0, -1.0), atol=1e-12)

    def test_quarter_turn_left_about_y_faces_negative_x(self):
        half = np.sqrt(0.5)
        np.testing.assert_allclose(drone_forward(np.array([0.0, half, 0.0, half])), (-1.0, 0.0, 0.0), atol=1e-12)


class SaliencyPointTest(unittest.TestCase):
    def test_no_saliency_is_the_origin(self):
        self.assertEqual(saliency_point(None, 2, 4), (0, 0))

    def test_top_left_patch_centre_in_device_coordinates(self):
        x, y = saliency_point(0, rows=2, columns=4)
        self.assertAlmostEqual(x, -0.75)
        self.assertAlmostEqual(y, 0.5)

    def test_bottom_right_patch_centre(self):
        x, y = saliency_point(7, rows=2, columns=4)
        self.assertAlmostEqual(x, 0.75)
        self.assertAlmostEqual(y, -0.5)


class EvidenceImageTest(unittest.TestCase):
    def decode(self, evidence, seen):
        png = evidence_image(evidence, seen)
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))

    def test_evidence_seen_and_unexplored_cells_are_coloured_and_alpha_scaled(self):
        evidence = np.zeros((GRID, GRID), dtype=np.float32)
        seen = np.zeros((GRID, GRID), dtype=np.float32)
        evidence[0, 0] = 1.0                  # obstacle evidence
        seen[0, 1] = 1.0                      # looked at, no evidence
        image = self.decode(evidence, seen)
        self.assertEqual(tuple(image[0, 0]), (*EVIDENCE_COLOR, round(max(MEMORY_ALPHA_EVIDENCE, MEMORY_ALPHA_SEEN))))
        self.assertEqual(tuple(image[0, 1]), (*UNEXPLORED_COLOR, round(MEMORY_ALPHA_SEEN)))
        self.assertEqual(image[1, 1, 3], 0)   # never seen: transparent


if __name__ == "__main__":
    unittest.main()
