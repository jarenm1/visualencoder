"""Native field and patch-grid layout that the CUDA environment binds from its metadata."""
import unittest
from types import SimpleNamespace

from sim_rl.native import CURRICULUM_WIDTH, FIELD_COUNT, PATCH, field_specifications, patch_grid


class PatchGridTest(unittest.TestCase):
    def test_patch_grid_counts_whole_patches(self):
        env = SimpleNamespace(height=48, width=64)
        self.assertEqual(patch_grid(env), (48 // PATCH, 64 // PATCH))


class FieldSpecificationsTest(unittest.TestCase):
    def setUp(self):
        self.specifications = field_specifications(4, 64, 48)

    def test_one_specification_per_field(self):
        self.assertEqual(len(self.specifications), FIELD_COUNT)

    def test_camera_images_are_environment_by_rgb_by_height_by_width(self):
        self.assertIn(((4, 3, 48, 64), "<f4"), self.specifications)

    def test_curriculum_lanes_are_one_shared_vector(self):
        self.assertIn(((CURRICULUM_WIDTH,), "<f4"), self.specifications)


if __name__ == "__main__":
    unittest.main()
