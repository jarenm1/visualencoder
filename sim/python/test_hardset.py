"""Look-alike detection and visibility balancing for the hard set (CPU, no simulator)."""
import unittest

import numpy as np

from sim_rl.hardset import look_alike_entries, visibility_balanced


def box(x_min, x_max, cls):
    return {"min": [x_min, 0.0, 0.0], "max": [x_max, 0.0, 0.0], "class": cls}


class LookAlikeTest(unittest.TestCase):
    def test_same_class_within_range_marks_the_entry(self):
        layout = [box(0, 1, "tree"), box(5, 6, "tree"), box(100, 101, "tree"), box(2, 3, "rock")]
        # Targets: tree at 0-1 has a tree 4 m away; tree at 100-101 has none within 15 m; the rock
        # sits 1 m from the first tree but is another class.
        flags = look_alike_entries(np.array([True, True, True]), np.array([0, 2, 3]), layout)
        self.assertEqual(flags.tolist(), [True, False, False])

    def test_unsolvable_entries_are_never_marked(self):
        layout = [box(0, 1, "tree"), box(5, 6, "tree")]
        flags = look_alike_entries(np.array([False, True]), np.array([0, 1]), layout)
        self.assertEqual(flags.tolist(), [False, True])


class VisibilityBalancedTest(unittest.TestCase):
    def setUp(self):
        self.solvable = np.ones(6, bool)
        self.bucket = np.array([0, 0, 1, 1, 2, 2])

    def test_full_draw_takes_every_entry_once(self):
        picks = visibility_balanced(np.random.default_rng(0), self.solvable, self.bucket, 6)
        self.assertEqual(sorted(picks.tolist()), [0, 1, 2, 3, 4, 5])

    def test_partial_draw_spreads_across_buckets_in_thirds(self):
        picks = visibility_balanced(np.random.default_rng(0), self.solvable, self.bucket, 4)
        self.assertEqual(len(set(picks.tolist())), 4)
        self.assertEqual(np.bincount(self.bucket[picks], minlength=3).tolist(), [1, 2, 1])


if __name__ == "__main__":
    unittest.main()
