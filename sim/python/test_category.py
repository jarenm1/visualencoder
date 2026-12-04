"""Category reference alternates and type grouping (CPU, no simulator)."""
import unittest

import numpy as np
import torch

from sim_rl.category import CategoryReferences, group_by_type

LAYOUT = [{"asset": "car"}, {"asset": "truck"}, {"asset": "truck"}, {"asset": "car"}]


class GroupByTypeTest(unittest.TestCase):
    def test_entries_sort_by_type_with_offsets_and_counts(self):
        order, first, counts = group_by_type(np.array([1, 0, 1, 2]), 4)
        self.assertEqual(order.tolist(), [1, 0, 2, 3])
        self.assertEqual(counts.tolist(), [1, 2, 1, 0])
        self.assertEqual(first.tolist(), [0, 1, 3, 4])


class AlternateTest(unittest.TestCase):
    def setUp(self):
        # Entries target layout objects 1 (truck), 2 (truck), 0 (car).
        self.references = CategoryReferences(np.array([1, 2, 0]), LAYOUT, "cpu")
        self.index = torch.tensor([0, 1, 2])

    def test_alternate_is_another_object_of_the_same_type(self):
        picked = self.references.alternate(self.index, generator=torch.Generator().manual_seed(0))
        self.assertIn(int(picked[0]), (0, 1))
        self.assertIn(int(picked[1]), (0, 1))

    def test_single_object_type_keeps_its_own_entry(self):
        picked = self.references.alternate(self.index, generator=torch.Generator().manual_seed(0))
        self.assertEqual(int(picked[2]), 2)


if __name__ == "__main__":
    unittest.main()
