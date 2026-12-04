"""Failure taxonomy relations and size buckets on hand-built layouts (CPU, no simulator)."""
import unittest

import numpy as np

from sim_rl.failures import BACKGROUND, category_name, neighbourhoods, relation, size_report


def box(x, z, asset, cls):
    return {"min": [x - 0.5, 0.0, z - 0.5], "max": [x + 0.5, 0.0, z + 0.5], "asset": asset, "class": cls}


class RelationTest(unittest.TestCase):
    def setUp(self):
        self.objects = [box(0, 0, "sedan", "car"),        # 0: target
                        box(5, 0, "oak", "tree"),         # 1: other class
                        box(9, 0, "truck", "car"),        # 2: same class, other asset
                        box(20, 0, "sedan", "car"),       # 3: same asset, other surroundings
                        box(30, 0, "sedan", "car")]       # 4: same asset, same surroundings as 3
        self.context = [frozenset({"oak"}), frozenset(), frozenset(), frozenset({"truck"}), frozenset({"truck"})]

    def test_relations(self):
        cases = {-1: BACKGROUND, 0: None, 1: "other_class", 2: "look_alike_appearance",
                 3: "look_alike_context"}
        for peak, expected in cases.items():
            with self.subTest(peak=peak):
                self.assertEqual(relation(peak, 0, self.objects, self.context), expected)
        self.assertEqual(relation(4, 3, self.objects, self.context), "look_alike_identical")


class NeighbourhoodTest(unittest.TestCase):
    def test_radius_separates_neighbours_from_distant_objects(self):
        objects = [box(0, 0, "a", "car"), box(3, 0, "b", "car"), box(30, 0, "c", "car")]
        self.assertEqual(neighbourhoods(objects, radius=10.0), [frozenset({"b"}), frozenset({"a"}), frozenset()])


class CategoryNameTest(unittest.TestCase):
    def test_visible_frames_name_the_hit_or_the_cause(self):
        self.assertEqual(category_name(True, True, False, "other_class"), "correct")
        self.assertEqual(category_name(True, False, False, "other_class"), "other_class")

    def test_absent_frames_are_prefixed_unless_correctly_silent(self):
        self.assertEqual(category_name(False, False, True, "other_class"), "correct")
        self.assertEqual(category_name(False, False, False, "other_class"), "false_other_class")


class SizeReportTest(unittest.TestCase):
    def test_buckets_count_visible_frames_by_target_size(self):
        visible = np.array([True, True, False])
        size = np.array([2, 20, 2])
        correct = np.array([True, False, True])
        report = size_report(visible, size, correct)
        self.assertEqual(report["1-4 patches"], {"frames": 1, "correct": 1.0})
        self.assertEqual(report["5-12 patches"], {"frames": 0, "correct": None})
        self.assertEqual(report["13-30 patches"], {"frames": 1, "correct": 0.0})


if __name__ == "__main__":
    unittest.main()
