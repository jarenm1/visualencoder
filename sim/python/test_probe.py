import unittest

from sim_rl.probe import summarize_split


def prediction():
    # Four frames of one bucket and distance band; frame 1 is not visible, so it has no pixel error.
    return {"logit": [0.9, 0.1, 0.8, 0.2],
            "visible": [True, False, True, True],
            "error_px": [4.0, 0.0, 12.0, 8.0],
            "hit": [True, False, False, True],
            "near": [True, False, False, True],
            "on_target": [True, False, True, True],
            "bucket": [0, 0, 0, 0],
            "distance": [5.0, 5.0, 5.0, 5.0],
            "class": [0, 0, 1, 1]}


class SummarizeSplitTest(unittest.TestCase):
    def setUp(self):
        self.summary = summarize_split(prediction(), {"a": 0, "b": 1})

    def test_overall_statistics_use_only_visible_frames_for_pixel_and_hit_metrics(self):
        self.assertEqual(self.summary["frames"], 4)
        self.assertAlmostEqual(self.summary["visible_fraction"], 0.75)
        self.assertEqual(self.summary["visible_frames"], 3)
        self.assertAlmostEqual(self.summary["error_px_mean"], 8.0)
        self.assertAlmostEqual(self.summary["error_px_median"], 8.0)
        self.assertAlmostEqual(self.summary["error_px_p90"], 12.0)
        self.assertAlmostEqual(self.summary["error_patches_mean"], 0.5)
        self.assertAlmostEqual(self.summary["patch_accuracy"], 2 / 3)
        self.assertAlmostEqual(self.summary["within_one_patch"], 2 / 3)
        self.assertAlmostEqual(self.summary["on_target"], 1.0)

    def test_class_groups_split_the_frames(self):
        group_a = self.summary["by_class"]["a"]
        group_b = self.summary["by_class"]["b"]
        self.assertEqual(group_a["frames"], 2)
        self.assertAlmostEqual(group_a["visible_fraction"], 0.5)
        self.assertAlmostEqual(group_a["error_px_mean"], 4.0)
        self.assertEqual(group_b["visible_frames"], 2)
        self.assertAlmostEqual(group_b["error_px_mean"], 10.0)


if __name__ == "__main__":
    unittest.main()
