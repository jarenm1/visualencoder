import unittest

import torch

from sim_rl.counting import summarize_counts

# The tensors are float32, so compare means at float32 precision.
PLACES = 6


class SummarizeCountsTest(unittest.TestCase):
    def setUp(self):
        self.estimate = torch.tensor([1.0, 2.0, 4.0])
        self.truth = torch.tensor([1.0, 3.0, 3.0])
        self.summary = summarize_counts(self.estimate, self.truth)

    def test_overall_error_statistics(self):
        self.assertEqual(self.summary["flights"], 3)
        self.assertAlmostEqual(self.summary["true_mean"], 7 / 3, places=PLACES)
        self.assertAlmostEqual(self.summary["estimate_mean"], 7 / 3, places=PLACES)
        self.assertAlmostEqual(self.summary["mean_abs_error"], 2 / 3, places=PLACES)
        self.assertAlmostEqual(self.summary["mean_signed_error"], 0.0, places=PLACES)
        self.assertAlmostEqual(self.summary["exact"], 1 / 3, places=PLACES)
        self.assertAlmostEqual(self.summary["within_one"], 1.0, places=PLACES)

    def test_bands_hold_only_flights_with_truth_in_range(self):
        bands = self.summary["by_true_count"]
        self.assertEqual(set(bands), {"1-2", "3-5"})
        self.assertEqual(bands["1-2"]["flights"], 1)
        self.assertAlmostEqual(bands["1-2"]["exact"], 1.0, places=PLACES)
        self.assertEqual(bands["3-5"]["flights"], 2)
        self.assertAlmostEqual(bands["3-5"]["mean_estimate"], 3.0, places=PLACES)
        self.assertAlmostEqual(bands["3-5"]["mean_abs_error"], 1.0, places=PLACES)
        self.assertAlmostEqual(bands["3-5"]["exact"], 0.0, places=PLACES)


if __name__ == "__main__":
    unittest.main()
