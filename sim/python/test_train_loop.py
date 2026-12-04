"""Training loop: learning-curve record decoding and validation-based checkpoint selection."""
import unittest

from sim_rl.ppo import LOSS_NAMES, RESULT_WIDTH
from sim_rl.train_loop import _Selection, training_record


class TrainingRecordTest(unittest.TestCase):
    def test_decodes_every_slot_of_the_finish_rollout_layout(self):
        # Values equal their index, so each decoded field names the slot it was read from.
        record = training_record(100, 2.5, [float(i) for i in range(RESULT_WIDTH)])
        self.assertEqual((record["steps"], record["elapsed_seconds"]), (100, 2.5))
        self.assertEqual(record["completed_episodes"], 1.0)
        self.assertEqual(record["episode_return"], 4.0)
        self.assertEqual(record["explore_completed"], 5.0)
        self.assertAlmostEqual(record["explore_tiles_mean"], 6.0 / 5.0)
        self.assertAlmostEqual(record["confusion_rate"], 8.0 / 7.0)
        self.assertEqual(record[LOSS_NAMES[0]], 9.0)
        self.assertEqual(record["bucket_completed"], [18.0, 19.0, 20.0])
        self.assertEqual(record["bucket_success"], [21.0, 22.0, 23.0])
        self.assertEqual(record["bucket_collision"], [24.0, 25.0, 26.0])
        self.assertEqual(record["bucket_out_of_bounds"], [27.0, 28.0, 29.0])
        self.assertEqual(record["weights_used"], [30.0, 31.0, 32.0])
        self.assertEqual(record["weights_next"], [33.0, 34.0, 35.0])
        self.assertEqual(record["success_ema"], [36.0, 37.0, 38.0])

    def test_ratios_are_undefined_when_their_denominator_is_zero(self):
        values = [float(i) for i in range(RESULT_WIDTH)]
        values[1], values[5], values[7] = 0.0, 0.0, 0.0
        record = training_record(0, 0.0, values)
        self.assertIsNone(record["episode_return"])
        self.assertIsNone(record["explore_tiles_mean"])
        self.assertIsNone(record["confusion_rate"])


class SelectionTest(unittest.TestCase):
    def test_only_strict_improvements_become_the_best(self):
        selection = _Selection()
        improved = [selection.observe({"selection_success": s}) for s in (0.1, 0.3, 0.2, 0.3)]
        self.assertEqual(improved, [True, True, False, False])
        self.assertEqual(selection.best_success, 0.3)
        self.assertEqual(selection.stale, 2)

    def test_an_improvement_resets_the_stale_count(self):
        selection = _Selection()
        for score in (0.5, 0.4, 0.4, 0.6):
            selection.observe({"selection_success": score})
        self.assertEqual(selection.best_success, 0.6)
        self.assertEqual(selection.stale, 0)


if __name__ == "__main__":
    unittest.main()
