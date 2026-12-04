"""Evaluation protocol: the episode floor and the checkpoint selection score."""
import unittest
from types import SimpleNamespace

from sim_rl.protocol import MIN_EPISODES, check_episodes, selection_success


def _mode(success):
    return {"policy": {"success": success}}


class CheckEpisodesTest(unittest.TestCase):
    def test_accepts_the_minimum_and_returns_the_result(self):
        result = {"episodes": MIN_EPISODES}
        self.assertIs(check_episodes(result), result)

    def test_rejects_fewer_episodes(self):
        with self.assertRaisesRegex(RuntimeError, f"{MIN_EPISODES - 1} episodes"):
            check_episodes({"episodes": MIN_EPISODES - 1})


class SelectionSuccessTest(unittest.TestCase):
    def test_uses_gps_success_alone_without_no_gps_training(self):
        result = {"gps": _mode(0.8), "no_gps": _mode(0.1)}
        self.assertEqual(selection_success(result, SimpleNamespace(no_gps_fraction=0.0)), 0.8)

    def test_averages_both_modes_when_no_gps_episodes_are_trained(self):
        result = {"gps": _mode(0.8), "no_gps": _mode(0.1)}
        self.assertAlmostEqual(selection_success(result, SimpleNamespace(no_gps_fraction=0.25)), 0.45)


if __name__ == "__main__":
    unittest.main()
