import types
import unittest
from pathlib import Path

import numpy as np

from sim_rl.replay import (COLLISION_COLUMN, COLUMN, DONE_COLUMN, FAILURE_KINDS, OUT_OF_BOUNDS_COLUMN,
                           REPLAY_OUTCOMES, SEED_LIMIT, SPLIT_SEEDS, SUCCESS_COLUMN, TARGET_FIELDS,
                           check_single_episode, episode_length, episode_outcome, requested_seed,
                           saliency_bytes, summarize)

WIDTH = max(COLUMN.values()) + 1


class EpisodeLengthTest(unittest.TestCase):
    def test_counts_frames_through_first_terminal_transition(self):
        transitions = np.zeros((5, 2, WIDTH))
        transitions[3, 1, DONE_COLUMN] = 1
        self.assertEqual(episode_length(transitions, 1), 4)

    def test_environment_without_terminal_transition_raises(self):
        transitions = np.zeros((5, 2, WIDTH))
        with self.assertRaises(RuntimeError):
            episode_length(transitions, 0)


class SingleEpisodeTest(unittest.TestCase):
    def episode(self, frames=4):
        rows = np.zeros((frames, WIDTH))
        rows[:, COLUMN["clock"]] = np.arange(frames)
        return rows

    def test_one_target_and_clock_from_zero_passes(self):
        check_single_episode(self.episode(), 0)

    def test_target_change_mid_episode_raises(self):
        episode = self.episode()
        episode[2, COLUMN[TARGET_FIELDS[0]]] = 1.0
        with self.assertRaises(RuntimeError):
            check_single_episode(episode, 0)

    def test_clock_restart_raises(self):
        episode = self.episode()
        episode[2:, COLUMN["clock"]] = np.arange(2)
        with self.assertRaises(RuntimeError):
            check_single_episode(episode, 0)


class EpisodeOutcomeTest(unittest.TestCase):
    def terminal(self, column=None):
        row = np.zeros(WIDTH)
        if column is not None:
            row[column] = 1.0
        return row

    def test_outcome_priority_matches_terminal_flags(self):
        self.assertEqual(episode_outcome(self.terminal(SUCCESS_COLUMN)), "success")
        self.assertEqual(episode_outcome(self.terminal(COLLISION_COLUMN)), "collision")
        self.assertEqual(episode_outcome(self.terminal(OUT_OF_BOUNDS_COLUMN)), "out_of_bounds")
        self.assertEqual(episode_outcome(self.terminal()), "timeout")


class RequestedSeedTest(unittest.TestCase):
    def test_default_seed_comes_from_split(self):
        self.assertEqual(requested_seed(types.SimpleNamespace(split="train", seed=None)), SPLIT_SEEDS["train"])

    def test_explicit_seed_is_used(self):
        self.assertEqual(requested_seed(types.SimpleNamespace(split="train", seed=7)), 7)

    def test_seed_outside_unsigned_64_bits_is_rejected(self):
        with self.assertRaises(ValueError):
            requested_seed(types.SimpleNamespace(split="train", seed=SEED_LIMIT))
        with self.assertRaises(ValueError):
            requested_seed(types.SimpleNamespace(split="train", seed=-1))


class SaliencyBytesTest(unittest.TestCase):
    def test_patch_probabilities_scale_to_frame_maximum_then_in_view(self):
        packed = saliency_bytes(np.array([[0.2, 0.6, 0.2]]))
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(packed.tolist(), [[85, 255, 204]])

    def test_no_patch_mass_gives_zero_patches(self):
        packed = saliency_bytes(np.array([[0.0, 0.0, 1.0]]))
        self.assertEqual(packed.tolist(), [[0, 0, 0]])


class SummarizeTest(unittest.TestCase):
    def test_counts_outcomes_and_failure_kinds_of_diagnosed_environments(self):
        environments = [
            {"outcome": "success", "diagnosis": {"failure_kind": None}},
            {"outcome": "collision", "diagnosis": {"failure_kind": "never_visible"}},
            {"outcome": "timeout"},
        ]
        summary = summarize(Path("/tmp/replay-test"), environments)
        self.assertEqual(summary["environments"], 3)
        self.assertEqual(summary["outcomes"]["success"], 1)
        self.assertEqual(summary["outcomes"]["collision"], 1)
        self.assertEqual(summary["outcomes"]["timeout"], 1)
        self.assertEqual(summary["failure_kinds"]["never_visible"], 1)
        self.assertEqual(set(summary["outcomes"]), set(REPLAY_OUTCOMES))
        self.assertEqual(set(summary["failure_kinds"]), set(FAILURE_KINDS))


if __name__ == "__main__":
    unittest.main()
