"""Hard-episode replay bookkeeping on a fake four-environment catalogue (CPU, no simulator)."""
import unittest
from types import SimpleNamespace

import torch

from sim_rl.levels import HardEpisodes


def fake_env():
    return SimpleNamespace(catalog_size=4, device="cpu", catalog_index=torch.tensor([0, 1, 2, 3]), n=4,
                           next_catalog=torch.full((4,), -1, dtype=torch.int32))


def scored_episodes(env):
    episodes = HardEpisodes(env, solvable=torch.tensor([True, True, False, True]), fraction=0.5,
                            generator=torch.Generator().manual_seed(0))
    episodes.update_scores(torch.tensor([[2.0, -1.0, 4.0, 0.0]]), torch.tensor([[0, 1, 2, 3]]),
                           torch.tensor([[True, True, True, False]]))
    return episodes


class UpdateScoresTest(unittest.TestCase):
    def test_first_rollout_scores_positive_advantage_of_goal_steps(self):
        episodes = scored_episodes(fake_env())
        self.assertEqual(episodes.score.tolist(), [2.0, 0.0, 4.0, 0.0])
        self.assertEqual(episodes.scored.tolist(), [True, True, True, False])

    def test_later_rollouts_smooth_into_the_existing_score(self):
        episodes = scored_episodes(fake_env())
        episodes.update_scores(torch.tensor([[0.0, 0.0, 0.0, 0.0]]), torch.tensor([[0, 1, 2, 3]]),
                               torch.tensor([[True, True, True, True]]))
        self.assertEqual(episodes.score[0].item(), 1.0)


class PrioritiesTest(unittest.TestCase):
    def test_unscored_and_unsolvable_entries_have_no_weight(self):
        priorities = scored_episodes(fake_env()).priorities()
        self.assertEqual(priorities[2].item(), 0.0)
        self.assertEqual(priorities[3].item(), 0.0)

    def test_higher_score_gets_more_weight(self):
        priorities = scored_episodes(fake_env()).priorities()
        self.assertGreater(priorities[0].item(), priorities[1].item())
        self.assertGreater(priorities[1].item(), 0.0)


class ProposeTest(unittest.TestCase):
    def test_nothing_is_replayed_before_any_entry_is_scored(self):
        env = fake_env()
        HardEpisodes(env, solvable=torch.tensor([True, True, False, True]), fraction=0.5).propose()
        self.assertTrue(bool((env.next_catalog == -1).all()))

    def test_fraction_of_environments_get_scored_entries(self):
        env = fake_env()
        episodes = scored_episodes(env)
        episodes.generator = torch.Generator().manual_seed(1)
        episodes.propose()
        overridden = env.next_catalog[env.next_catalog >= 0]
        self.assertEqual(overridden.numel(), 2)
        self.assertTrue(set(overridden.tolist()) <= {0, 1})


class ObserveTest(unittest.TestCase):
    def test_ended_goal_episode_credits_its_entry(self):
        env = fake_env()
        episodes = HardEpisodes(env, solvable=torch.tensor([True, True, False, True]), fraction=0.5)
        episodes.observe(done=torch.tensor([1.0, 0.0, 0.0, 0.0]), success=torch.tensor([1.0, 0.0, 0.0, 0.0]),
                         goal=torch.tensor([True, False, False, False]))
        self.assertEqual(episodes.attempts.tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(episodes.successes.tolist(), [1.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
