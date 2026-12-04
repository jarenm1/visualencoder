"""ActorCritic actor inputs, step, and sequence shapes and their consistency."""
import unittest

import torch

from sim_rl.model import VISUAL_WIDTH, ActorCritic, goal_tokens
from sim_rl.native import PRIVILEGED_WIDTH, PROPRIO_WIDTH

BATCH, ACTIONS = 5, 4


class StatePolicyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ActorCritic("state", 16, 16, 4, 6, ACTIONS)
        self.hidden_width = self.model.mean.in_features
        self.proprio = torch.randn(BATCH, PROPRIO_WIDTH)
        self.privileged = torch.randn(BATCH, PRIVILEGED_WIDTH)

    def test_actor_inputs_are_privileged_then_proprio(self):
        inputs = self.model.actor_inputs(None, None, None, self.proprio, self.privileged)
        torch.testing.assert_close(inputs, torch.cat((self.privileged, self.proprio), dim=-1))

    def test_step_returns_action_means_and_next_hidden(self):
        inputs = self.model.actor_inputs(None, None, None, self.proprio, self.privileged)
        means, hidden = self.model.step(inputs, torch.zeros(BATCH, self.hidden_width), torch.zeros(BATCH))
        self.assertEqual(tuple(means.shape), (BATCH, ACTIONS))
        self.assertEqual(tuple(hidden.shape), (BATCH, self.hidden_width))

    def test_episode_start_clears_recurrent_state(self):
        inputs = self.model.actor_inputs(None, None, None, self.proprio, self.privileged)
        carried = torch.randn(BATCH, self.hidden_width)
        restarted, _ = self.model.step(inputs, carried, torch.ones(BATCH))
        fresh, _ = self.model.step(inputs, torch.zeros(BATCH, self.hidden_width), torch.zeros(BATCH))
        torch.testing.assert_close(restarted, fresh)

    def test_sequence_matches_stepping_tick_by_tick_with_resets(self):
        length = 3
        inputs = torch.randn(length, BATCH, PRIVILEGED_WIDTH + PROPRIO_WIDTH)
        starts = torch.zeros(length, BATCH)
        starts[1, 2] = 1.0
        starts[2, 0] = 1.0
        hidden0 = torch.randn(BATCH, self.hidden_width)
        sequence_means = self.model.sequence(inputs, hidden0, starts)
        hidden = hidden0
        stepped = []
        for tick in range(length):
            means, hidden = self.model.step(inputs[tick], hidden, starts[tick])
            stepped.append(means)
        torch.testing.assert_close(sequence_means, torch.stack(stepped))

    def test_command_one_hot_is_appended_to_the_actor_inputs(self):
        model = ActorCritic("state", 16, 16, 4, 6, ACTIONS, commands=2)
        command = torch.tensor([0, 1, 1, 0, 1])
        inputs = model.actor_inputs(None, None, None, self.proprio, self.privileged, command=command)
        expected = torch.nn.functional.one_hot(command, 2).float()
        self.assertEqual(tuple(inputs.shape), (BATCH, PRIVILEGED_WIDTH + PROPRIO_WIDTH + 2))
        torch.testing.assert_close(inputs[:, -2:], expected)


class HintPolicyTest(unittest.TestCase):
    def test_hint_actor_inputs_are_proprio_only(self):
        torch.manual_seed(0)
        model = ActorCritic("hint", 16, 16, 4, 6, ACTIONS)
        proprio = torch.randn(BATCH, PROPRIO_WIDTH)
        inputs = model.actor_inputs(None, None, None, proprio, None)
        torch.testing.assert_close(inputs, proprio)


class VisualPolicyTest(unittest.TestCase):
    def test_visual_actor_width_is_attention_features_then_proprio_then_command(self):
        torch.manual_seed(0)
        grid_h, grid_w, token_dim = 2, 3, 8
        model = ActorCritic("visual", token_dim, token_dim, grid_h, grid_w, ACTIONS, "patch", False, 2)
        cls = torch.randn(BATCH, token_dim)
        tokens = torch.randn(BATCH, grid_h * grid_w, token_dim)
        goal = goal_tokens(cls, tokens, grid_h, grid_w)
        proprio = torch.randn(BATCH, PROPRIO_WIDTH)
        command = torch.tensor([0, 1, 0, 1, 1])
        inputs = model.actor_inputs(cls, tokens, goal, proprio, torch.zeros(BATCH, PRIVILEGED_WIDTH),
                                    command=command)
        self.assertEqual(tuple(inputs.shape), (BATCH, VISUAL_WIDTH + PROPRIO_WIDTH + 2))
        torch.testing.assert_close(inputs[:, VISUAL_WIDTH:VISUAL_WIDTH + PROPRIO_WIDTH], proprio)


if __name__ == "__main__":
    unittest.main()
