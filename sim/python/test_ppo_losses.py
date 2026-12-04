"""PPO clipped surrogate and value losses over weighted steps."""
import unittest

import torch

from sim_rl.ppo import clipped_policy_loss, clipped_value_loss


class ClippedPolicyLossTest(unittest.TestCase):
    def test_takes_the_pessimistic_branch_for_each_step(self):
        # Step 0 (A>0, ratio 1.5 > 1+clip): the clipped term 1.2 is the smaller objective, so -1.2.
        # Step 1 (A<0, ratio 0.5 < 1-clip): the clipped term 0.8 is the larger loss, so 0.8.
        loss = clipped_policy_loss(torch.tensor([1.5, 0.5]), torch.tensor([1.0, -1.0]),
                                   torch.tensor([1.0, 1.0]), norm=2.0, clip=0.2)
        torch.testing.assert_close(loss, torch.tensor(-0.2))

    def test_weight_zero_steps_do_not_contribute(self):
        loss = clipped_policy_loss(torch.tensor([1.5, 0.5]), torch.tensor([1.0, -1.0]),
                                   torch.tensor([1.0, 0.0]), norm=1.0, clip=0.2)
        torch.testing.assert_close(loss, torch.tensor(-1.2))


class ClippedValueLossTest(unittest.TestCase):
    def test_uses_the_larger_of_unclipped_and_clipped_squared_error(self):
        # Moving from old 1.0 to 2.0 is clipped to 1.5 (clip 0.5); the clipped error (1.5-3)^2 = 2.25
        # exceeds (2-3)^2 = 1, so the loss is 0.5 * 2.25.
        loss = clipped_value_loss(torch.tensor([2.0]), torch.tensor([1.0]), torch.tensor([3.0]),
                                  torch.tensor([1.0]), norm=1.0, clip=0.5)
        torch.testing.assert_close(loss, torch.tensor(1.125))

    def test_weight_zero_steps_are_ignored(self):
        loss = clipped_value_loss(torch.tensor([2.0, 100.0]), torch.tensor([1.0, 0.0]),
                                  torch.tensor([3.0, 0.0]), torch.tensor([1.0, 0.0]), norm=1.0, clip=0.5)
        torch.testing.assert_close(loss, torch.tensor(1.125))


if __name__ == "__main__":
    unittest.main()
