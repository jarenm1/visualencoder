import unittest

import torch

from sim_rl.mine import KINDS, saliency_outcome
from sim_rl.native import PRIVILEGED_WIDTH


class SaliencyOutcomeTest(unittest.TestCase):
    def test_confident_in_view_with_no_visible_target_is_false_view(self):
        # 2x2 grid: patch logits are zero, the "not in view" logit decides P(in view).
        logits = torch.tensor([[0.0, 0.0, 0.0, 0.0, -10.0],
                               [0.0, 0.0, 0.0, 0.0, 10.0]])
        privileged = torch.zeros(2, PRIVILEGED_WIDTH)
        outcome = saliency_outcome(logits, privileged, 2, 2)
        self.assertEqual([KINDS[kind] for kind in outcome.kind.tolist()], ["false_view", "normal"])
        self.assertGreater(float(outcome.in_view[0]), 0.5)
        self.assertLess(float(outcome.in_view[1]), 0.5)


if __name__ == "__main__":
    unittest.main()
