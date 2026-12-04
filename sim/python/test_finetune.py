import types
import unittest

from sim_rl.finetune import DECAY_FLOOR, last_block_modules, warmup_cosine


class WarmupCosineTest(unittest.TestCase):
    def setUp(self):
        self.optimizer = types.SimpleNamespace(param_groups=[{"lr": 0.0}, {"lr": 0.0}])
        self.base = [1.0, 0.5]

    def rates(self, step, warmup=10, steps=100):
        warmup_cosine(self.optimizer, self.base, step, warmup, steps)
        return [group["lr"] for group in self.optimizer.param_groups]

    def test_warmup_rises_then_cosine_decays(self):
        warming = [self.rates(step)[0] for step in range(10)]
        self.assertEqual(warming, sorted(warming))
        after = [self.rates(step)[0] for step in range(10, 101)]
        self.assertEqual(after, sorted(after, reverse=True))

    def test_groups_keep_their_base_ratio(self):
        for step in (0, 5, 50, 100):
            fast, slow = self.rates(step)
            self.assertAlmostEqual(fast, 2 * slow)

    def test_schedule_ends_at_decay_floor(self):
        fast, slow = self.rates(100)
        self.assertAlmostEqual(fast, DECAY_FLOOR * self.base[0])
        self.assertAlmostEqual(slow, DECAY_FLOOR * self.base[1])


class LastBlockModulesTest(unittest.TestCase):
    def test_returns_last_blocks_then_final_norm(self):
        backbone = types.SimpleNamespace(model=types.SimpleNamespace(blocks=["b0", "b1", "b2", "b3"], norm="norm"))
        self.assertEqual(last_block_modules(backbone, 2), ["b2", "b3", "norm"])


if __name__ == "__main__":
    unittest.main()
