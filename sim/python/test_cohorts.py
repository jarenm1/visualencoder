"""Feature sharing across checkpoints in the paired cohort evaluation (CPU, no simulator)."""
import unittest

from sim_rl.cohorts import features_by_checkpoint


def checkpoint(name, encoder, preprocessing, goal=None):
    meta = {"encoder": encoder, "preprocessing": preprocessing}
    if goal is not None:
        meta["goal"] = goal
    return name, {"metadata": meta}, False


class FeaturesByCheckpointTest(unittest.TestCase):
    def build(self, checkpoints):
        made = []

        def make(meta):
            made.append(meta)
            return object()

        return features_by_checkpoint(checkpoints, make), made

    def test_checkpoints_with_the_same_arm_share_one_extractor(self):
        features, made = self.build([checkpoint("a", "enc", "pre"), checkpoint("b", "enc", "pre")])
        self.assertEqual(len(made), 1)
        self.assertIs(features["a"], features["b"])

    def test_goal_representation_separates_arms(self):
        features, made = self.build([checkpoint("a", "enc", "pre", goal="global"),
                                     checkpoint("b", "enc", "pre", goal="patch")])
        self.assertEqual(len(made), 2)
        self.assertIsNot(features["a"], features["b"])

    def test_missing_goal_means_global(self):
        features, made = self.build([checkpoint("a", "enc", "pre"), checkpoint("b", "enc", "pre", goal="global")])
        self.assertEqual(len(made), 1)
        self.assertIs(features["a"], features["b"])


if __name__ == "__main__":
    unittest.main()
