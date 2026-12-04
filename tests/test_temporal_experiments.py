import unittest

import numpy as np
import torch

from visenc.temporal_experiments import FPS, GRID, POOL_GRID, gap_label, pooled_patch_features, wrap_angle


class PooledPatchFeaturesTest(unittest.TestCase):
    def test_channels_stay_major_and_each_pooled_cell_keeps_its_channel(self):
        channels = 5
        # Constant per channel across all patches, so pooling must keep each channel's value unchanged.
        tokens = torch.arange(channels, dtype=torch.float32).expand(2, 1, GRID[0] * GRID[1], channels)
        pooled = pooled_patch_features(tokens)
        self.assertEqual(pooled.shape, (2, channels * POOL_GRID[0] * POOL_GRID[1]))
        per_channel = pooled.reshape(2, channels, -1)
        for channel in range(channels):
            with self.subTest(channel=channel):
                np.testing.assert_allclose(per_channel[:, channel].numpy(), channel, atol=1e-6)


class HelpersTest(unittest.TestCase):
    def test_gap_label_reports_seconds_at_the_clip_frame_rate(self):
        self.assertEqual(gap_label(0), '0s')
        self.assertEqual(gap_label(FPS), '1s')
        self.assertEqual(gap_label(2 * FPS), '2s')

    def test_wrap_angle_maps_into_principal_range(self):
        np.testing.assert_allclose(wrap_angle(np.array([3 * np.pi / 2, -3 * np.pi / 2])),
                                   [-np.pi / 2, np.pi / 2], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
