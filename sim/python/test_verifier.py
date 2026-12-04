"""Verifier free-space search on hand-built voxel grids (CPU, no simulator)."""
import unittest

import numpy as np

from sim_rl.verifier import (LOS_CANDIDATES, NO_LINE_OF_SIGHT, NO_REACHABLE_STANDOFF, SOLVABLE,
                             START_BLOCKED, FreeSpace)

HALF_EXTENT_M = 12.0             # 24 voxels per side: voxel i has centre i + 0.5 - 12
SIDE = 24
LEVELS = 40                      # CEILING_M / VOXEL_M
START = (-3.5, 1.0, 0.0)         # voxel (8, 1, 12)
TARGET_CENTER = np.array([2.0, 1.0, 0.0])
TARGET_HALF = np.array([0.5, 0.5, 0.5])


def metadata():
    return {"city": {"half_extent_m": HALF_EXTENT_M}, "landable": {"height_m": 0.0},
            "district": {"min": [-HALF_EXTENT_M, -HALF_EXTENT_M], "max": [HALF_EXTENT_M, HALF_EXTENT_M],
                         "margin_m": 0.0, "exclusions": []}}


def grid(fill=False):
    return np.full((SIDE, LEVELS, SIDE), fill, dtype=bool)


class FreeSpaceVerdictTest(unittest.TestCase):
    def verdict(self, space, center=TARGET_CENTER, half=TARGET_HALF, start=START):
        return space.verdict(np.asarray(start), np.asarray(center), np.asarray(half), np.random.default_rng(0))

    def test_open_space_is_solvable(self):
        space = FreeSpace(metadata(), grid(), grid())
        self.assertEqual(self.verdict(space), SOLVABLE)

    def test_start_inside_blocked_air_is_start_blocked(self):
        space = FreeSpace(metadata(), grid(fill=True), grid())
        self.assertEqual(self.verdict(space), START_BLOCKED)

    def test_wall_separating_start_from_target_leaves_no_standoff(self):
        blocked = grid()
        blocked[12] = True                            # full-height wall at x = 0.5
        space = FreeSpace(metadata(), blocked, grid())
        far_target = ([10.0, 1.0, 0.0], TARGET_HALF)  # start side is more than STANDOFF_MAX away
        self.assertEqual(self.verdict(space, *far_target), NO_REACHABLE_STANDOFF)

    def test_sight_wall_between_standoff_and_target_blocks_line_of_sight(self):
        blocked, sight = grid(), grid()
        blocked[13:] = True                           # no free air on the target side of the wall
        sight[12] = True                              # but the wall still blocks the view
        space = FreeSpace(metadata(), blocked, sight)
        self.assertEqual(self.verdict(space), NO_LINE_OF_SIGHT)

    def test_standoff_sampling_is_seeded_and_bounded(self):
        space = FreeSpace(metadata(), grid(), grid())
        points = space._standoff_points(space.start_label(START), TARGET_CENTER, TARGET_HALF)
        self.assertGreater(len(points), LOS_CANDIDATES)
        first = space.verdict(np.asarray(START), TARGET_CENTER, TARGET_HALF, np.random.default_rng(7))
        second = space.verdict(np.asarray(START), TARGET_CENTER, TARGET_HALF, np.random.default_rng(7))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
