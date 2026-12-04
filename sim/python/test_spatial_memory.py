"""Spatial memory: evidence scatter, looked-at marking, candidate, reset, and the obstacle depth view."""
import math
import unittest

import torch

from sim_rl.memory import CENTRE, EGO_RADIUS, VIEW_WIDTH, SpatialMemory, depth_view
from sim_rl.native import PROPRIO_WIDTH

CAMERA = dict(uptilt_rad=0.0, vertical_fov_rad=0.5, aspect=1.0)
EVIDENCE, LOOKED = 0, 1
# Level flight: gravity points down in the body frame, no rates or velocity, so the drone holds
# its start pose and a single centre ray points straight ahead (-z body, +x memory frame).


def level_proprio(n):
    proprio = torch.zeros(n, PROPRIO_WIDTH)
    proprio[:, 1] = -1.0
    return proprio


def look(memory, depths, evidence):
    """One frame for a single-patch grid: depths and evidence are one value per environment."""
    n = memory.n
    memory.update(level_proprio(n), torch.tensor(depths, dtype=torch.float32).view(n, 1),
                  torch.tensor(evidence, dtype=torch.float32).view(n, 1))


class ScatterTest(unittest.TestCase):
    def test_hit_cell_takes_evidence_and_free_cells_are_marked_looked_at_with_zero_evidence(self):
        memory = SpatialMemory(1, 1, 1, CAMERA, "cpu")
        look(memory, [10.0], [0.8])
        # The hit at 10 m is the cell 6 cells forward; the free samples at 2.5, 5, 7.5 m are the
        # cells 1, 3 and 5 forward, marked looked-at with zero evidence.
        self.assertAlmostEqual(float(memory.map[0, EVIDENCE].sum()), 0.8, places=6)
        self.assertAlmostEqual(float(memory.map[0, EVIDENCE, CENTRE, CENTRE + 6]), 0.8, places=6)
        looked_columns = sorted(int(c) for c in memory.map[0, LOOKED, CENTRE].nonzero().flatten())
        self.assertEqual(looked_columns, [CENTRE + 1, CENTRE + 3, CENTRE + 5, CENTRE + 6])
        self.assertEqual(int(memory.map[0, LOOKED].sum()), 4)

    def test_patch_without_depth_writes_nothing(self):
        memory = SpatialMemory(1, 1, 1, CAMERA, "cpu")
        look(memory, [0.0], [0.8])
        self.assertEqual(float(memory.map.abs().sum()), 0.0)

    def test_newest_observation_replaces_evidence_and_a_match_persists_off_view(self):
        memory = SpatialMemory(1, 1, 1, CAMERA, "cpu")
        look(memory, [10.0], [0.8])
        look(memory, [5.0], [0.3])                 # looks elsewhere (6 cells forward is not in view)
        self.assertAlmostEqual(float(memory.map[0, EVIDENCE, CENTRE, CENTRE + 6]), 0.8, places=6)
        self.assertAlmostEqual(float(memory.map[0, EVIDENCE, CENTRE, CENTRE + 3]), 0.3, places=6)
        look(memory, [10.0], [0.1])                # looks back: the old match is replaced
        self.assertAlmostEqual(float(memory.map[0, EVIDENCE, CENTRE, CENTRE + 6]), 0.1, places=6)


class CandidateTest(unittest.TestCase):
    def test_candidate_is_forward_right_distance_over_ego_radius_and_evidence(self):
        memory = SpatialMemory(1, 1, 1, CAMERA, "cpu")
        look(memory, [10.0], [0.8])
        forward, right = 9.75, -0.75               # cell centre at (6.5, 0.5) cells of 1.5 m, side = -y
        expected = [forward / EGO_RADIUS, right / EGO_RADIUS, math.hypot(forward, right) / EGO_RADIUS, 0.8]
        torch.testing.assert_close(memory.candidate()[0], torch.tensor(expected), rtol=1e-5, atol=1e-6)

    def test_weak_evidence_reports_no_candidate(self):
        memory = SpatialMemory(1, 1, 1, CAMERA, "cpu")
        look(memory, [10.0], [0.04])
        self.assertEqual(float(memory.candidate().abs().sum()), 0.0)


class ResetTest(unittest.TestCase):
    def test_reset_clears_only_the_restarted_environments(self):
        memory = SpatialMemory(2, 1, 1, CAMERA, "cpu")
        look(memory, [10.0, 10.0], [0.8, 0.8])
        memory.reset(torch.tensor([1.0, 0.0]))
        self.assertEqual(float(memory.map[0].abs().sum()), 0.0)
        self.assertAlmostEqual(float(memory.map[1, EVIDENCE, CENTRE, CENTRE + 6]), 0.8, places=6)


class DepthViewTest(unittest.TestCase):
    def test_each_view_cell_reads_its_nearest_patch_with_clamped_range(self):
        grid = (6, 10)                              # 2x2 patches per view cell of the 3x5 grid
        depth = torch.full((1, 60), 30.0)
        depth[0, [0, 1, 10, 11]] = torch.tensor([3.0, 2.0, 4.0, 5.0])   # nearest is 2 m
        depth.view(1, 6, 10)[0, 4:6, 8:10] = 0.0    # bottom-right cell has no surface
        view = depth_view(depth, grid)
        self.assertEqual(tuple(view.shape), (1, VIEW_WIDTH))

        def nearness(metres):
            return 1 - math.log1p(metres) / math.log1p(60.0)

        self.assertAlmostEqual(float(view[0, 0]), nearness(2.0), places=5)
        self.assertAlmostEqual(float(view[0, 1]), nearness(30.0), places=5)
        self.assertAlmostEqual(float(view[0, VIEW_WIDTH - 1]), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
