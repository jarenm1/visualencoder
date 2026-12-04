"""Frame clustering and track confirmation on hand-placed ground points (CPU, no simulator)."""
import unittest

import torch

from sim_rl.tracks import CONFIRM_HITS, MAX_RANGE_M, ObjectTracks, frame_clusters


def frame(points, ranges):
    """One environment's frame as update() expects it: points [1, P, 2], ranges and members [1, P]."""
    points = torch.tensor([points], dtype=torch.float32)
    ranges = torch.tensor([ranges], dtype=torch.float32)
    return points, ranges, torch.ones_like(ranges, dtype=torch.bool)


class FrameClustersTest(unittest.TestCase):
    def test_nearby_pair_forms_one_cluster_at_its_centre(self):
        clusters = frame_clusters(torch.tensor([[0.0, 0.0], [1.0, 0.0]]), torch.tensor([10.0, 12.0]))
        self.assertEqual(len(clusters), 1)
        centre, reach = clusters[0]
        self.assertEqual(centre.tolist(), [0.5, 0.0])
        self.assertEqual(reach, 11.0)

    def test_lone_patch_is_dropped(self):
        self.assertEqual(frame_clusters(torch.tensor([[100.0, 0.0]]), torch.tensor([10.0])), [])

    def test_distant_groups_form_separate_clusters(self):
        cloud = torch.tensor([[0.0, 0.0], [1.0, 0.0], [50.0, 0.0], [51.0, 0.0]])
        clusters = frame_clusters(cloud, torch.tensor([10.0, 10.0, 20.0, 20.0]))
        self.assertEqual([centre.tolist() for centre, _ in clusters], [[0.5, 0.0], [50.5, 0.0]])
        self.assertEqual([reach for _, reach in clusters], [10.0, 20.0])


class ObjectTracksTest(unittest.TestCase):
    def run_frames(self, tracks, frames):
        for points, ranges, members in frames:
            tracks.update(points, ranges, members)

    def test_track_confirms_after_consistent_hits(self):
        tracks = ObjectTracks(1, "cpu")
        seen = []
        for _ in range(CONFIRM_HITS):
            self.run_frames(tracks, [frame([[0.0, 0.0], [0.5, 0.0]], [10.0, 10.0])])
            seen.append(int(tracks.count()[0]))
        self.assertEqual(seen, [0, 0, 1])

    def test_patches_beyond_max_range_are_ignored(self):
        tracks = ObjectTracks(1, "cpu")
        far = MAX_RANGE_M + 5.0
        self.run_frames(tracks, [frame([[0.0, 0.0], [0.5, 0.0]], [far, far])] * CONFIRM_HITS)
        self.assertEqual(int(tracks.count()[0]), 0)
        self.assertEqual(tracks.confirmed(0), [])

    def test_two_far_objects_count_twice(self):
        tracks = ObjectTracks(1, "cpu")
        self.run_frames(tracks, [frame([[0.0, 0.0], [0.5, 0.0], [50.0, 0.0], [50.5, 0.0]], [10.0, 10.0, 20.0, 20.0])]
                        * CONFIRM_HITS)
        self.assertEqual(int(tracks.count()[0]), 2)

    def test_single_patch_never_confirms(self):
        tracks = ObjectTracks(1, "cpu")
        self.run_frames(tracks, [frame([[0.0, 0.0]], [10.0])] * (CONFIRM_HITS + 2))
        self.assertEqual(int(tracks.count()[0]), 0)


if __name__ == "__main__":
    unittest.main()
