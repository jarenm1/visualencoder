"""Landmark hypotheses from predicted patch classes, depth and a supplied camera pose."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tracks import CLASS_THRESHOLD, CONFIRM_HITS, MAX_RANGE_M, MIN_PATCHES

# A patch joins its neighbour's object while their depths differ by at most
# DEPTH_JOIN_M + DEPTH_JOIN_FRACTION * depth.
DEPTH_JOIN_M = 2.0
DEPTH_JOIN_FRACTION = 0.15
# A detection updates a track when it lies within MERGE_RADIUS_M + MERGE_RADIUS_PER_WEIGHT / weight of it.
MERGE_RADIUS_M = 2.0
MERGE_RADIUS_PER_WEIGHT = 0.15


@dataclass
class Landmark:
    point: np.ndarray
    weight: float
    evidence: list[tuple[int, np.ndarray]] = field(default_factory=list)


def detections(depth, probability, points, grid):
    """4-connected patch groups with a depth discontinuity gate, independent of scene labels."""
    rows, cols = grid
    eligible = (depth > 0) & (depth <= MAX_RANGE_M) & (probability >= CLASS_THRESHOLD)
    for root in np.flatnonzero(eligible):
        if not eligible[root]:
            continue
        group = [int(root)]
        eligible[root] = False
        for index in group:
            y, x = divmod(index, cols)
            for nearby in (index - cols if y else -1, index + cols if y + 1 < rows else -1,
                           index - 1 if x else -1, index + 1 if x + 1 < cols else -1):
                if nearby >= 0 and eligible[nearby] and abs(depth[index] - depth[nearby]) <= DEPTH_JOIN_M + DEPTH_JOIN_FRACTION * depth[index]:
                    eligible[nearby] = False
                    group.append(nearby)
        if len(group) < MIN_PATCHES:
            continue
        patches = np.array(group)
        weights = probability[patches] / depth[patches]
        yield np.average(points[patches], axis=0, weights=weights), float(weights.mean()), patches


class VisionLandmarks:
    """One requested class. At most one update per track and frame; stable IDs within one search."""

    def __init__(self):
        self.tracks: list[Landmark] = []

    def observe(self, frame, depth, probability, points, grid):
        available = set(range(len(self.tracks)))
        for point, weight, patches in detections(depth, probability, points, grid):
            nearest = min(available, key=lambda i: np.linalg.norm(self.tracks[i].point - point), default=None)
            if nearest is not None and np.linalg.norm(self.tracks[nearest].point - point) <= MERGE_RADIUS_M + MERGE_RADIUS_PER_WEIGHT / weight:
                track = self.tracks[nearest]
                track.point += (point - track.point) * (weight / (track.weight + weight))
                track.weight += weight
                available.remove(nearest)
            else:
                track = Landmark(point, weight)
                self.tracks.append(track)
            track.evidence.append((frame, patches))

    def nearest(self, position):
        confirmed = (track for track in self.tracks if len(track.evidence) >= CONFIRM_HITS)
        return min(confirmed, key=lambda track: np.linalg.norm(track.point - position), default=None)