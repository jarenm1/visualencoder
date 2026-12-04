"""Camera pose and daylight used to re-render recorded replays with the native drone camera."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from visenc.city import Appearance, Pose

# Both recorded checkpoints use this native monocular camera calibration.
UPTILT = math.pi / 12
VFOV = 5 * math.pi / 12
CAMERA_OFFSET = np.array([0., .05, -.1])


def pose_at(state: np.ndarray, fields: list[str]) -> Pose:
    eye = state[[fields.index(f"world_{c}") for c in "xyz"]]
    q = state[[fields.index(f"quat_{c}") for c in "xyzw"]]
    q = q / np.linalg.norm(q)

    def rotate(vector):
        cross = np.cross(q[:3], vector)
        return vector + 2 * (q[3] * cross + np.cross(q[:3], cross))

    forward = rotate(np.array([0., math.sin(UPTILT), -math.cos(UPTILT)]))
    up = rotate(np.array([0., math.cos(UPTILT), math.sin(UPTILT)]))
    yaw = math.atan2(-forward[0], -forward[2])
    pitch = math.asin(np.clip(forward[1], -1., 1.))
    right = np.array([math.cos(yaw), 0., -math.sin(yaw)])
    roll = math.atan2(up @ right, up @ np.cross(right, forward))
    return Pose(eye + rotate(CAMERA_OFFSET), yaw, pitch, roll, VFOV)


def daylight() -> Appearance:
    return replace(Appearance.canonical(), sun_dir=(-.6, .65, .45), sun_color=(1.45, 1.30, 1.13),
                   sky_ambient=(.36, .46, .59), ground_ambient=(.21, .19, .17),
                   sky=(.61, .75, .89), fog_density=.0014)
