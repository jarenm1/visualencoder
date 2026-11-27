"""Start-camera projection and box matching used to score language-grounded goals. CPU only."""
import math
import unittest

import numpy as np

from city_commands import Intent, Landmarks, Scan, parse_move, parse_plan
from gemma_goal import iou, project_boxes, start_camera

CAMERA = {"vertical_fov_rad": 5 * math.pi / 12, "aspect": 4 / 3, "uptilt_rad": math.pi / 12,
          "offset_body_m": [0.0, 0.05, -0.1], "near_m": 0.05}


def diagnostics(position, quaternion):
    row = np.zeros((1, 28))
    row[0, 0:3], row[0, 6:10] = position, quaternion
    return row


class GroundingGeometryTest(unittest.TestCase):
    def test_identity_body_camera_looks_down_minus_z_with_uptilt(self):
        eye, forward, up = start_camera(diagnostics([1.0, 2.0, 3.0], [0, 0, 0, 1]), {"camera": CAMERA})
        np.testing.assert_allclose(eye[0], [1.0, 2.05, 2.9], atol=1e-9)
        np.testing.assert_allclose(forward[0], [0, math.sin(math.pi / 12), -math.cos(math.pi / 12)], atol=1e-9)
        self.assertAlmostEqual(float(forward[0] @ up[0]), 0.0)

    def test_box_on_the_optical_axis_projects_centred_and_left_box_lands_left(self):
        eye, forward, up = np.zeros(3), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])
        centers = np.array([[0.0, 0.0, -10.0], [-6.0, 0.0, -10.0], [0.0, 0.0, 10.0]])
        boxes = project_boxes(eye, forward, up, centers, np.full((3, 3), 0.5), CAMERA)
        np.testing.assert_allclose((boxes[0, 0] + boxes[0, 2]) / 2, 0.5, atol=1e-9)
        np.testing.assert_allclose((boxes[0, 1] + boxes[0, 3]) / 2, 0.5, atol=1e-9)
        self.assertLess(boxes[1, 2], 0.5)       # left of centre in the image
        self.assertTrue(np.isnan(boxes[2]).all())  # behind the camera

    def test_iou_prefers_the_overlapping_box(self):
        boxes = np.array([[0.4, 0.4, 0.6, 0.6], [0.0, 0.0, 0.1, 0.1], [np.nan] * 4])
        overlap = iou(np.array([0.42, 0.4, 0.6, 0.62]), boxes)
        self.assertEqual(int(overlap.argmax()), 0)
        self.assertGreater(overlap[0], 0.8)
        self.assertEqual(overlap[2], 0.0)

    def test_landmarks_are_observation_only_and_recall_survives_a_heading_change(self):
        objects = {"index": np.array([10, 11, 12, 13, 14]),
                   "class": np.array(["vehicle", "vehicle", "vehicle", "building", "vehicle"]),
                   "asset": np.array(["cars:taxi", "cars:sedan", "cars:suv", "building-a", "cars:van"]),
                   "center": np.array([[0, 0, -1], [-5, 0, -10], [2, 0, -6], [-3, 0, -3], [0, 0, -2]]),
                   "half": np.full((5, 3), 0.5)}
        memory = Landmarks(objects)
        position, forward = np.zeros(3), np.array([0, 0, -1])
        visible = memory.observe(np.array([[11, 13, 14, 12]]), step=0)
        for instruction, row in (("Move to car", 2), ("Move to the car on the left.", 1),
                                 ("find the nearest building", 3), ("go to vehicle", 4),
                                 ("Move to the building on the right", None)):
            with self.subTest(instruction=instruction):
                self.assertEqual(memory.select(parse_move(instruction), visible, position, forward), row)
        visible = memory.observe(np.array([[-1]]), step=1)
        self.assertIsNone(memory.select(Intent("car"), visible, position, -forward))
        self.assertEqual(memory.select(parse_move("return to object #11"), memory.seen, position, -forward), 1)
        self.assertIsNone(memory.select(Intent(object_index=10), memory.seen, position, -forward))

    def test_planner_cannot_send_boxes_or_raw_waypoints(self):
        self.assertEqual(parse_plan('{"action":"move","target":"house"}', "Take me to a house"), Intent("house"))
        car = '{"action":"move","target":"car","side":"left"}'
        self.assertEqual(parse_plan(car, "Go to the car on your left"), Intent("car", "left"))
        self.assertIsNone(parse_plan(car, "Go to the red car on your left"))
        self.assertEqual(parse_plan('{"action":"recall","object_index":11}', "Return to #11"), Intent(object_index=11))
        self.assertIsNone(parse_plan('{"action":"move","target":"car","side":null,"box":[0,0,1,1]}', "Go to a car"))
        self.assertIsNone(parse_plan('{"action":"recall","object_index":true}', "Return to #11"))
        self.assertIsNone(parse_move("Move to the red car"))

    def test_scan_measures_a_full_turn_in_either_direction_across_wrap(self):
        for side, direction in (("left", 1), ("right", -1)):
            scan = Scan(Intent("car", side), "test", np.zeros(3), np.array([0, 0, -1]))
            for degrees in range(30, 360, 30):
                yaw = math.radians(degrees * direction)
                self.assertFalse(scan.observe_heading(np.array([-math.sin(yaw), 0, -math.cos(yaw)])))
            yaw = math.radians(361 * direction)
            self.assertTrue(scan.observe_heading(np.array([-math.sin(yaw), 0, -math.cos(yaw)])))


if __name__ == "__main__":
    unittest.main()
